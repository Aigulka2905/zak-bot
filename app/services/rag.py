from __future__ import annotations

import base64
import math
import uuid
from datetime import datetime, timezone
from dataclasses import dataclass

import httpx
import tiktoken
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels

from app.core.config import get_settings


@dataclass(slots=True)
class Chunk:
    text: str
    chunk_index: int
    page_num: int


class RAGService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.qdrant = AsyncQdrantClient(url=self.settings.qdrant_url, api_key=self.settings.qdrant_api_key)
        self.collection_name = 'tender_chunks'
        self.tokenizer = tiktoken.get_encoding('cl100k_base')
        self.openai_client = AsyncOpenAI(api_key=self.settings.openai_api_key) if self.settings.openai_api_key else None
        self.http = httpx.AsyncClient(timeout=90.0)
        self._gigachat_token: str | None = None

    async def close(self) -> None:
        await self.http.aclose()

    async def ensure_collection(self) -> None:
        collections = await self.qdrant.get_collections()
        if any(c.name == self.collection_name for c in collections.collections):
            return
        await self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=qmodels.VectorParams(size=1024, distance=qmodels.Distance.COSINE),
        )

    def chunk_markdown(self, markdown_text: str, chunk_size: int = 700, overlap: float = 0.18) -> list[Chunk]:
        tokens = self.tokenizer.encode(markdown_text)
        step = max(1, int(chunk_size * (1 - overlap)))
        chunks: list[Chunk] = []

        for i in range(0, len(tokens), step):
            token_slice = tokens[i : i + chunk_size]
            if not token_slice:
                continue
            text = self.tokenizer.decode(token_slice)
            page_mark = '## Страница '
            page_num = max(1, text.rfind(page_mark))
            chunks.append(Chunk(text=text, chunk_index=len(chunks), page_num=page_num))
            if i + chunk_size >= len(tokens):
                break
        return chunks

    def _yandex_headers(self) -> dict[str, str]:
        headers = {'Content-Type': 'application/json'}
        if self.settings.yandex_api_key:
            headers['Authorization'] = f'Api-Key {self.settings.yandex_api_key}'
        elif self.settings.yandex_iam_token:
            headers['Authorization'] = f'Bearer {self.settings.yandex_iam_token}'
        return headers

    async def _embed_yandex(self, text: str) -> list[float]:
        payload = {
            'modelUri': f'emb://{self.settings.yandex_folder_id}/{self.settings.embedding_model}',
            'text': text,
        }
        response = await self.http.post(
            self.settings.yandex_embeddings_url,
            headers=self._yandex_headers(),
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
        return data.get('embedding', [])

    async def _embed_openai(self, text: str) -> list[float]:
        if not self.openai_client:
            raise RuntimeError('OPENAI_API_KEY is missing for openai fallback embeddings')
        response = await self.openai_client.embeddings.create(
            model=self.settings.embedding_model,
            input=text,
        )
        return response.data[0].embedding

    async def _embed(self, text: str) -> list[float]:
        if self.settings.embedding_provider == 'yandex':
            return await self._embed_yandex(text)
        return await self._embed_openai(text)

    async def _gigachat_access_token(self) -> str:
        if self._gigachat_token:
            return self._gigachat_token
        basic = base64.b64encode(
            f'{self.settings.gigachat_client_id}:{self.settings.gigachat_client_secret}'.encode('utf-8')
        ).decode('utf-8')
        payload = {'scope': self.settings.gigachat_scope}
        headers = {
            'Authorization': f'Basic {basic}',
            'Content-Type': 'application/x-www-form-urlencoded',
            'RqUID': str(uuid.uuid4()),
        }
        response = await self.http.post(self.settings.gigachat_auth_url, data=payload, headers=headers)
        response.raise_for_status()
        token = response.json()['access_token']
        self._gigachat_token = token
        return token

    async def generate_answer(self, question: str, context: str, history: list[str] | None = None) -> str:
        history_text = '\n'.join(history[-4:]) if history else ''
        system_prompt = (
            'Ты эксперт по 223-ФЗ и коммерческим закупкам. '
            'Отвечай ТОЛЬКО на основе предоставленного контекста. '
            'Контекст получен из OCR с layout analysis, таблицы точные.'
        )
        user_prompt = f'История:\n{history_text}\n\nВопрос:\n{question}\n\nКонтекст:\n{context}'

        provider = self.settings.llm_provider
        if provider == 'yandex':
            payload = {
                'modelUri': f'gpt://{self.settings.yandex_folder_id}/{self.settings.llm_model}',
                'completionOptions': {'stream': False, 'temperature': 0.2, 'maxTokens': 2500},
                'messages': [
                    {'role': 'system', 'text': system_prompt},
                    {'role': 'user', 'text': user_prompt},
                ],
            }
            resp = await self.http.post(self.settings.yandex_llm_url, headers=self._yandex_headers(), json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data['result']['alternatives'][0]['message']['text']

        if provider == 'gigachat':
            token = await self._gigachat_access_token()
            payload = {
                'model': self.settings.llm_model or 'GigaChat-Max',
                'temperature': 0.2,
                'messages': [
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt},
                ],
            }
            resp = await self.http.post(
                f'{self.settings.gigachat_base_url}/chat/completions',
                headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'},
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()['choices'][0]['message']['content']

        if not self.openai_client:
            raise RuntimeError('No provider credentials configured for answer generation')
        response = await self.openai_client.responses.create(
            model=self.settings.openai_model,
            input=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_prompt},
            ],
        )
        return response.output_text

    async def upsert_document(self, user_id: str, tender_id: str, file_name: str, markdown_text: str) -> int:
        await self.ensure_collection()
        chunks = self.chunk_markdown(markdown_text)

        points: list[qmodels.PointStruct] = []
        for chunk in chunks:
            vector = await self._embed(chunk.text)
            points.append(
                qmodels.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        'user_id': user_id,
                        'tender_id': tender_id,
                        'file_name': file_name,
                        'page_num': chunk.page_num,
                        'chunk_index': chunk.chunk_index,
                        'text': chunk.text,
                        'created_at': datetime.now(timezone.utc).isoformat(),
                    },
                )
            )

        if points:
            await self.qdrant.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    async def search(self, user_id: str, tender_id: str, query: str, limit: int = 12) -> list[dict]:
        vector = await self._embed(query)
        result = await self.qdrant.query_points(
            collection_name=self.collection_name,
            query=vector,
            using='default',
            query_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(key='user_id', match=qmodels.MatchValue(value=user_id)),
                    qmodels.FieldCondition(key='tender_id', match=qmodels.MatchValue(value=tender_id)),
                ]
            ),
            with_payload=True,
            limit=math.ceil(limit * 1.3),
        )
        points = result.points[:limit]
        return [point.payload for point in points if point.payload]

from __future__ import annotations

import base64
import io
import statistics
from dataclasses import dataclass

import cv2
import fitz
import httpx
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from loguru import logger
from paddleocr import PPStructure, PaddleOCR

from app.core.config import get_settings


@dataclass(slots=True)
class PageExtractionResult:
    page_num: int
    markdown: str
    confidence: float
    mode: str


@dataclass(slots=True)
class ExtractionResult:
    markdown: str
    average_confidence: float
    low_confidence: bool


class DocumentProcessor:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.ocr = PaddleOCR(
            lang='ru',
            use_angle_cls=True,
            det=True,
            rec=True,
            cls=True,
            show_log=False,
        )
        self.layout_engine = PPStructure(
            show_log=False,
            table=True,
            ocr=True,
            layout=True,
            lang='ru',
        )

    @staticmethod
    def preprocess_image(img: Image.Image) -> Image.Image:
        gray = img.convert('L')
        contrast = ImageEnhance.Contrast(gray).enhance(1.8)
        sharp = ImageEnhance.Sharpness(contrast).enhance(1.6)
        filtered = sharp.filter(ImageFilter.UnsharpMask(radius=2, percent=180, threshold=3))

        arr = np.array(filtered)
        denoised = cv2.fastNlMeansDenoising(arr, h=8)
        _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return Image.fromarray(binary)

    @staticmethod
    def _html_table_to_markdown(html_table: str) -> str:
        if not html_table:
            return ''
        rows = []
        for tr in html_table.split('<tr'):
            if '</tr>' not in tr:
                continue
            cols = []
            parts = tr.split('<td')
            for td in parts[1:]:
                if '>' not in td or '</td>' not in td:
                    continue
                cell = td.split('>', 1)[1].split('</td>', 1)[0]
                text = ' '.join(cell.replace('&nbsp;', ' ').split())
                cols.append(text)
            if cols:
                rows.append(cols)

        if not rows:
            return ''

        width = max(len(r) for r in rows)
        padded = [r + [''] * (width - len(r)) for r in rows]
        header = '| ' + ' | '.join(padded[0]) + ' |'
        sep = '| ' + ' | '.join(['---'] * width) + ' |'
        body = ['| ' + ' | '.join(row) + ' |' for row in padded[1:]]
        return '\n'.join([header, sep, *body])

    async def _ocr_page_yandex_vision(self, image: Image.Image, page_num: int) -> PageExtractionResult:
        buff = io.BytesIO()
        image.save(buff, format='PNG')
        image_b64 = base64.b64encode(buff.getvalue()).decode('utf-8')

        headers = {'Content-Type': 'application/json'}
        if self.settings.yandex_api_key:
            headers['Authorization'] = f'Api-Key {self.settings.yandex_api_key}'
        elif self.settings.yandex_iam_token:
            headers['Authorization'] = f'Bearer {self.settings.yandex_iam_token}'

        payload = {
            'mimeType': 'PNG',
            'languageCodes': ['ru', 'en'],
            'model': 'page',
            'content': image_b64,
        }

        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(self.settings.yandex_vision_ocr_url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        blocks: list[str] = []
        confidences: list[float] = []
        for block in data.get('result', {}).get('textAnnotation', {}).get('blocks', []):
            for line in block.get('lines', []):
                words = [w.get('text', '') for w in line.get('words', []) if w.get('text')]
                if words:
                    blocks.append(' '.join(words))
                for w in line.get('words', []):
                    conf = w.get('confidence')
                    if conf is not None:
                        confidences.append(float(conf))

        confidence = statistics.mean(confidences) if confidences else 0.0
        page_md = f'## Страница {page_num}\n\n' + '\n'.join(blocks)
        return PageExtractionResult(page_num=page_num, markdown=page_md, confidence=confidence, mode='yandex_vision')

    def _ocr_page_paddle(self, image: Image.Image, page_num: int) -> PageExtractionResult:
        preprocessed = self.preprocess_image(image)
        bgr = cv2.cvtColor(np.array(preprocessed), cv2.COLOR_GRAY2BGR)

        structured = self.layout_engine(bgr)
        blocks: list[str] = []
        confidences: list[float] = []

        for item in structured:
            block_type = item.get('type', 'text')
            if block_type == 'table':
                html_table = item.get('res', {}).get('html', '')
                md_table = self._html_table_to_markdown(html_table)
                if md_table:
                    blocks.append(md_table)
            else:
                lines = item.get('res', [])
                if isinstance(lines, list):
                    text_lines = []
                    for line in lines:
                        text = (line.get('text') or '').strip()
                        if text:
                            text_lines.append(text)
                        conf = line.get('confidence')
                        if conf is not None:
                            confidences.append(float(conf))
                    if text_lines:
                        blocks.append('\n'.join(text_lines))

        if not blocks:
            raw_ocr = self.ocr.ocr(np.array(preprocessed), cls=True)
            for line in raw_ocr[0] if raw_ocr and raw_ocr[0] else []:
                text = line[1][0]
                conf = float(line[1][1])
                confidences.append(conf)
                blocks.append(text)

        confidence = statistics.mean(confidences) if confidences else 0.0
        page_md = f'## Страница {page_num}\n\n' + '\n\n'.join(blocks)
        return PageExtractionResult(page_num=page_num, markdown=page_md, confidence=confidence, mode='paddleocr')

    async def extract_pdf_with_metadata(self, pdf_bytes: bytes, user_id: str) -> ExtractionResult:
        doc = fitz.open(stream=pdf_bytes, filetype='pdf')
        pages: list[PageExtractionResult] = []
        ocr_confidences: list[float] = []

        for idx, page in enumerate(doc, start=1):
            native_text = page.get_text('text').strip()
            if len(native_text) >= 100:
                pages.append(
                    PageExtractionResult(
                        page_num=idx,
                        markdown=f'## Страница {idx}\n\n{native_text}',
                        confidence=1.0,
                        mode='native',
                    )
                )
                continue

            pix = page.get_pixmap(dpi=300, alpha=False)
            image = Image.open(io.BytesIO(pix.tobytes('png')))

            if self.settings.ocr_engine == 'yandex_vision' and (self.settings.yandex_api_key or self.settings.yandex_iam_token):
                result = await self._ocr_page_yandex_vision(image=image, page_num=idx)
            else:
                result = self._ocr_page_paddle(image=image, page_num=idx)

            pages.append(result)
            ocr_confidences.append(result.confidence)

        avg_conf = statistics.mean(ocr_confidences) if ocr_confidences else 1.0
        if avg_conf < 0.75:
            logger.warning('Low OCR confidence for user_id=%s: %.3f', user_id, avg_conf)
        else:
            logger.info('OCR confidence for user_id=%s: %.3f', user_id, avg_conf)

        return ExtractionResult(
            markdown='\n\n---\n\n'.join(page.markdown for page in pages),
            average_confidence=avg_conf,
            low_confidence=avg_conf < 0.65,
        )

    def extract_text_from_pdf(self, pdf_bytes: bytes, user_id: str) -> str:
        # Backward-compatible sync wrapper (uses paddle pipeline only).
        doc = fitz.open(stream=pdf_bytes, filetype='pdf')
        pages: list[PageExtractionResult] = []
        ocr_confidences: list[float] = []

        for idx, page in enumerate(doc, start=1):
            native_text = page.get_text('text').strip()
            if len(native_text) >= 100:
                pages.append(PageExtractionResult(idx, f'## Страница {idx}\n\n{native_text}', 1.0, 'native'))
                continue

            pix = page.get_pixmap(dpi=300, alpha=False)
            image = Image.open(io.BytesIO(pix.tobytes('png')))
            result = self._ocr_page_paddle(image=image, page_num=idx)
            pages.append(result)
            ocr_confidences.append(result.confidence)

        avg_conf = statistics.mean(ocr_confidences) if ocr_confidences else 1.0
        if avg_conf < 0.75:
            logger.warning('Low OCR confidence for user_id=%s: %.3f', user_id, avg_conf)
        return '\n\n---\n\n'.join(page.markdown for page in pages)

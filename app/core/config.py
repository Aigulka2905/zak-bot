from __future__ import annotations

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    app_name: str = 'Tender OCR Bot'
    debug: bool = False

    telegram_bot_token: str = Field(default='', alias='TELEGRAM_BOT_TOKEN')

    llm_provider: str = Field(default='yandex', alias='LLM_PROVIDER')  # yandex | gigachat | openai
    llm_model: str = Field(default='yandexgpt-pro-5.1', alias='LLM_MODEL')

    embedding_provider: str = Field(default='yandex', alias='EMBEDDING_PROVIDER')  # yandex | gigachat | openai
    embedding_model: str = Field(default='text-search-doc/latest', alias='EMBEDDING_MODEL')

    ocr_engine: str = Field(default='paddleocr', alias='OCR_ENGINE')  # paddleocr | yandex_vision

    # Yandex Cloud
    yandex_api_key: str = Field(default='', alias='YANDEX_API_KEY')
    yandex_folder_id: str = Field(default='', alias='YANDEX_FOLDER_ID')
    yandex_iam_token: str = Field(default='', alias='YANDEX_IAM_TOKEN')
    yandex_llm_url: str = Field(
        default='https://llm.api.cloud.yandex.net/foundationModels/v1/completion', alias='YANDEX_LLM_URL'
    )
    yandex_embeddings_url: str = Field(
        default='https://llm.api.cloud.yandex.net/foundationModels/v1/textEmbedding', alias='YANDEX_EMBEDDINGS_URL'
    )
    yandex_vision_ocr_url: str = Field(
        default='https://ocr.api.cloud.yandex.net/ocr/v1/recognizeText', alias='YANDEX_VISION_OCR_URL'
    )

    # GigaChat
    gigachat_client_id: str = Field(default='', alias='GIGACHAT_CLIENT_ID')
    gigachat_client_secret: str = Field(default='', alias='GIGACHAT_CLIENT_SECRET')
    gigachat_auth_url: str = Field(default='https://ngw.devices.sberbank.ru:9443/api/v2/oauth', alias='GIGACHAT_AUTH_URL')
    gigachat_base_url: str = Field(default='https://gigachat.devices.sberbank.ru/api/v1', alias='GIGACHAT_BASE_URL')
    gigachat_scope: str = Field(default='GIGACHAT_API_PERS', alias='GIGACHAT_SCOPE')

    # OpenAI fallback
    openai_api_key: str = Field(default='', alias='OPENAI_API_KEY')
    openai_model: str = Field(default='gpt-5-codex', alias='OPENAI_MODEL')

    postgres_dsn: str = Field(
        default='postgresql+asyncpg://postgres:postgres@postgres:5432/tender_bot', alias='POSTGRES_DSN'
    )
    redis_dsn: str = Field(default='redis://redis:6379/0', alias='REDIS_DSN')
    qdrant_url: str = Field(default='http://qdrant:6333', alias='QDRANT_URL')
    qdrant_api_key: str | None = Field(default=None, alias='QDRANT_API_KEY')

    files_dir: str = Field(default='/tmp/tender-bot/files', alias='FILES_DIR')
    max_file_size_mb: int = Field(default=50, alias='MAX_FILE_SIZE_MB')
    max_session_size_mb: int = Field(default=200, alias='MAX_SESSION_SIZE_MB')

    retention_days: int = Field(default=3, alias='RETENTION_DAYS')
    rate_limit_per_minute: int = Field(default=20, alias='RATE_LIMIT_PER_MINUTE')


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

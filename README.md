# Tender OCR Bot (223-ФЗ / коммерческие закупки)

MVP Telegram-бот + backend-сервис на FastAPI для OCR-анализа закупочной документации (включая сканы PDF) и ответов в формате RAG.

## Стек
- Python 3.12, FastAPI, Uvicorn
- aiogram 3.x
- YandexGPT Pro / GigaChat (с fallback)
- Yandex Embeddings (с fallback)
- PaddleOCR + PP-Structure (таблицы/layout), опционально Yandex Vision OCR
- PyMuPDF
- Qdrant, PostgreSQL, Redis

## Используемые российские ИИ
- Основной LLM: **YandexGPT Pro 5.1+**
- Альтернативный LLM: **GigaChat Max / GigaChat 2**
- Основные embeddings: **Yandex Embeddings**
- Данные не передаются в зарубежные модели при выборе провайдеров `yandex` / `gigachat`.
- Сервис использует исключительно российские модели ИИ, данные не покидают РФ.

## Запуск
1. Создайте `.env`:
```env
TELEGRAM_BOT_TOKEN=...
LLM_PROVIDER=yandex
LLM_MODEL=yandexgpt-pro-5.1
EMBEDDING_PROVIDER=yandex
EMBEDDING_MODEL=text-search-doc/latest
OCR_ENGINE=paddleocr

YANDEX_API_KEY=...
YANDEX_FOLDER_ID=...
# YANDEX_IAM_TOKEN=...

GIGACHAT_CLIENT_ID=...
GIGACHAT_CLIENT_SECRET=...

OPENAI_API_KEY=...  # fallback only
POSTGRES_DSN=postgresql+asyncpg://postgres:postgres@postgres:5432/tender_bot
REDIS_DSN=redis://redis:6379/0
QDRANT_URL=http://qdrant:6333
RETENTION_DAYS=3
```
2. Запустите:
```bash
docker compose up --build
```

## OCR-гибрид
- Пытаемся извлечь native text через `fitz.get_text("text")`.
- Если <100 символов на странице — OCR fallback:
  - рендер 300 DPI,
  - preprocess (contrast/sharpness/unsharp/binarization),
  - PaddleOCR + PP-Structure (tables/layout) **или** Yandex Vision OCR,
  - результат в Markdown с метками страниц.

## UX и качество
- Показывается средний confidence распознавания после анализа.
- Пороги качества:
  - `>0.80` — отлично (`🟢`)
  - `0.65–0.80` — приемлемо (`🟡`)
  - `<0.65` — низкое качество (`🔴`), бот рекомендует перезагрузить скан.
- Есть команда `/quality_check`.

## Ограничения MVP
- max file size: 50MB
- max session: 200MB
- rate limit: 20 req/min/user
- retention: 3–7 дней (настраивается через `RETENTION_DAYS`)

## Структура
```text
app/
  main.py
  bot/
    handlers.py
    states.py
  services/
    document_processor.py
    rag.py
    pdf_report.py
  db/
  core/config.py
```

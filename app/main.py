from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import redis.asyncio as redis
from aiogram import Bot, Dispatcher
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import ORJSONResponse
from loguru import logger
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qmodels
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.bot.handlers import router
from app.core.config import get_settings
from app.db.models import UploadedFile
from app.db.session import get_db_session

settings = get_settings()
bot = Bot(token=settings.telegram_bot_token)
dp = Dispatcher()
dp.include_router(router)
redis_client = redis.from_url(settings.redis_dsn, decode_responses=True)
qdrant = AsyncQdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


async def rate_limit(request: Request) -> None:
    user_id = request.headers.get('X-User-ID', 'anonymous')
    key = f'ratelimit:{user_id}'
    count = await redis_client.incr(key)
    if count == 1:
        await redis_client.expire(key, 60)
    if count > settings.rate_limit_per_minute:
        raise HTTPException(status_code=429, detail='Rate limit exceeded')


async def cleanup_task() -> None:
    while True:
        await asyncio.sleep(3600)
        cutoff = datetime.now(timezone.utc) - timedelta(days=settings.retention_days)

        # Delete old files on disk
        root = Path(settings.files_dir)
        if root.exists():
            for path in root.glob('*'):
                if datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc) < cutoff:
                    path.unlink(missing_ok=True)

        # Delete old vectors
        await qdrant.delete(
            collection_name='tender_chunks',
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key='created_at',
                            range=qmodels.DatetimeRange(lt=cutoff.isoformat()),
                        )
                    ]
                )
            ),
            wait=False,
        )
        logger.info('Cleanup cycle finished')


@asynccontextmanager
async def lifespan(_: FastAPI):
    bot_task = asyncio.create_task(dp.start_polling(bot))
    cleaner = asyncio.create_task(cleanup_task())
    logger.info('Bot polling started')
    yield
    cleaner.cancel()
    bot_task.cancel()
    await bot.session.close()


app = FastAPI(title=settings.app_name, debug=settings.debug, lifespan=lifespan, default_response_class=ORJSONResponse)


@app.get('/health')
async def health() -> dict[str, str]:
    return {'status': 'ok'}


@app.delete('/api/files/expired', dependencies=[Depends(rate_limit)])
async def delete_expired_files(db: AsyncSession = Depends(get_db_session)) -> dict[str, int]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=settings.retention_days)
    result = await db.execute(delete(UploadedFile).where(UploadedFile.created_at < cutoff))
    await db.commit()
    return {'deleted': result.rowcount or 0}

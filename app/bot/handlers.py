from __future__ import annotations

import uuid
from collections import defaultdict
from pathlib import Path

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message
from loguru import logger

from app.bot.states import UploadStates
from app.core.config import get_settings
from app.services.document_processor import DocumentProcessor
from app.services.rag import RAGService

router = Router()
settings = get_settings()
processor = DocumentProcessor()
rag_service = RAGService()

# user_id -> runtime state
sessions: dict[str, dict] = defaultdict(lambda: {'tenders': {}, 'current_tender_id': None, 'history': []})


def _confidence_badge(conf: float) -> str:
    if conf >= 0.80:
        return '🟢'
    if conf >= 0.65:
        return '🟡'
    return '🔴'


def _quality_message(conf: float) -> str:
    badge = _confidence_badge(conf)
    base = (
        f'{badge} Средний confidence распознавания: {conf:.2f} '
        '(выше 0.80 — отлично, 0.65–0.80 — приемлемо, ниже — возможны неточности)'
    )
    if conf < 0.65:
        base += '\nКачество распознавания низкое. Рекомендуем загрузить скан в лучшем разрешении или с текстовым слоем.'
    return base


def _tender_menu(user_id: str) -> InlineKeyboardMarkup:
    state = sessions[user_id]
    buttons = [
        [InlineKeyboardButton(text='🆕 Новая закупка', callback_data='tender:new')],
        [InlineKeyboardButton(text='♻️ Сбросить текущую', callback_data='tender:reset')],
    ]
    for tender_id, tender_name in list(state['tenders'].items())[:8]:
        buttons.append([InlineKeyboardButton(text=f'📁 {tender_name}', callback_data=f'tender:switch:{tender_id}')])
    return InlineKeyboardMarkup(inline_keyboard=buttons)


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    user_id = str(message.from_user.id)
    if not sessions[user_id]['current_tender_id']:
        tender_id = str(uuid.uuid4())
        sessions[user_id]['current_tender_id'] = tender_id
        sessions[user_id]['tenders'][tender_id] = 'Закупка 1'
    await state.set_state(UploadStates.waiting_for_files)
    await message.answer(
        'Привет! Отправьте 1–5 PDF/DOCX файлов для анализа закупочной документации.',
        reply_markup=_tender_menu(user_id),
    )


@router.message(Command('quality_check'))
async def quality_check(message: Message) -> None:
    user_id = str(message.from_user.id)
    last_conf = sessions[user_id].get('last_confidence')
    if last_conf is None:
        await message.answer('Пока нет данных по качеству. Загрузите хотя бы один PDF.')
        return
    await message.answer(_quality_message(float(last_conf)))


@router.callback_query(F.data == 'tender:new')
async def tender_new(callback: CallbackQuery) -> None:
    user_id = str(callback.from_user.id)
    new_id = str(uuid.uuid4())
    count = len(sessions[user_id]['tenders']) + 1
    sessions[user_id]['tenders'][new_id] = f'Закупка {count}'
    sessions[user_id]['current_tender_id'] = new_id
    await callback.message.answer(f'Создана новая закупка: {sessions[user_id]["tenders"][new_id]}')
    await callback.answer()


@router.callback_query(F.data == 'tender:reset')
async def tender_reset(callback: CallbackQuery) -> None:
    user_id = str(callback.from_user.id)
    sessions[user_id]['history'] = []
    sessions[user_id]['last_confidence'] = None
    await callback.message.answer('Текущий контекст закупки сброшен. Можно загружать документы заново.')
    await callback.answer()


@router.callback_query(F.data.startswith('tender:switch:'))
async def tender_switch(callback: CallbackQuery) -> None:
    user_id = str(callback.from_user.id)
    tender_id = callback.data.split(':', maxsplit=2)[2]
    if tender_id not in sessions[user_id]['tenders']:
        await callback.answer('Закупка не найдена', show_alert=True)
        return
    sessions[user_id]['current_tender_id'] = tender_id
    await callback.message.answer(f'Переключено на: {sessions[user_id]["tenders"][tender_id]}')
    await callback.answer()


@router.message(UploadStates.waiting_for_files, F.document)
async def handle_upload(message: Message, state: FSMContext) -> None:
    user_id = str(message.from_user.id)
    document = message.document
    if not document:
        return

    if document.file_size and document.file_size > settings.max_file_size_mb * 1024 * 1024:
        await message.answer(f'Файл слишком большой. Лимит: {settings.max_file_size_mb} MB.')
        return

    session_size = sessions[user_id].get('session_size', 0) + (document.file_size or 0)
    if session_size > settings.max_session_size_mb * 1024 * 1024:
        await message.answer(f'Превышен лимит сессии: {settings.max_session_size_mb} MB.')
        return
    sessions[user_id]['session_size'] = session_size

    bot = message.bot
    file = await bot.get_file(document.file_id)
    file_data = await bot.download_file(file.file_path)
    file_bytes = file_data.read()

    if not sessions[user_id]['current_tender_id']:
        tender_id = str(uuid.uuid4())
        sessions[user_id]['current_tender_id'] = tender_id
        sessions[user_id]['tenders'][tender_id] = 'Закупка 1'

    tender_id = sessions[user_id]['current_tender_id']
    await message.answer('Анализирую документы (OCR + таблицы)…')

    suffix = Path(document.file_name or '').suffix.lower()
    confidence = 1.0
    if suffix == '.pdf':
        extraction = await processor.extract_pdf_with_metadata(file_bytes, user_id)
        markdown = extraction.markdown
        confidence = extraction.average_confidence
    else:
        markdown = (file_bytes.decode('utf-8', errors='ignore')[:5000]).strip() or 'Не удалось извлечь DOCX текст в MVP.'

    sessions[user_id]['last_confidence'] = confidence

    count = await rag_service.upsert_document(
        user_id=user_id,
        tender_id=tender_id,
        file_name=document.file_name or 'unknown',
        markdown_text=markdown,
    )
    logger.info('Stored %s chunks for user=%s tender=%s file=%s', count, user_id, tender_id, document.file_name)

    await state.set_state(UploadStates.ready_for_questions)
    await message.answer(
        'Готово. Теперь задавайте вопросы по документам.\n' + _quality_message(confidence),
        reply_markup=_tender_menu(user_id),
    )


@router.message(UploadStates.ready_for_questions, F.text)
async def answer_question(message: Message) -> None:
    user_id = str(message.from_user.id)
    query = message.text or ''
    tender_id = sessions[user_id].get('current_tender_id')
    if not tender_id:
        await message.answer('Сначала выберите или создайте закупку.')
        return

    chunks = await rag_service.search(user_id=user_id, tender_id=tender_id, query=query, limit=12)
    context = '\n\n'.join(chunk.get('text', '') for chunk in chunks)

    if not context.strip():
        await message.answer('Контекст не найден в текущей закупке. Загрузите документы заново.')
        return

    history: list[str] = sessions[user_id].setdefault('history', [])
    answer = await rag_service.generate_answer(question=query, context=context, history=history)
    history.extend([f'Q: {query}', f'A: {answer}'])
    sessions[user_id]['history'] = history[-8:]

    confidence = float(sessions[user_id].get('last_confidence', 1.0))
    await message.answer(f'{answer}\n\n{_quality_message(confidence)}')

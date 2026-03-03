from aiogram.fsm.state import State, StatesGroup


class UploadStates(StatesGroup):
    waiting_for_files = State()
    ready_for_questions = State()

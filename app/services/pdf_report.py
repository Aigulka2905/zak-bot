from __future__ import annotations

from datetime import datetime


def build_markdown_report(question: str, answer: str, sources: list[dict]) -> str:
    ts = datetime.utcnow().isoformat()
    source_lines = '\n'.join(
        f"- {idx + 1}. `{src.get('file_name', 'unknown')}`, стр. {src.get('page_num', '?')}"
        for idx, src in enumerate(sources)
    )
    return (
        f"# Отчёт по вопросу\n\n"
        f"**Дата:** {ts} UTC\n\n"
        f"## Вопрос\n{question}\n\n"
        f"## Ответ\n{answer}\n\n"
        f"## Источники\n{source_lines}\n"
    )

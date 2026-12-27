# lab02-knowledge

Агент, який відповідає за нотатками Obsidian: `kb-vault` містить сховище, `kb-agent` індексує його в Chroma і шукає в ньому.

    cd kb-agent
    cp .env.example .env              # додати ключ Gemini API
    uv run python -m kb.indexer
    uv run python main.py "Яка найбільша довжина рядка коду?"
    uv run pytest

- `KB-CARD.md`: паспорт бази знань
- `kb-agent/eval/`: контрольний набір, результати пошуку й експерименту
- `report.pdf`: звіт

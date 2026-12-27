import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore


def test_incremental_reindex(vault, store):
    total = index_vault(vault, store, 800).added
    assert index_vault(vault, store, 800).unchanged == total

    note = vault / "Рефакторинг/Rename.md"
    note.write_text(note.read_text(encoding="utf-8") + "\nНовий абзац.\n", encoding="utf-8")
    (vault / "Інструменти/rustfmt.md").unlink()

    report = index_vault(vault, store, 800)
    assert (report.updated, report.deleted, report.unchanged) == (1, 1, total - 2)
    assert "Інструменти/rustfmt.md" not in store.indexed_hashes()


def test_tag_filter(vault, store):
    index_vault(vault, store, 800)
    hits = store.search("правила", 10, tag="Рефакторинг")

    assert hits
    assert all(hit.path.startswith("Рефакторинг/") for hit in hits)


def test_another_embedder_is_rejected(client):
    KnowledgeStore(HashEmbedder(256), "kb_one", client)

    with pytest.raises(EmbedderMismatch):
        KnowledgeStore(HashEmbedder(128), "kb_one", client)

import pytest

from kb.chunker import chunk_note, split_sections
from kb.vault import iter_notes, parse_note, resolve_note_path


def test_note_has_tags_and_links(vault):
    note = parse_note(vault, vault / "Рефакторинг/Rename.md")

    assert note.tags == ["рефакторинг"]
    assert note.links == ["Іменування"]


def test_every_link_leads_to_a_note(vault):
    notes = list(iter_notes(vault))
    titles = {note.title for note in notes}

    assert all(note.links and set(note.links) <= titles for note in notes)


@pytest.mark.parametrize("path", ["../../.ssh/id_rsa", "/etc/passwd", "LumiRum/../../x"])
def test_path_outside_the_vault_is_rejected(vault, path):
    with pytest.raises(ValueError):
        resolve_note_path(vault, path)


def test_sections_follow_headings_outside_code():
    body = "Вступ\n## Перший\nтекст\n```\n# не заголовок\n```\n## Другий\nкінець"

    assert [heading for heading, _ in split_sections(body)] == ["", "Перший", "Другий"]


def test_long_section_is_split_by_paragraphs(vault):
    note = parse_note(vault, vault / "Рефакторинг/Extract Method.md")

    assert len(chunk_note(note, 100)) > len(chunk_note(note, 800))

"""Unit tests for the document module."""

from pathlib import Path

from tgedr_ghragchat.document.document import Document, Documents


def test_document_model_fields() -> None:
    """Create a document with its type, source, and text content."""
    doc = Document(type="guide", source="guide/example.md", text="Content")
    assert doc.type == "guide"
    assert doc.source == "guide/example.md"
    assert doc.text == "Content"


def test_documents_load_markdown_files_grouped_by_folder(tmp_path: Path) -> None:
    """Load nested Markdown files and use their immediate parent folder as type."""
    guide = tmp_path / "guides"
    nested = guide / "nested"
    nested.mkdir(parents=True)
    (guide / "first.md").write_text("First", encoding="utf-8")
    (nested / "second.md").write_text("Second", encoding="utf-8")
    (guide / "ignored.txt").write_text("Ignored", encoding="utf-8")
    (tmp_path / "reference").mkdir()

    loaded = Documents.load(tmp_path)

    assert len(loaded.documents) == 2
    assert {(item.type, item.text) for item in loaded.documents} == {
        ("guides", "First"),
        ("guides", "Second"),
    }
    assert all(Path(item.source).is_absolute() for item in loaded.documents)

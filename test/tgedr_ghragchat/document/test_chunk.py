"""Unit tests for the doc_chunk module."""

from tgedr_ghragchat.document.chunk import Chunk, Result


def test_doc_chunk_as_result_combines_text_and_metadata() -> None:
    """Convert a structured chunk to searchable content and metadata."""
    chunk = Chunk(
        headline="Heading",
        summary="Summary text",
        original_text="Original text",
        type="guide",
        source="guide/example.md",
    )
    result = chunk.as_result()
    assert result.page_content == "Heading\n\nSummary text\n\nOriginal text"
    assert result.metadata == {"source": "guide/example.md", "type": "guide"}


def test_result_model_fields() -> None:
    """Create a result with content and metadata."""
    result = Result(page_content="content", metadata={"source": "a.md"})
    assert result.page_content == "content"
    assert result.metadata == {"source": "a.md"}

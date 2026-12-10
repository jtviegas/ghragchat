"""Document chunking utilities for processing and representing document content."""  # noqa: A005

from pydantic import BaseModel, Field


class Result(BaseModel):
    """A chunk of a document with its content and associated metadata."""

    page_content: str
    metadata: dict


class Chunk(BaseModel):
    """A structured representation of a document chunk with headline, summary, and original text."""

    headline: str = Field(
        description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query",
    )
    summary: str = Field(description="A few sentences summarizing the content of this chunk to answer common questions")
    original_text: str = Field(
        description="The original text of this chunk from the provided document, exactly as is, not changed in any way"
    )
    type: str = Field(description="The type of the document this chunk belongs to")
    source: str = Field(description="The source path of the document this chunk belongs to")

    def as_result(self) -> Result:
        """Convert this chunk into a Result with combined content and metadata."""
        metadata = {"source": self.source, "type": self.type}
        return Result(
            page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,
            metadata=metadata,
        )

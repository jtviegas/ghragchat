"""Document chunking utilities.

This module provides:
- chunk_document: split a document into smaller chunks for retrieval.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import json
from pathlib import Path

from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential
from tgedr_ghragchat.model import Model

logger = logging.getLogger(__name__)
wait = wait_exponential(multiplier=1, min=10, max=240)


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


class Document(BaseModel):
    """A document with its type, source path, and text content."""

    type: str
    source: str
    text: str


@dataclass
class Documents:
    """A collection of documents loaded from a directory."""

    documents: list[Document]

    @staticmethod
    def load(key: Path) -> "Documents":  # noqa: D102
        logger.info(f"[load|in]{key}")
        documents = []

        for folder in key.iterdir():
            doc_type = folder.name
            for file in folder.rglob("*.md"):
                with file.open(encoding="utf-8") as f:
                    documents.append(Document(type=doc_type, source=file.as_posix(), text=f.read()))

        logger.info(f"[load|out] Loaded {len(documents)} documents")
        return Documents(documents=documents)


class Chunker(ABC):
    """Utility class for chunking documents into smaller pieces."""

    @abstractmethod
    def chunk_it(self, documents: Documents) -> list[Chunk]:
        """Chunk each document into a list of Chunk objects."""


class ModelChunker(Chunker):
    """Utility class for chunking documents into smaller pieces."""

    def make_prompt(self, document: Document):  # noqa: ANN201, D102
        return f"""
      You take a document and you devise an `headline` describing it in one sentence and a `summary` describing the whole content in a paragraph.
      Return the result as a JSON object with `headline`, `summary`, and `original_text` fields.

      Here is the document:

      {document.text}

      Respond with the JSON object.
      """

    def make_message(self, document: Document):  # noqa: ANN201, D102
        return {"role": "user", "content": self.make_prompt(document)}

    @retry(wait=wait)
    def process_document(self, document: Document) -> Chunk:  # noqa: D102
        logger.info(f"[process_document|in] Processing document from {document.source}")
        message = self.make_message(document)
        response = Model.instance().text_chat(messages=[message])
        chunk: Chunk = Chunk(**(json.loads(response)), source=document.source, type=document.type)
        logger.info(
            f"[process_document|out] Processed document from {document.source} into chunk with headline: {chunk.headline}"
        )
        return chunk

    def chunk_it(self, documents: Documents) -> list[Chunk]:
        """Chunk each document in the collection into a list of Chunk objects."""
        logger.info(f"[chunk_it|in] Processing {len(documents.documents)} documents")
        chunks: list[Chunk] = [self.process_document(document) for document in documents.documents]
        logger.info(f"[chunk_it|out] Processed {len(chunks)} chunks")
        return chunks

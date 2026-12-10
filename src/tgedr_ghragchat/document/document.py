"""Document models and loading utilities.

This module provides:
- Document: a document with its type, source path, and text content;
- Documents: a collection of documents loaded from a directory.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from pydantic import BaseModel


logger = logging.getLogger(__name__)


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

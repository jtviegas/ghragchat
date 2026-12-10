"""Utilities for chunking documents into smaller pieces."""

from abc import ABC, abstractmethod

from tgedr_ghragchat.document.chunk import Chunk
from tgedr_ghragchat.document.document import Document


class Chunker(ABC):
    """Utility class for chunking documents into smaller pieces."""

    @abstractmethod
    def chunkify(self, documents: list[Document]) -> list[Chunk]:
        """Chunk each document into a list of Chunk objects."""

"""Abstract interface for persistent vector database wrappers."""

from abc import ABC, abstractmethod
from typing import Any
from tgedr_ghragchat.document.chunk import Chunk, Result


class VectorDbWrapper(ABC):
    """Interface for a persistent vector database wrapper."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize the wrapper.

        Args:
            config: Optional configuration dictionary for the wrapper.
        """
        self._config = config

    @abstractmethod
    def add(self, collection: str, chunks: list[Chunk]) -> None:
        """Add chunks to a collection, creating it if it does not exist."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, collection: str) -> None:
        """Delete a collection from the vector database.

        Args:
            collection: Name of the collection to delete.
        """
        raise NotImplementedError

    @abstractmethod
    def get(self, collection: str) -> list[Result]:
        """Retrieve all documents from a collection.

        Args:
            collection: Name of the collection to retrieve from.

        Returns:
            List of all results in the collection.
        """
        raise NotImplementedError

    @abstractmethod
    def query(self, collection: str, text: str) -> list[Result]:
        """Query a collection for the most relevant chunks to the given text.

        Args:
            collection: Name of the collection to query.
            text: Text to search for in the collection.

        Returns:
            List of relevant results, reranked and limited to retrieval K.
        """
        raise NotImplementedError

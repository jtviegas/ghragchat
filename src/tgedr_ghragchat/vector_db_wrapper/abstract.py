"""Abstract interface for persistent vector database wrappers."""

from abc import ABC, abstractmethod
from typing import Any
from tgedr_ghragchat.document.chunk import Chunk, Result


class VectorDbWrapper(ABC):
    """Interface for a persistent vector database wrapper."""

    CONFIG_KEY_DEFAULT_COLLECTION = "default_collection"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize the wrapper.

        Args:
            config: Optional configuration dictionary for the wrapper.
        """
        self._config = config

    @abstractmethod
    async def add(self, chunks: list[Chunk], collection: str = "default") -> None:
        """Add chunks to a collection, creating it if it does not exist."""
        raise NotImplementedError

    @abstractmethod
    async def delete(self, collection: str = "default") -> None:
        """Delete a collection from the vector database.

        Args:
            collection: Name of the collection to delete.
        """
        raise NotImplementedError

    @abstractmethod
    async def get(self, collection: str = "default") -> list[Result]:
        """Retrieve all documents from a collection.

        Args:
            collection: Name of the collection to retrieve from.

        Returns:
            List of all results in the collection.
        """
        raise NotImplementedError

    @abstractmethod
    async def query(self, text: str, collection: str = "default") -> list[Result]:
        """Query a collection for the most relevant chunks to the given text.

        Args:
            text: Text to search for in the collection.
            collection: Name of the collection to query.

        Returns:
            List of relevant results, reranked and limited to retrieval K.
        """
        raise NotImplementedError

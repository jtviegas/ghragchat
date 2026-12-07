"""Wrapper around a ChromaDB persistent vector store."""

from abc import ABC, abstractmethod
import logging
from chromadb import PersistentClient
from tgedr_ghragchat.model import Model
from tgedr_ghragchat.ranker import DefaultRanker
from tgedr_ghragchat.settings import Settings
from tgedr_ghragchat.doc_chunker import Chunk, Result


logger = logging.getLogger(__name__)


class VectorDbWrapper(ABC):
    """Interface for a persistent vector database wrapper."""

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
    def query(self, collection: str, text: str) -> list[Result]:
        """Query a collection for the most relevant chunks to the given text.

        Args:
            collection: Name of the collection to query.
            text: Text to search for in the collection.

        Returns:
            List of relevant results, reranked and limited to retrieval K.
        """
        raise NotImplementedError


class DefaultVectorDbWrapper(VectorDbWrapper):
    """Wrapper around a persistent ChromaDB vector store."""

    def __init__(self, path: str | None = None, ranker: DefaultRanker | None = None) -> None:
        """Initialize the wrapper with a persistent ChromaDB client."""
        self._settings = Settings()
        self._RETRIEVAL_K = self._settings.vector_retrieval_k
        db_path: str = path or self._settings.vector_db_url
        self._client = PersistentClient(path=db_path)
        self._ranker = ranker if ranker is not None else DefaultRanker()

    def delete(self, collection: str) -> None:
        """Delete a collection from the persistent ChromaDB client.

        Args:
            collection: Name of the collection to delete.
        """
        logger.info(f"[delete|in] ({collection})")
        if collection in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(name=collection)
        logger.info("[delete|out]")

    def add(self, collection: str, chunks: list[Chunk]) -> None:
        """Add chunks to a collection, creating it if it does not exist."""
        logger.info(f"[add|in] ({collection}, {len(chunks)})")
        if collection not in [c.name for c in self._client.list_collections()]:
            self._client.create_collection(name=collection)
        coll = self._client.get_collection(name=collection)

        chunk_results = [chunk.as_result() for chunk in chunks]
        texts = [chunk_result.page_content for chunk_result in chunk_results]
        vectors = Model.instance().create_embeddings(texts)
        ids = [str(i) for i in range(len(chunks))]
        metas = [chunk_result.metadata for chunk_result in chunk_results]
        coll.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
        logger.info(f"[add] ({collection}) Vectorstore with {coll.count()} documents")
        logger.info("[add|out]")

    def query(self, collection: str, text: str) -> list[Result]:
        """Query a collection for the most relevant chunks to the given text.

        Args:
            collection: Name of the collection to query.
            text: Text to search for in the collection.

        Returns:
            List of relevant results, reranked and limited to retrieval K.
        """
        logger.info(f"[query|in] ({collection}, {text[:50]}...)")
        vectors = Model.instance().create_embeddings([text])
        coll = self._client.get_collection(name=collection)
        results = coll.query(query_embeddings=vectors, n_results=self._RETRIEVAL_K)
        chunks = [
            Result(page_content=result[0], metadata=result[1])
            for result in zip(results["documents"][0], results["metadatas"][0], strict=True)
        ]
        reranked = self._ranker.rerank(text, chunks)
        return reranked[: self._RETRIEVAL_K]

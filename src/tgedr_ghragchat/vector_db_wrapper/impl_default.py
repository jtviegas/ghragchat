"""Default vector database wrapper implementation backed by ChromaDB."""

from typing import Any
from tempfile import TemporaryDirectory
import logging

from tgedr_ghragchat.ranker.abstract import Ranker
from tgedr_ghragchat.utils import get_config_var
from tgedr_ghragchat.vector_db_wrapper.abstract import VectorDbWrapper
from tgedr_ghragchat.vector_db_wrapper.abstract import Result
from tgedr_ghragchat.document.chunk import Chunk
from tgedr_ghragchat.model.abstract import Model
from tgedr_pycommons.utils.reflection import UtilsReflection
from chromadb import PersistentClient


logger = logging.getLogger(__name__)


class ImplDefault(VectorDbWrapper):
    """Wrapper around a persistent ChromaDB vector store."""

    CONFIG_VAR_STORAGE_URL = "vectordbwrapper_storage_url"
    CONFIG_VAR_RETRIEVAL_K = "vectordbwrapper_retrieval_k"
    CONFIG_VAR_RANKER_IMPL = "vectordbwrapper_ranker_impl"

    __DEFAULT_RETRIEVAL_K = 10
    __DEFAULT_RANKER_IMPL = "tgedr_ghragchat.ranker.impl_default.ImplDefault"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize the vector database wrapper.

        Args:
            config: Optional configuration mapping used to resolve storage URL,
                retrieval K, and ranker implementation. Defaults to None.
        """
        super().__init__(config)
        self.__default_dir = TemporaryDirectory(prefix="vectordbwrapper-")
        storage_url = get_config_var(name=self.CONFIG_VAR_STORAGE_URL, config=config, default=self.__default_dir.name)
        self._client = PersistentClient(path=storage_url)
        self._retrieval_k = get_config_var(
            name=self.CONFIG_VAR_RETRIEVAL_K, config=config, default=self.__DEFAULT_RETRIEVAL_K
        )
        ranker_impl = get_config_var(
            name=self.CONFIG_VAR_RANKER_IMPL, config=config, default=self.__DEFAULT_RANKER_IMPL
        )
        self._ranker = UtilsReflection.load_class(ranker_impl, parent_check=Ranker)()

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

    def get(self, collection: str) -> list[Result]:
        """Retrieve all documents from a collection.

        Args:
            collection: Name of the collection to retrieve from.

        Returns:
            List of all results in the collection.
        """
        logger.info(f"[get|in] ({collection})")
        coll = self._client.get_collection(name=collection)
        results = coll.query(query_embeddings=[], n_results=coll.count())
        chunks = [
            Result(page_content=result[0], metadata=result[1])
            for result in zip(results["documents"][0], results["metadatas"][0], strict=True)
        ]
        logger.info(f"[get] ({collection}) Retrieved {len(chunks)} documents")
        logger.info("[get|out]")
        return chunks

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
        results = coll.query(query_embeddings=vectors, n_results=self._retrieval_k)
        chunks = [
            Result(page_content=result[0], metadata=result[1])
            for result in zip(results["documents"][0], results["metadatas"][0], strict=True)
        ]
        reranked = self._ranker.rerank(text, chunks)
        return reranked[: self._retrieval_k]

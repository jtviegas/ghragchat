"""Default vector database wrapper implementation backed by ChromaDB."""

import asyncio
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

    async def _run_sync(self, fn: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return await asyncio.to_thread(fn, *args, **kwargs)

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

    def _del_col(self, collection: str) -> None:
        logger.info(f"[_del_col|in] ({collection})")
        if collection in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(name=collection)
        logger.info(f"[_del_col|out] ({collection})")

    async def delete(self, collection: str = "default") -> None:
        """Delete a collection from the persistent ChromaDB client.

        Args:
            collection: Name of the collection to delete.
        """
        logger.info(f"[delete|in] ({collection})")
        await self._run_sync(self._del_col, collection)
        logger.info("[delete|out]")

    async def add(self, chunks: list[Chunk], collection: str = "default") -> None:
        """Add chunks to a collection, creating it if it does not exist."""
        logger.info(f"[add|in] ({collection}, {len(chunks)})")
        if collection not in [c.name for c in await self._run_sync(self._client.list_collections)]:
            await self._run_sync(self._client.create_collection, name=collection)
        coll = await self._run_sync(self._client.get_collection, name=collection)

        chunk_results = [chunk.as_result() for chunk in chunks]
        texts = [chunk_result.page_content for chunk_result in chunk_results]
        vectors = await Model.instance().create_embeddings(texts)
        ids = [str(i) for i in range(len(chunks))]
        metas = [chunk_result.metadata for chunk_result in chunk_results]
        await self._run_sync(coll.add, ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
        logger.info(f"[add] ({collection}) Vectorstore with {await self._run_sync(coll.count)} documents")
        logger.info("[add|out]")

    def _get_col(self, collection: str) -> list[Result]:
        logger.info(f"[_get_col|in] ({collection})")

        coll = self._client.get_collection(name=collection)
        results = coll.get()
        chunks = [
            Result(page_content=document, metadata=metadata)
            for document, metadata in zip(results["documents"], results["metadatas"], strict=True)
        ]
        logger.info(f"[_get_col] ({collection}) Retrieved {len(chunks)} documents")
        logger.info("[_get_col|out]")
        return chunks

    async def get(self, collection: str = "default") -> list[Result]:
        """Retrieve all documents from a collection.

        Args:
            collection: Name of the collection to retrieve from.

        Returns:
            List of all results in the collection.
        """
        logger.info(f"[get|in] ({collection})")
        chunks = await self._run_sync(self._get_col, collection)
        logger.info("[get|out]")
        return chunks

    async def query(self, text: str, collection: str = "default") -> list[Result]:
        """Query a collection for the most relevant chunks to the given text.

        Args:
            text: Text to search for in the collection.
            collection: Name of the collection to query.

        Returns:
            List of relevant results, reranked and limited to retrieval K.
        """
        logger.info(f"[query|in] ({collection}, {text[:50]}...)")
        vectors = await Model.instance().create_embeddings([text])
        coll = await self._run_sync(self._client.get_collection, name=collection)
        results = await self._run_sync(coll.query, query_embeddings=vectors, n_results=self._retrieval_k)
        chunks = [
            Result(page_content=result[0], metadata=result[1])
            for result in zip(results["documents"][0], results["metadatas"][0], strict=True)
        ]
        reranked = await self._ranker.rerank(text, chunks)
        return reranked[: self._retrieval_k]

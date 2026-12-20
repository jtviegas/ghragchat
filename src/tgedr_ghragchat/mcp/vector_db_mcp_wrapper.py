"""Wrapper that wires a vector database, a store and an MCP server together."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, ClassVar
from tgedr_dataops_abs.store import Store
from mcp.server import MCPServer
import asyncio

from tgedr_pycommons.utils.reflection import UtilsReflection
from tgedr_ghragchat.document.chunk import Chunk  # noqa: TC001
from tgedr_ghragchat.document.document import Documents
from tgedr_ghragchat.mcp.base_vector_db_mcp import BaseVectorDbMcp
from tgedr_ghragchat.utils import get_config_var
from tgedr_ghragchat.vector_db_wrapper.abstract import VectorDbWrapper
from tgedr_ghragchat.chunker.impl_model import ImplModel


logger = logging.getLogger(__name__)


class VectorDbMcpWrapper:
    """Wrapper that wires a vector database, a store and an MCP server together."""

    CONFIG_KEY_VECTORDBMCP_DB_IMPL_CLASS: ClassVar[str] = "vectordbmcp_db_impl_class"
    CONFIG_KEY_VECTORDBMCP_STORE_IMPL_CLASS: ClassVar[str] = "vectordbmcp_store_impl_class"
    CONFIG_KEY_VECTORDBMCP_STORE_KEY: ClassVar[str] = "vectordbmcp_store_key"
    CONFIG_KEY_VECTORDBMCP_MCP_IMPL_CLASS: ClassVar[str] = "vectordbmcp_mcp_impl_class"

    __DEFAULT_VECTOR_DB_WRAPPER_IMPL: ClassVar[str] = "tgedr_ghragchat.vector_db_wrapper.impl_default.ImplDefault"
    __DEFAULT_STORE_IMPL: ClassVar[str] = "tgedr_dataops.store.hf_file_store.HuggingFaceFileStore"
    __DEFAULT_MCP_IMPL: ClassVar[str] = "tgedr_ghragchat.mcp.vector_db_mcp.VectorDbMcp"
    __DEFAULT_STORE_KEY: ClassVar[str] = "jtviegas/repo_readme"
    __MCP_NAME: ClassVar[str] = "VectorDbMcpWrapper"

    async def init(self) -> None:
        """Load documents from the store, chunkify them and add them to the vector database."""
        logger.info("[init|in]")
        files = self._store.list(key=self._store_key)
        docs: Documents | None = None
        with TemporaryDirectory() as tmp_dir:
            for file in files:
                self._store.get(self._store_key, filepath=file, targetpath=tmp_dir)
            docs = Documents.load(Path(tmp_dir))

        chunks: list[Chunk] = await ImplModel().chunkify(docs.documents)
        await self._vector_db.add(chunks)
        logger.info("[init|out]")

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialize the wrapper by wiring the vector database, store and MCP server.

        Args:
            config: Optional configuration mapping used to resolve the implementation
                classes, the store key and other settings. Defaults to None.
        """
        logger.info(f"[__init__|in] ({config})")
        self._config = config
        db_impl_class: str = get_config_var(
            self.CONFIG_KEY_VECTORDBMCP_DB_IMPL_CLASS, self.__DEFAULT_VECTOR_DB_WRAPPER_IMPL, config
        )
        self._vector_db: VectorDbWrapper = UtilsReflection.load_class(db_impl_class, parent_check=VectorDbWrapper)(
            config
        )

        store_impl_class: str = get_config_var(
            self.CONFIG_KEY_VECTORDBMCP_STORE_IMPL_CLASS, self.__DEFAULT_STORE_IMPL, config
        )
        self._store = UtilsReflection.load_class(store_impl_class, parent_check=Store)()

        self._store_key = get_config_var(self.CONFIG_KEY_VECTORDBMCP_STORE_KEY, self.__DEFAULT_STORE_KEY, config)

        config_for_mcp = {
            BaseVectorDbMcp.CONFIG_KEY_NAME: self.__MCP_NAME,
            BaseVectorDbMcp.CONFIG_KEY_VECTOR_DB: self._vector_db,
        }

        mcp_impl = UtilsReflection.load_class(
            get_config_var(self.CONFIG_KEY_VECTORDBMCP_MCP_IMPL_CLASS, self.__DEFAULT_MCP_IMPL, config)
        )(config_for_mcp)

        self._mcp_impl: BaseVectorDbMcp = mcp_impl
        self._mcp = mcp_impl.mcp
        logger.info("[__init__|out]")

    def run(self) -> None:
        """Start the MCP server using the transport and port configured by the MCP implementation."""
        logger.info("[run|in]")
        self._mcp_impl.run()
        logger.info("[run|out]")

    @property
    def mcp(self) -> MCPServer:
        """Return the underlying MCP server instance."""
        logger.info("[mcp|in]")
        logger.info("[mcp|out]")
        return self._mcp


async def main() -> VectorDbMcpWrapper:
    """Create and initialise the vector database MCP server."""
    o: VectorDbMcpWrapper = VectorDbMcpWrapper()
    await o.init()
    return o


if __name__ == "__main__":
    asyncio.run(main()).run()

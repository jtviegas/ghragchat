"""Abstract MCP server exposing vector database operations as tools.

This module provides:
- VectorDbServer: abstract base class that loads a vector db wrapper and
  bootstraps an MCP server exposing its operations as tools.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar
from mcp.server import MCPServer

from tgedr_ghragchat.vector_db_wrapper.abstract import VectorDbWrapper
from tgedr_pycommons.utils.reflection import UtilsReflection
from tgedr_ghragchat.utils import get_config_var


class AbstractVectorDbServer(ABC):
    """MCP server exposing vector database operations as tools.

    Usage: uv run python -m tgedr_ghragchat.mcp.vector_db_abstract_server
    """

    CONFIG_KEY_NAME: ClassVar[str] = "vectordbserver_name"
    CONFIG_KEY_VECTOR_DB_WRAPPER_IMPL: ClassVar[str] = "vectordbserver_vector_db_wrapper_impl"
    CONFIG_KEY_PORT: ClassVar[str] = "vectordbserver_port"

    __DEFAULT_NAME: ClassVar[str] = "DefaultVectorDbServer"
    __DEFAULT_VECTOR_DB_WRAPPER_IMPL: ClassVar[str] = "tgedr_ghragchat.vector_db_wrapper.impl_default.ImplDefault"
    __DEFAULT_PORT: ClassVar[int] = 8000

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialise the server, loading the vector db wrapper and registering tools.

        Args:
            config: Optional configuration mapping used to resolve the server name
                and the vector db wrapper implementation.
        """
        self._config = config
        vector_db_impl: str = get_config_var(
            self.CONFIG_KEY_VECTOR_DB_WRAPPER_IMPL, self.__DEFAULT_VECTOR_DB_WRAPPER_IMPL, config
        )
        self._vector_db: VectorDbWrapper = UtilsReflection.load_class(vector_db_impl, parent_check=VectorDbWrapper)(
            config
        )
        self._mcp = MCPServer(get_config_var(self.CONFIG_KEY_NAME, self.__DEFAULT_NAME, config))
        self._port = get_config_var(self.CONFIG_KEY_PORT, self.__DEFAULT_PORT, config)
        self._bootstrap()

    def run(self) -> None:
        """Start the MCP server using the streamable HTTP transport."""
        self._mcp.run("streamable-http", port=self._port)

    @abstractmethod
    def _bootstrap(self) -> None:
        # self._mcp.add_tool(self.add)  # noqa: ERA001
        pass


# if __name__ == "__main__":
#       VectorDbServer().run()  # noqa: ERA001

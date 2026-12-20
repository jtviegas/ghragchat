"""MCP server base class exposing a vector db wrapper as tools."""

from abc import ABC, abstractmethod
from typing import Any, ClassVar
from mcp.server import MCPServer

from tgedr_ghragchat.vector_db_wrapper.abstract import VectorDbWrapper  # noqa: TC001
from tgedr_ghragchat.utils import get_config_var


class BaseVectorDbMcp(ABC):
    """Base class for MCP servers exposing a vector db wrapper as tools."""

    __DEFAULT_PORT: ClassVar[int] = 8000

    CONFIG_KEY_NAME: ClassVar[str] = "name"
    CONFIG_KEY_PORT: ClassVar[str] = "port"
    CONFIG_KEY_VECTOR_DB: ClassVar[str] = "vector_db"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """Initialise the server, loading the vector db wrapper and registering tools.

        Args:
            config: Optional configuration mapping used to resolve the server name
                and the vector db wrapper implementation.
        """
        self._config = config
        self._vector_db: VectorDbWrapper = config.get(self.CONFIG_KEY_VECTOR_DB)
        self._mcp: MCPServer = MCPServer(config.get(self.CONFIG_KEY_NAME))
        self._port: int = int(get_config_var(self.CONFIG_KEY_PORT, self.__DEFAULT_PORT, config))
        self._bootstrap()

    def run(self) -> None:
        """Start the MCP server using the streamable HTTP transport."""
        self.mcp.run("streamable-http", port=self._port)

    @property
    def mcp(self) -> MCPServer:
        """Return the underlying MCP server instance."""
        return self._mcp

    @abstractmethod
    def _bootstrap(self) -> None:
        # self._mcp.add_tool(self.add)  # noqa: ERA001
        pass

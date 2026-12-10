"""MCP server exposing vector database operations as tools."""

from tgedr_ghragchat.mcp.abstract_vector_db_server import AbstractVectorDbServer
from tgedr_ghragchat.document.chunk import Chunk
from tgedr_ghragchat.vector_db_wrapper.abstract import Result


class VectorDbServer(AbstractVectorDbServer):
    """MCP server exposing vector database operations as tools.

    Usage: uv run python -m tgedr_ghragchat.mcp.vector_db_server
    """

    def _bootstrap(self) -> None:
        self._mcp.add_tool(self.add)
        self._mcp.add_tool(self.query)

    def add(self, collection: str, chunks: list[Chunk]) -> None:
        """Add chunks to a collection."""
        self._vector_db.add(collection, chunks)

    def query(self, collection: str, msg: str) -> list[Result]:
        """Query a collection."""
        return self._vector_db.query(collection, msg)


def main() -> None:
    """Create and run the vector database MCP server."""
    VectorDbServer().run()


if __name__ == "__main__":
    main()

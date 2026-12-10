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
        self._mcp.resource(
            "all://{collection}",
            name="all",
            title="Retrieve all documents from a collection",
            description="Retrieve all documents from a collection",
        )(self.all)
        self._mcp.prompt(
            name="with_argument",
            title="With Argument",
            description="Prompt about documents related to a specific argument provided",
        )(self.prompt_with_argument)

    def add(self, collection: str, chunks: list[Chunk]) -> None:
        """Add chunks to a collection."""
        self._vector_db.add(collection, chunks)

    def query(self, collection: str, msg: str) -> list[Result]:
        """Query a collection."""
        return self._vector_db.query(collection, msg)

    def all(self, collection: str) -> list[Result]:
        """Retrieve all documents from a collection."""
        return self._vector_db.get(collection)

    def prompt_with_argument(self, argument: str) -> str:
        """Format a prompt with the supplied argument."""
        return f"please list documents with some relationship with:\n\n{argument}"


def main() -> None:
    """Create and run the vector database MCP server."""
    VectorDbServer().run()


if __name__ == "__main__":
    main()

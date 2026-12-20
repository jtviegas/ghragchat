"""MCP server exposing vector database operations as tools."""

from tgedr_ghragchat.mcp.base_vector_db_mcp import BaseVectorDbMcp
from tgedr_ghragchat.document.chunk import Chunk
from tgedr_ghragchat.vector_db_wrapper.abstract import Result


class VectorDbMcp(BaseVectorDbMcp):
    """MCP server exposing vector database operations as tools."""

    def _bootstrap(self) -> None:
        self._mcp.add_tool(self.add)
        self._mcp.add_tool(self.query)
        self._mcp.resource(
            "all://",
            name="all",
            title="Retrieve all documents from a collection",
            description="Retrieve all documents from a collection",
        )(self.all)
        self._mcp.prompt(
            name="with_argument",
            title="With Argument",
            description="Prompt about documents related to a specific argument provided",
        )(self.prompt_with_argument)

    async def add(self, chunks: list[Chunk]) -> None:
        """Add chunks to a collection."""
        await self._vector_db.add(chunks=chunks)

    async def query(self, msg: str) -> list[Result]:
        """Query the default collection."""
        return await self._vector_db.query(text=msg)

    async def all(self) -> list[Result]:
        """Retrieve all documents from the default collection."""
        return await self._vector_db.get()

    def prompt_with_argument(self, argument: str) -> str:
        """Format a prompt with the supplied argument."""
        return f"please list documents with some relationship with:\n\n{argument}"

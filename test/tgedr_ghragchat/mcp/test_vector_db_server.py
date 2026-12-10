"""Exercise VectorDbServer through MCP's in-process client transport."""

# ruff: noqa: D102, D107, SLF001

import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import Mock

import pytest
from mcp import Client

from tgedr_ghragchat.document.chunk import Chunk, Result
from tgedr_ghragchat.mcp import abstract_vector_db_server as abstract_server_module
from tgedr_ghragchat.mcp import vector_db_server as server_module
from tgedr_ghragchat.vector_db_wrapper.abstract import VectorDbWrapper


class InMemoryVectorDb(VectorDbWrapper):
    """Small vector store fake for testing MCP dispatch without Chroma or API calls."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.collections: dict[str, list[Chunk]] = {}
        self.queries: list[tuple[str, str]] = []

    def add(self, collection: str, chunks: list[Chunk]) -> None:
        self.collections.setdefault(collection, []).extend(chunks)

    def delete(self, collection: str) -> None:
        self.collections.pop(collection, None)

    def get(self, collection: str) -> list[Result]:
        return [chunk.as_result() for chunk in self.collections.get(collection, [])]

    def query(self, collection: str, text: str) -> list[Result]:
        self.queries.append((collection, text))
        return self.get(collection)


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for MCP's in-process client transport."""
    return "asyncio"


@pytest.fixture
async def client_and_vector_db(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[Client, InMemoryVectorDb]]:
    """Create the class-based app server with an in-memory vector store."""
    vector_db = InMemoryVectorDb()
    monkeypatch.setattr(
        abstract_server_module.UtilsReflection,
        "load_class",
        lambda *_args, **_kwargs: lambda _config: vector_db,
    )
    server = server_module.VectorDbServer()

    async with Client(server._mcp, raise_exceptions=True) as client:
        yield client, vector_db


def _chunk() -> Chunk:
    """Build one representative typed chunk for integration assertions."""
    return Chunk(
        headline="Heading",
        summary="Summary",
        original_text="Original text",
        type="guide",
        source="guide/example.md",
    )


@pytest.mark.anyio
async def test_add_tool_stores_chunks(client_and_vector_db: tuple[Client, InMemoryVectorDb]) -> None:
    """Dispatch add through MCP and verify the vector store received the chunk."""
    client, vector_db = client_and_vector_db
    chunk = _chunk()

    response = await client.call_tool("add", {"collection": "docs", "chunks": [chunk.model_dump()]})

    assert response.is_error is False
    assert response.structured_content == {"result": None}
    assert vector_db.collections == {"docs": [chunk]}


@pytest.mark.anyio
async def test_query_tool_returns_structured_results(
    client_and_vector_db: tuple[Client, InMemoryVectorDb],
) -> None:
    """Dispatch query through MCP and verify its arguments and response."""
    client, vector_db = client_and_vector_db
    chunk = _chunk()
    vector_db.add("docs", [chunk])

    response = await client.call_tool("query", {"collection": "docs", "msg": "question"})

    assert response.is_error is False
    assert response.structured_content == {"result": [chunk.as_result().model_dump()]}
    assert vector_db.queries == [("docs", "question")]


@pytest.mark.anyio
async def test_all_resource_returns_collection_results(
    client_and_vector_db: tuple[Client, InMemoryVectorDb],
) -> None:
    """Read the registered collection resource through MCP."""
    client, vector_db = client_and_vector_db
    chunk = _chunk()
    vector_db.add("docs", [chunk])

    response = await client.read_resource("all://docs")

    assert json.loads(response.contents[0].text) == [chunk.as_result().model_dump()]


@pytest.mark.anyio
async def test_with_argument_prompt_returns_message(
    client_and_vector_db: tuple[Client, InMemoryVectorDb],
) -> None:
    """Call the registered prompt through MCP and verify its rendered message."""
    client, _ = client_and_vector_db

    response = await client.get_prompt("with_argument", {"argument": "docs"})

    assert response.messages[0].content.text == "please list documents with some relationship with:\n\ndocs"


def test_main_starts_a_new_vector_db_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have main construct the server and invoke its run method."""
    server = Mock()
    vector_db_server = Mock(return_value=server)
    monkeypatch.setattr(server_module, "VectorDbServer", vector_db_server)

    server_module.main()

    vector_db_server.assert_called_once_with()
    server.run.assert_called_once_with()

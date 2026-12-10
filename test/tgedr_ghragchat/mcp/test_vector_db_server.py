"""Tests for the concrete vector database MCP server."""

# ruff: noqa: D103, SLF001

from unittest.mock import Mock

import pytest

from tgedr_ghragchat.document.chunk import Chunk
from tgedr_ghragchat.mcp import vector_db_server as server_module
from tgedr_ghragchat.vector_db_wrapper.abstract import Result


def _make_server(monkeypatch: pytest.MonkeyPatch) -> tuple[server_module.VectorDbServer, Mock]:
    wrapper = Mock()

    def fake_init(instance: server_module.VectorDbServer, **_kwargs: object) -> None:
        instance.__dict__["_vector_db"] = wrapper

    monkeypatch.setattr(server_module.AbstractVectorDbServer, "__init__", fake_init)
    server = server_module.VectorDbServer()
    return server, wrapper


def test_bootstrap_registers_bound_tool_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the server's bound add and query methods as MCP tools."""
    server, _ = _make_server(monkeypatch)
    mcp = Mock()
    server._mcp = mcp

    server._bootstrap()

    assert mcp.add_tool.call_count == 2
    assert mcp.add_tool.call_args_list[0].args[0].__self__ is server
    assert mcp.add_tool.call_args_list[0].args[0].__name__ == "add"
    assert mcp.add_tool.call_args_list[1].args[0].__self__ is server
    assert mcp.add_tool.call_args_list[1].args[0].__name__ == "query"
    mcp.resource.assert_called_once_with(
        "all://{collection}",
        name="all",
        title="Retrieve all documents from a collection",
        description="Retrieve all documents from a collection",
    )
    assert mcp.resource.return_value.call_args.args[0].__self__ is server
    assert mcp.resource.return_value.call_args.args[0].__name__ == "all"
    mcp.prompt.assert_called_once_with(
        name="with_argument",
        title="With Argument",
        description="Prompt about documents related to a specific argument provided",
    )
    assert mcp.prompt.return_value.call_args.args[0].__self__ is server
    assert mcp.prompt.return_value.call_args.args[0].__name__ == "prompt_with_argument"


def test_add_delegates_chunks_to_vector_db(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forward collection and chunk arguments to the vector database."""
    server, wrapper = _make_server(monkeypatch)
    chunks = [Mock(spec=Chunk)]

    server.add("docs", chunks)

    wrapper.add.assert_called_once_with("docs", chunks)


def test_query_returns_vector_db_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forward the query and return results from the vector database."""
    server, wrapper = _make_server(monkeypatch)
    results = [Mock(spec=Result)]
    wrapper.query.return_value = results

    actual = server.query("docs", "question")

    wrapper.query.assert_called_once_with("docs", "question")
    assert actual is results


def test_all_returns_documents_from_vector_db(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forward collection retrieval and return its documents."""
    server, wrapper = _make_server(monkeypatch)
    results = [Mock(spec=Result)]
    wrapper.get.return_value = results

    actual = server.all("docs")

    wrapper.get.assert_called_once_with("docs")
    assert actual is results


def test_prompt_with_argument_formats_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return a prompt that names the supplied argument."""
    server, _ = _make_server(monkeypatch)

    assert server.prompt_with_argument("gh_repo_readme") == "please list documents with some relationship with:\n\ngh_repo_readme"


def test_main_runs_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """The module entry point creates and starts the server."""
    server = Mock()
    constructor = Mock(return_value=server)
    monkeypatch.setattr(server_module, "VectorDbServer", constructor)

    server_module.main()

    constructor.assert_called_once_with()
    server.run.assert_called_once_with()

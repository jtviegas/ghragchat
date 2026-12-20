"""Tests for dispatching OpenAI-requested function calls to MCP servers."""

# ruff: noqa: SLF001

import json
from collections.abc import Callable
from unittest.mock import AsyncMock, Mock

import pytest
from mcp import Client
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, ImageContent, TextContent, Tool
from openai.types.chat import (
    ChatCompletionMessage,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageFunctionToolCall,
)
from openai.types.chat.chat_completion_message_custom_tool_call import Custom
from openai.types.chat.chat_completion_message_function_tool_call import Function

from tgedr_ghragchat.model.impl_openrouter import ImplOpenRouter


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for MCP client/server in-process transport."""
    return "asyncio"


def _tool_call(name: str, arguments: str, call_id: str = "call-1") -> ChatCompletionMessageFunctionToolCall:
    return ChatCompletionMessageFunctionToolCall(
        id=call_id,
        type="function",
        function=Function(name=name, arguments=arguments),
    )


def _server_with_tool(name: str, handler: Callable[[str | None], str]) -> tuple[MCPServer, list[str]]:
    server = MCPServer(f"{name}-server")
    calls: list[str] = []

    def wrapper(term: str | None = None) -> str:
        calls.append(term or "called")
        return handler(term) if callable(handler) else handler

    server.add_tool(wrapper, name=name)
    return server, calls


@pytest.mark.anyio
async def test_handle_tool_call_runs_matching_tool_and_returns_openai_tool_message() -> None:
    """Dispatch a valid call and serialize its result under the matching call ID."""
    server, calls = _server_with_tool("lookup", lambda _term: "match doc-1")
    model = object.__new__(ImplOpenRouter)
    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[_tool_call("lookup", '{"term":"MCP"}')],
    )

    async with Client(server) as client:
        responses = await model._handle_tool_call(
            message,
            [server],
            tool_connections={server: client},
        )

    assert calls == ["MCP"]
    assert len(responses) == 1
    assert responses[0]["role"] == "tool"
    assert responses[0]["tool_call_id"] == "call-1"
    content = json.loads(responses[0]["content"])
    assert content["result"] == "match doc-1"


@pytest.mark.anyio
async def test_handle_tool_call_returns_error_for_unknown_tool() -> None:
    """Return a tool error message when no MCP server advertises the name."""
    server = MCPServer("empty-server")
    model = object.__new__(ImplOpenRouter)
    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[_tool_call("missing", "{}")],
    )

    async with Client(server) as client:
        responses = await model._handle_tool_call(
            message,
            [server],
            tool_connections={server: client},
        )

    assert json.loads(responses[0]["content"]) == {"error": "Unknown MCP tool: missing"}


@pytest.mark.anyio
async def test_handle_tool_call_rejects_duplicate_tool_names() -> None:
    """Do not dispatch a name that resolves to more than one configured server."""
    first_server, _ = _server_with_tool("lookup", lambda _term: "first")
    second_server, _ = _server_with_tool("lookup", lambda _term: "second")
    model = object.__new__(ImplOpenRouter)
    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[_tool_call("lookup", "{}")],
    )

    async with Client(first_server) as first_client, Client(second_server) as second_client:
        responses = await model._handle_tool_call(
            message,
            [first_server, second_server],
            tool_connections={first_server: first_client, second_server: second_client},
        )

    assert "ambiguous" in json.loads(responses[0]["content"])["error"]


@pytest.mark.anyio
async def test_handle_tool_call_rejects_non_object_arguments() -> None:
    """Reject JSON values that are not objects before invoking an MCP tool."""
    server, calls = _server_with_tool("lookup", lambda term: term or "")
    model = object.__new__(ImplOpenRouter)
    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[_tool_call("lookup", '["not", "an", "object"]')],
    )

    async with Client(server) as client:
        responses = await model._handle_tool_call(
            message,
            [server],
            tool_connections={server: client},
        )

    assert json.loads(responses[0]["content"]) == {"error": "Tool arguments must be a JSON object"}
    assert calls == []


@pytest.mark.anyio
async def test_handle_tool_call_continues_after_mcp_tool_error() -> None:
    """Return the MCP error result rather than aborting the tool-call batch."""

    def fail(_term: str | None) -> str:
        message = "expected test failure"
        raise ValueError(message)

    server, _ = _server_with_tool("fail", fail)
    model = object.__new__(ImplOpenRouter)
    message = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[_tool_call("fail", "{}")],
    )

    async with Client(server) as client:
        responses = await model._handle_tool_call(
            message,
            [server],
            tool_connections={server: client},
        )

    payload = json.loads(responses[0]["content"])
    assert payload["error"][0]["text"] == "Error executing tool fail"


def test_parse_tool_arguments_validates_json_shape() -> None:
    """Return parsed mappings and diagnostic strings for malformed argument payloads."""
    assert ImplOpenRouter._parse_tool_arguments('{"limit":2}') == {"limit": 2}
    assert ImplOpenRouter._parse_tool_arguments("[") == "Invalid JSON arguments: Expecting value"
    assert ImplOpenRouter._parse_tool_arguments("[]") == "Tool arguments must be a JSON object"
    assert ImplOpenRouter._parse_tool_arguments("") == {}


def test_to_model_tool_converts_schema() -> None:
    """Convert an MCP tool schema to the OpenAI function-tool shape."""
    tool = Tool(name="lookup", description="Look up docs", inputSchema={"type": "object"})
    assert ImplOpenRouter._to_model_tool(tool) == {
        "type": "function",
        "function": {"name": "lookup", "description": "Look up docs", "parameters": {"type": "object"}},
    }
    bare = Tool(name="bare", description=None, inputSchema={"type": "object"})
    assert ImplOpenRouter._to_model_tool(bare)["function"]["description"] == ""


def test_tool_result_content_serializes_variants() -> None:
    """Serialize structured, text, non-text, and error MCP results."""
    structured = CallToolResult(
        content=[TextContent(type="text", text="ignored")],
        structured_content={"answer": 42},
        is_error=False,
    )
    assert json.loads(ImplOpenRouter._tool_result_content(structured)) == {"answer": 42}

    text_only = CallToolResult(content=[TextContent(type="text", text="hello")], is_error=False)
    assert json.loads(ImplOpenRouter._tool_result_content(text_only)) == [{"type": "text", "text": "hello"}]

    mixed = CallToolResult(
        content=[
            TextContent(type="text", text="hello"),
            ImageContent(type="image", data="abc", mimeType="image/png"),
        ],
        is_error=False,
    )
    payload = json.loads(ImplOpenRouter._tool_result_content(mixed))
    assert payload[0] == {"type": "text", "text": "hello"}
    assert payload[1]["type"] == "image"

    errored = CallToolResult(content=[TextContent(type="text", text="boom")], is_error=True)
    assert json.loads(ImplOpenRouter._tool_result_content(errored)) == {"error": [{"type": "text", "text": "boom"}]}


@pytest.mark.anyio
async def test_call_mcp_tool_rejects_unsupported_type() -> None:
    """Return an error for non-function tool-call types."""
    model = object.__new__(ImplOpenRouter)
    custom = ChatCompletionMessageCustomToolCall(id="c1", type="custom", custom=Custom(name="x", input="y"))
    assert json.loads(await model._call_mcp_tool(custom, [], {})) == {"error": "Unsupported tool-call type: custom"}


@pytest.mark.anyio
async def test_call_mcp_tool_returns_discovery_errors() -> None:
    """Return MCP and generic discovery failures as tool errors."""
    model = object.__new__(ImplOpenRouter)
    server = MCPServer("s")
    call = _tool_call("lookup", "{}")

    mcp_client = Mock()
    mcp_client.list_tools = AsyncMock(side_effect=MCPError(-32600, "discovery broke"))
    assert json.loads(await model._call_mcp_tool(call, [server], {server: mcp_client})) == {"error": "discovery broke"}

    failing_client = Mock()
    failing_client.list_tools = AsyncMock(side_effect=RuntimeError("boom"))
    assert json.loads(await model._call_mcp_tool(call, [server], {server: failing_client})) == {
        "error": "MCP tool discovery failed."
    }


@pytest.mark.anyio
async def test_handle_tool_call_returns_empty_for_no_calls() -> None:
    """Return no responses when the message has no tool calls."""
    model = object.__new__(ImplOpenRouter)
    message = ChatCompletionMessage(role="assistant", content="done", tool_calls=[])
    assert await model._handle_tool_call(message, [], tool_connections={}) == []


@pytest.mark.anyio
async def test_handle_tool_call_rejects_unsupported_type() -> None:
    """Return an error response for non-function tool calls."""
    model = object.__new__(ImplOpenRouter)
    custom = ChatCompletionMessageCustomToolCall(id="c1", type="custom", custom=Custom(name="x", input="y"))
    message = ChatCompletionMessage(role="assistant", content=None, tool_calls=[custom])
    responses = await model._handle_tool_call(message, [], tool_connections={})
    assert json.loads(responses[0]["content"]) == {"error": "Unsupported tool-call type: custom"}
    assert responses[0]["tool_call_id"] == "c1"


@pytest.mark.anyio
async def test_handle_tool_call_maps_mcp_exceptions() -> None:
    """Map MCPError, UnexpectedToolError, ToolError, and generic failures to tool errors."""
    model = object.__new__(ImplOpenRouter)
    server = MCPServer("s")
    message = ChatCompletionMessage(role="assistant", content=None, tool_calls=[_tool_call("lookup", "{}")])

    async def _run(side_effect: Exception) -> dict:
        model._call_mcp_tool = AsyncMock(side_effect=side_effect)  # type: ignore[method-assign]
        responses = await model._handle_tool_call(message, [server], tool_connections={})
        return json.loads(responses[0]["content"])

    assert await _run(MCPError(-32600, "mcp broke")) == {"error": "mcp broke"}
    assert await _run(UnexpectedToolError("unexpected broke")) == {"error": "unexpected broke"}
    assert await _run(ToolError("tool broke")) == {"error": "tool broke"}
    assert await _run(RuntimeError("generic broke")) == {"error": "MCP tool execution failed."}

"""Tests for model-driven MCP tool loops in text_chat."""

# ruff: noqa: SLF001

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from mcp.server import MCPServer
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageFunctionToolCall
from openai.types.chat.chat_completion_message_function_tool_call import Function

from tgedr_ghragchat.model.impl_openrouter import ImplOpenRouter


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for in-process MCP client transport."""
    return "asyncio"


def _completion(message: ChatCompletionMessage, *, finish_reason: str = "stop") -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason, message=message)])


def _server_with_tool() -> tuple[MCPServer, list[str]]:
    server = MCPServer("lookup-server")
    calls: list[str] = []

    def lookup(term: str) -> str:
        calls.append(term)
        return f"found {term}"

    server.add_tool(lookup, name="lookup")
    return server, calls


def _tool_call(call_id: str = "call-1") -> ChatCompletionMessageFunctionToolCall:
    return ChatCompletionMessageFunctionToolCall(
        id=call_id,
        type="function",
        function=Function(name="lookup", arguments='{"term":"MCP"}'),
    )


def _model() -> ImplOpenRouter:
    instance = object.__new__(ImplOpenRouter)
    instance._api = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(),
                parse=AsyncMock(),
            )
        )
    )
    return instance


@pytest.mark.anyio
async def test_text_chat_executes_tool_and_reuses_one_mcp_session() -> None:
    """Call the tool, append paired messages, then return the model follow-up."""
    server, calls = _server_with_tool()
    model = _model()
    tool_message = ChatCompletionMessage(
        role="assistant",
        content=None,
        tool_calls=[_tool_call()],
    )
    final_message = ChatCompletionMessage(role="assistant", content="Found the MCP information.")
    model._api.chat.completions.create.side_effect = [
        _completion(tool_message, finish_reason="tool_calls"),
        _completion(final_message),
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Search for MCP"}]

    result = await model.text_chat(messages, tools=[server], max_tool_rounds=1)

    assert result.choices[0].message.content == "Found the MCP information."
    assert calls == ["MCP"]
    requests = model._api.chat.completions.create.await_args_list
    assert len(requests) == 2
    first_request = requests[0].kwargs
    assert first_request["model"] == "auto"
    assert first_request["messages"] == [{"role": "user", "content": "Search for MCP"}]
    assert first_request["reasoning_effort"] == "medium"
    assert first_request["stream"] is False
    assert first_request["tools"][0]["function"]["name"] == "lookup"
    assert first_request["tools"][0]["function"]["parameters"]["properties"] == {
        "term": {"title": "Term", "type": "string"}
    }
    second_messages = model._api.chat.completions.create.await_args_list[1].kwargs["messages"]
    assert second_messages[1]["role"] == "assistant"
    assert second_messages[1]["tool_calls"][0]["id"] == "call-1"
    assert second_messages[2]["role"] == "tool"
    assert second_messages[2]["tool_call_id"] == "call-1"
    assert json.loads(second_messages[2]["content"]) == {"result": "found MCP"}


@pytest.mark.anyio
async def test_text_chat_rejects_streaming_tool_call_execution() -> None:
    """Streaming results are returned as streams and are not inspected as completions."""
    server, _ = _server_with_tool()
    model = _model()
    stream = object()
    model._api.chat.completions.create.return_value = stream

    result = await model.text_chat([], tools=[server], stream=True)

    assert result is stream
    model._api.chat.completions.create.assert_awaited_once()


@pytest.mark.anyio
async def test_text_chat_enforces_tool_round_limit() -> None:
    """Raise a clear error rather than recursing indefinitely on tool calls."""
    server, _ = _server_with_tool()
    model = _model()
    tool_message = ChatCompletionMessage(role="assistant", content=None, tool_calls=[_tool_call()])
    model._api.chat.completions.create.return_value = _completion(tool_message, finish_reason="tool_calls")

    with pytest.raises(BaseExceptionGroup) as exc_info:
        await model.text_chat([], tools=[server], max_tool_rounds=0)

    assert "exceeded the tool-call limit" in str(exc_info.value.exceptions[0].exceptions[0])

    model._api.chat.completions.create.assert_awaited_once()


@pytest.mark.anyio
async def test_text_chat_rejects_negative_max_tool_rounds() -> None:
    """Raise a clear error when max_tool_rounds is negative."""
    model = _model()

    with pytest.raises(ValueError, match="max_tool_rounds must not be negative"):
        await model.text_chat([], max_tool_rounds=-1)

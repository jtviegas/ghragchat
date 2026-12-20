"""Tests for base vector database MCP server configuration and lifecycle."""

# ruff: noqa: D103, SLF001

from unittest.mock import Mock

import pytest

from tgedr_ghragchat.mcp import base_vector_db_mcp as server_module


class ConcreteServer(server_module.BaseVectorDbMcp):
    """Concrete test server that records bootstrap invocation."""

    def _bootstrap(self) -> None:
        self.bootstrapped = True


def _clear_server_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        server_module.BaseVectorDbMcp.CONFIG_KEY_NAME,
        server_module.BaseVectorDbMcp.CONFIG_KEY_PORT,
        server_module.BaseVectorDbMcp.CONFIG_KEY_VECTOR_DB,
    ):
        monkeypatch.delenv(key.upper(), raising=False)


def test_init_uses_default_config_and_bootstraps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use documented defaults and bootstrap after setup."""
    _clear_server_environment(monkeypatch)
    wrapper = Mock()
    mcp = Mock()
    mcp_server = Mock(return_value=mcp)
    monkeypatch.setattr(server_module, "MCPServer", mcp_server)

    server = ConcreteServer({"vector_db": wrapper})

    mcp_server.assert_called_once_with(None)
    assert server._vector_db is wrapper
    assert server._mcp is mcp
    assert server._port == 8000
    assert server.bootstrapped is True


def test_init_uses_custom_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass configured name, port, and vector db to collaborators."""
    _clear_server_environment(monkeypatch)
    wrapper = Mock()
    config = {
        "name": "CustomServer",
        "vector_db": wrapper,
        "port": 8123,
    }
    mcp = Mock()
    mcp_server = Mock(return_value=mcp)
    monkeypatch.setattr(server_module, "MCPServer", mcp_server)

    server = ConcreteServer(config)

    mcp_server.assert_called_once_with("CustomServer")
    assert server._config is config
    assert server._vector_db is wrapper
    assert server._port == 8123


def test_run_uses_streamable_http_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run with streamable HTTP and the configured port."""
    _clear_server_environment(monkeypatch)
    mcp = Mock()
    monkeypatch.setattr(server_module, "MCPServer", Mock(return_value=mcp))

    server = ConcreteServer({"vector_db": Mock(), "port": 9001})
    server.run()

    mcp.run.assert_called_once_with("streamable-http", port=9001)


def test_abstract_bootstrap_default_is_noop() -> None:
    """The base bootstrap hook is intentionally an empty extension point."""
    server = ConcreteServer.__new__(ConcreteServer)

    server_module.BaseVectorDbMcp._bootstrap(server)

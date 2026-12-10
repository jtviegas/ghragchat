"""Tests for abstract vector database MCP server configuration and lifecycle."""

# ruff: noqa: D103, SLF001

from unittest.mock import Mock

import pytest

from tgedr_ghragchat.mcp import abstract_vector_db_server as server_module
from tgedr_ghragchat.vector_db_wrapper.abstract import VectorDbWrapper


class ConcreteServer(server_module.AbstractVectorDbServer):
    """Concrete test server that records bootstrap invocation."""

    def _bootstrap(self) -> None:
        self.bootstrapped = True


def _clear_server_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        server_module.AbstractVectorDbServer.CONFIG_KEY_NAME,
        server_module.AbstractVectorDbServer.CONFIG_KEY_VECTOR_DB_WRAPPER_IMPL,
        server_module.AbstractVectorDbServer.CONFIG_KEY_PORT,
    ):
        monkeypatch.delenv(key.upper(), raising=False)


def test_init_uses_default_config_and_bootstraps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use documented defaults and bootstrap after setup."""
    _clear_server_environment(monkeypatch)
    wrapper = Mock()
    wrapper_factory = Mock(return_value=wrapper)
    load_class = Mock(return_value=wrapper_factory)
    mcp = Mock()
    mcp_server = Mock(return_value=mcp)
    monkeypatch.setattr(server_module.UtilsReflection, "load_class", load_class)
    monkeypatch.setattr(server_module, "MCPServer", mcp_server)

    server = ConcreteServer()

    load_class.assert_called_once_with(
        "tgedr_ghragchat.vector_db_wrapper.impl_default.ImplDefault",
        parent_check=VectorDbWrapper,
    )
    wrapper_factory.assert_called_once_with(None)
    mcp_server.assert_called_once_with("DefaultVectorDbServer")
    assert server._vector_db is wrapper
    assert server._mcp is mcp
    assert server._port == 8000
    assert server.bootstrapped is True


def test_init_uses_custom_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass configured implementation, name, and port to collaborators."""
    _clear_server_environment(monkeypatch)
    config = {
        "vectordbserver_name": "CustomServer",
        "vectordbserver_vector_db_wrapper_impl": "custom.module.CustomWrapper",
        "vectordbserver_port": 8123,
    }
    wrapper = Mock()
    wrapper_factory = Mock(return_value=wrapper)
    load_class = Mock(return_value=wrapper_factory)
    mcp = Mock()
    mcp_server = Mock(return_value=mcp)
    monkeypatch.setattr(server_module.UtilsReflection, "load_class", load_class)
    monkeypatch.setattr(server_module, "MCPServer", mcp_server)

    server = ConcreteServer(config)

    load_class.assert_called_once_with("custom.module.CustomWrapper", parent_check=VectorDbWrapper)
    wrapper_factory.assert_called_once_with(config)
    mcp_server.assert_called_once_with("CustomServer")
    assert server._config is config
    assert server._port == 8123


def test_run_uses_streamable_http_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run with streamable HTTP and the configured port."""
    _clear_server_environment(monkeypatch)
    mcp = Mock()
    monkeypatch.setattr(server_module.UtilsReflection, "load_class", Mock(return_value=lambda _: Mock()))
    monkeypatch.setattr(server_module, "MCPServer", Mock(return_value=mcp))

    server = ConcreteServer({"vectordbserver_port": 9001})
    server.run()

    mcp.run.assert_called_once_with("streamable-http", port=9001)


def test_abstract_bootstrap_default_is_noop() -> None:
    """The base bootstrap hook is intentionally an empty extension point."""
    server = ConcreteServer.__new__(ConcreteServer)

    server_module.AbstractVectorDbServer._bootstrap(server)

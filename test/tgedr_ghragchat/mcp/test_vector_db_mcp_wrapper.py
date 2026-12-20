"""Tests for VectorDbMcpWrapper wiring."""

# ruff: noqa: SLF001

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from tgedr_ghragchat.document.chunk import Chunk
from tgedr_ghragchat.document.document import Document, Documents
from tgedr_ghragchat.mcp import vector_db_mcp_wrapper as wrapper_module


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for async wrapper tests."""
    return "asyncio"


@pytest.fixture
def wrapper_setup(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock, Mock, Mock]:
    """Provide mocked vector db, store, chunker, MCP implementation, and class loader."""
    for key in (
        "VECTORDBMCP_DB_IMPL_CLASS",
        "VECTORDBMCP_STORE_IMPL_CLASS",
        "VECTORDBMCP_STORE_KEY",
        "VECTORDBMCP_MCP_IMPL_CLASS",
    ):
        monkeypatch.delenv(key, raising=False)

    vector_db = Mock()
    vector_db.add = AsyncMock()
    store = Mock()
    store.list.return_value = ["a.md", "b.md"]
    mcp_server = Mock()
    mcp_impl = Mock()
    mcp_impl.mcp = mcp_server

    factories = {
        "tgedr_ghragchat.vector_db_wrapper.impl_default.ImplDefault": lambda _config: vector_db,
        "tgedr_dataops.store.hf_file_store.HuggingFaceFileStore": lambda: store,
        "tgedr_ghragchat.mcp.vector_db_mcp.VectorDbMcp": lambda _config: mcp_impl,
    }
    load_class = Mock(side_effect=lambda name, **_kwargs: factories.get(name, lambda _config=None: Mock()))

    monkeypatch.setattr(wrapper_module.UtilsReflection, "load_class", load_class)

    chunker = Mock()
    chunker.chunkify = AsyncMock(return_value=[Mock(spec=Chunk)])
    monkeypatch.setattr(wrapper_module, "ImplModel", Mock(return_value=chunker))

    return vector_db, store, chunker, mcp_impl, load_class


def _write_docs(tmp_path: Path) -> None:
    folder = tmp_path / "guide"
    folder.mkdir()
    (folder / "a.md").write_text("Alpha", encoding="utf-8")
    (folder / "b.md").write_text("Beta", encoding="utf-8")


@pytest.mark.anyio
async def test_init_downloads_chunks_and_adds(
    wrapper_setup: tuple[Mock, Mock, Mock, Mock, Mock], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Download store files, chunk them, and add the chunks to the vector db."""
    vector_db, store, chunker, _, _ = wrapper_setup
    wrapper = object.__new__(wrapper_module.VectorDbMcpWrapper)
    wrapper._store = store
    wrapper._store_key = "my-key"
    wrapper._vector_db = vector_db
    _write_docs(tmp_path)

    def fake_get(_key: str, filepath: str, targetpath: str) -> None:
        source = tmp_path / "guide" / filepath
        (Path(targetpath) / "guide").mkdir(parents=True, exist_ok=True)
        (Path(targetpath) / "guide" / filepath).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    store.get.side_effect = fake_get
    monkeypatch.setattr(wrapper_module, "TemporaryDirectory", lambda: _TmpDir(tmp_path))
    monkeypatch.setattr(
        wrapper_module.Documents,
        "load",
        lambda _key: Documents(
            documents=[
                Document(type="guide", source="a.md", text="Alpha"),
                Document(type="guide", source="b.md", text="Beta"),
            ]
        ),
    )

    await wrapper.init()

    store.list.assert_called_once_with(key="my-key")
    assert store.get.call_count == 2
    chunker.chunkify.assert_awaited_once()
    documents = chunker.chunkify.await_args.args[0]
    assert [doc.text for doc in documents] == ["Alpha", "Beta"]
    vector_db.add.assert_awaited_once()
    assert vector_db.add.await_args.args[0] == chunker.chunkify.return_value


class _TmpDir:
    """Minimal TemporaryDirectory stand-in pointing at a real folder."""

    def __init__(self, path: Path) -> None:
        self.name = str(path)

    def __enter__(self) -> str:
        return self.name

    def __exit__(self, *args: object) -> None:
        return None


def test_init_wires_collaborators_and_exposes_mcp(
    wrapper_setup: tuple[Mock, Mock, Mock, Mock, Mock],
) -> None:
    """Resolve default implementations and expose the MCP server."""
    vector_db, store, _, _, load_class = wrapper_setup

    wrapper = wrapper_module.VectorDbMcpWrapper()

    assert load_class.call_count == 3
    assert wrapper._vector_db is vector_db
    assert wrapper._store is store
    assert wrapper._store_key == "jtviegas/repo_readme"
    assert wrapper.mcp is not None
    assert wrapper._config is None


def test_init_uses_custom_config(wrapper_setup: tuple[Mock, Mock, Mock, Mock, Mock]) -> None:
    """Resolve custom implementation classes and store key from config."""
    _, _, _, _, load_class = wrapper_setup
    config = {
        "vectordbmcp_db_impl_class": "custom.Db",
        "vectordbmcp_store_impl_class": "custom.Store",
        "vectordbmcp_store_key": "custom-key",
        "vectordbmcp_mcp_impl_class": "custom.Mcp",
    }

    wrapper = wrapper_module.VectorDbMcpWrapper(config)

    assert wrapper._config is config
    assert wrapper._store_key == "custom-key"
    called = [call.args[0] for call in load_class.call_args_list]
    assert called == ["custom.Db", "custom.Store", "custom.Mcp"]


def test_run_delegates_to_mcp_implementation(wrapper_setup: tuple[Mock, Mock, Mock, Mock, Mock]) -> None:
    """Start the server through the resolved MCP implementation."""
    _, _, _, mcp_impl, _ = wrapper_setup
    wrapper = wrapper_module.VectorDbMcpWrapper()

    wrapper.run()

    mcp_impl.run.assert_called_once_with()


@pytest.mark.anyio
async def test_main_creates_initialises_and_returns_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build the wrapper, seed the database, and return the ready instance."""
    instance = Mock()
    instance.init = AsyncMock()
    monkeypatch.setattr(wrapper_module, "VectorDbMcpWrapper", Mock(return_value=instance))

    result = await wrapper_module.main()

    assert result is instance
    instance.init.assert_awaited_once_with()

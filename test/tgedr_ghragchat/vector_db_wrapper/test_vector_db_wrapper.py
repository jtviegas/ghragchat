"""Unit tests for the vector_db_wrapper module."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tgedr_ghragchat.document.chunk import Chunk, Result
import tgedr_ghragchat.vector_db_wrapper.impl_default as impl_default_module
import tgedr_ghragchat.vector_db_wrapper.abstract as abstract_module


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for async vector wrapper tests."""
    return "asyncio"


@pytest.fixture
def vector_setup(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock, Mock]:
    """Provide mocked vector storage, model embedding, and ranking collaborators."""
    monkeypatch.delenv("VECTORDBWRAPPER_STORAGE_URL", raising=False)
    monkeypatch.delenv("VECTORDBWRAPPER_RETRIEVAL_K", raising=False)
    monkeypatch.delenv("VECTORDBWRAPPER_RANKER_IMPL", raising=False)
    client = Mock()
    monkeypatch.setattr(impl_default_module, "PersistentClient", Mock(return_value=client))
    model = Mock()
    model.create_embeddings = AsyncMock(return_value=[[0.25, 0.5]])
    monkeypatch.setattr(impl_default_module.Model, "instance", Mock(return_value=model))
    ranker = Mock()
    ranker.rerank = AsyncMock()
    load_class = Mock(return_value=lambda: ranker)
    monkeypatch.setattr(impl_default_module.UtilsReflection, "load_class", load_class)
    return client, model, ranker, load_class


def _chunk(headline: str, source: str = "source.md") -> Chunk:
    """Create a compact chunk fixture for vector database tests."""
    return Chunk(
        headline=headline,
        summary=f"{headline} summary",
        original_text=f"{headline} original",
        type="guide",
        source=source,
    )


def test_vector_wrapper_initializes_with_path_and_custom_ranker(
    vector_setup: tuple[Mock, Mock, Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use an explicit path and ranker when provided."""
    client, _, ranker_mock, load_class = vector_setup
    persistent_client = Mock(return_value=client)
    monkeypatch.setattr(impl_default_module, "PersistentClient", persistent_client)

    wrapper = impl_default_module.ImplDefault({"vectordbwrapper_storage_url": "explicit-path"})

    persistent_client.assert_called_once_with(path="explicit-path")
    load_class.assert_called_once_with(
        "tgedr_ghragchat.ranker.impl_default.ImplDefault",
        parent_check=impl_default_module.Ranker,
    )
    assert wrapper.__dict__["_ranker"] is ranker_mock


def test_vector_wrapper_uses_temporary_path_and_default_ranker(
    vector_setup: tuple[Mock, Mock, Mock, Mock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use a temporary path by default and resolve the default ranker implementation."""
    client, _, default_ranker, load_class = vector_setup
    persistent_client = Mock(return_value=client)
    temporary_directory = Mock(name="temporary-path")
    temporary_directory.name = "temporary-path"
    monkeypatch.setattr(impl_default_module, "PersistentClient", persistent_client)
    monkeypatch.setattr(impl_default_module, "TemporaryDirectory", Mock(return_value=temporary_directory))

    wrapper = impl_default_module.ImplDefault()

    persistent_client.assert_called_once_with(path="temporary-path")
    load_class.assert_called_once_with(
        "tgedr_ghragchat.ranker.impl_default.ImplDefault",
        parent_check=impl_default_module.Ranker,
    )
    assert wrapper.__dict__["_ranker"] is default_ranker
    temporary_directory.cleanup.assert_not_called()


@pytest.mark.anyio
async def test_vector_wrapper_delete_existing_or_missing_collection(
    vector_setup: tuple[Mock, Mock, Mock, Mock],
) -> None:
    """Delete an existing collection and leave a missing collection alone."""
    client, _, _, _ = vector_setup
    client.list_collections.return_value = [SimpleNamespace(name="present")]
    wrapper = impl_default_module.ImplDefault({"vectordbwrapper_storage_url": "db"})

    await wrapper.delete("present")
    await wrapper.delete("absent")

    client.delete_collection.assert_called_once_with(name="present")


@pytest.mark.anyio
async def test_vector_wrapper_add_creates_and_populates_collection(
    vector_setup: tuple[Mock, Mock, Mock, Mock],
) -> None:
    """Create an absent collection and add chunk documents, metadata, and embeddings."""
    client, model, _, _ = vector_setup
    collection = Mock()
    collection.count.return_value = 1
    client.list_collections.return_value = []
    client.get_collection.return_value = collection
    wrapper = impl_default_module.ImplDefault({"vectordbwrapper_storage_url": "db"})
    chunk = _chunk("Heading")

    await wrapper.add([chunk], "knowledge")

    client.create_collection.assert_called_once_with(name="knowledge")
    client.get_collection.assert_called_once_with(name="knowledge")
    model.create_embeddings.assert_awaited_once_with([chunk.as_result().page_content])
    collection.add.assert_called_once_with(
        ids=["0"],
        embeddings=[[0.25, 0.5]],
        documents=[chunk.as_result().page_content],
        metadatas=[chunk.as_result().metadata],
    )


@pytest.mark.anyio
async def test_vector_wrapper_add_uses_existing_collection(
    vector_setup: tuple[Mock, Mock, Mock, Mock],
) -> None:
    """Do not create a collection that already exists."""
    client, _, _, _ = vector_setup
    client.list_collections.return_value = [SimpleNamespace(name="knowledge")]
    client.get_collection.return_value = Mock()
    wrapper = impl_default_module.ImplDefault({"vectordbwrapper_storage_url": "db"})

    await wrapper.add([], "knowledge")

    client.create_collection.assert_not_called()
    client.get_collection.assert_called_once_with(name="knowledge")


@pytest.mark.anyio
async def test_vector_wrapper_get_converts_all_collection_documents(
    vector_setup: tuple[Mock, Mock, Mock, Mock],
) -> None:
    """Retrieve all stored documents as Result values."""
    client, _, _, _ = vector_setup
    collection = Mock()
    collection.get.return_value = {
        "documents": ["first", "second"],
        "metadatas": [{"id": 1}, {"id": 2}],
    }
    client.get_collection.return_value = collection
    wrapper = impl_default_module.ImplDefault({"vectordbwrapper_storage_url": "db"})

    results = await wrapper.get("knowledge")

    client.get_collection.assert_called_once_with(name="knowledge")
    collection.get.assert_called_once_with()
    assert results == [
        Result(page_content="first", metadata={"id": 1}),
        Result(page_content="second", metadata={"id": 2}),
    ]


@pytest.mark.anyio
async def test_vector_wrapper_query_reranks_and_limits_results(
    vector_setup: tuple[Mock, Mock, Mock, Mock],
) -> None:
    """Embed the query, build results, rerank them, and enforce retrieval K."""
    client, model, ranker_mock, _ = vector_setup
    collection = Mock()
    collection.query.return_value = {
        "documents": [["first", "second", "third"]],
        "metadatas": [[{"id": 1}, {"id": 2}, {"id": 3}]],
    }
    client.get_collection.return_value = collection
    reranked = [
        Result(page_content="third", metadata={"id": 3}),
        Result(page_content="second", metadata={"id": 2}),
        Result(page_content="first", metadata={"id": 1}),
    ]
    ranker_mock.rerank.return_value = reranked
    wrapper = impl_default_module.ImplDefault({"vectordbwrapper_storage_url": "db", "vectordbwrapper_retrieval_k": 2})

    results = await wrapper.query("question", "knowledge")

    model.create_embeddings.assert_awaited_once_with(["question"])
    client.get_collection.assert_called_once_with(name="knowledge")
    collection.query.assert_called_once_with(query_embeddings=[[0.25, 0.5]], n_results=2)
    ranker_mock.rerank.assert_awaited_once_with(
        "question",
        [
            Result(page_content="first", metadata={"id": 1}),
            Result(page_content="second", metadata={"id": 2}),
            Result(page_content="third", metadata={"id": 3}),
        ],
    )
    assert results == reranked[:2]


def test_vector_wrapper_is_abstract() -> None:
    """The base wrapper cannot be instantiated without implementing its methods."""
    with pytest.raises(TypeError):
        abstract_module.VectorDbWrapper()

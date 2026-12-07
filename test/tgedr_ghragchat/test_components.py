"""Unit tests for settings, chunking, ranking, and vector database components."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from tgedr_ghragchat import doc_chunker, ranker, settings, vector_db_wrapper


def test_settings_load_defaults_and_environment_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Load optional defaults and parse configured values from environment variables."""
    monkeypatch.delenv("SOURCE_IMPL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("VECTOR_RETRIEVAL_K", raising=False)
    monkeypatch.setenv("VECTOR_DB_URL", "file:///vector-store")
    default_settings = settings.Settings()
    assert default_settings.source_impl is None
    assert default_settings.openrouter_api_key is None
    assert default_settings.vector_db_url == "file:///vector-store"
    assert default_settings.vector_retrieval_k == 5

    monkeypatch.setenv("SOURCE_IMPL", "tests.fake.Source")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("VECTOR_RETRIEVAL_K", "3")
    configured = settings.Settings()
    assert configured.source_impl == "tests.fake.Source"
    assert configured.openrouter_api_key == "test-key"
    assert configured.vector_retrieval_k == 3


def test_settings_require_vector_db_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject settings without the required vector database URL."""
    monkeypatch.delenv("VECTOR_DB_URL", raising=False)
    with pytest.raises(ValidationError, match="vector_db_url"):
        settings.Settings()


def test_chunk_as_result_combines_text_and_metadata() -> None:
    """Convert a structured chunk to searchable content and metadata."""
    chunk = doc_chunker.Chunk(
        headline="Heading", summary="Summary text", original_text="Original text",
        type="guide", source="guide/example.md",
    )
    result = chunk.as_result()
    assert result.page_content == "Heading\n\nSummary text\n\nOriginal text"
    assert result.metadata == {"source": "guide/example.md", "type": "guide"}


def test_documents_load_markdown_files_grouped_by_folder(tmp_path: Path) -> None:
    """Load nested Markdown files and use their immediate parent folder as type."""
    guide = tmp_path / "guides"
    nested = guide / "nested"
    nested.mkdir(parents=True)
    (guide / "first.md").write_text("First", encoding="utf-8")
    (nested / "second.md").write_text("Second", encoding="utf-8")
    (guide / "ignored.txt").write_text("Ignored", encoding="utf-8")
    (tmp_path / "reference").mkdir()

    loaded = doc_chunker.Documents.load(tmp_path)

    assert len(loaded.documents) == 2
    assert {(item.type, item.text) for item in loaded.documents} == {
        ("guides", "First"), ("guides", "Second"),
    }
    assert all(Path(item.source).is_absolute() for item in loaded.documents)


def test_model_chunker_prompt_message_and_process_document(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build the model prompt and map the returned JSON into a typed chunk."""
    document = doc_chunker.Document(type="faq", source="faq.md", text="How to proceed")
    chunker = doc_chunker.ModelChunker()
    response_json = json.dumps({
        "headline": "Next steps", "summary": "Instructions for moving forward.",
        "original_text": "How to proceed",
    })
    model = Mock()
    model.text_chat.return_value = response_json
    monkeypatch.setattr(doc_chunker.Model, "instance", Mock(return_value=model))

    prompt = chunker.make_prompt(document)
    message = chunker.make_message(document)
    chunk = chunker.process_document(document)

    assert "How to proceed" in prompt
    assert message == {"role": "user", "content": prompt}
    assert chunk == doc_chunker.Chunk(
        headline="Next steps", summary="Instructions for moving forward.",
        original_text="How to proceed", type="faq", source="faq.md",
    )
    model.text_chat.assert_called_once_with(messages=[message])


def test_model_chunker_chunks_each_document_and_handles_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunk documents in order, and return no chunks for an empty collection."""
    chunker = doc_chunker.ModelChunker()
    documents = doc_chunker.Documents(documents=[
        doc_chunker.Document(type="a", source="a.md", text="A"),
        doc_chunker.Document(type="b", source="b.md", text="B"),
    ])
    expected = [Mock(spec=doc_chunker.Chunk), Mock(spec=doc_chunker.Chunk)]
    process_document = Mock(side_effect=expected)
    monkeypatch.setattr(chunker, "process_document", process_document)

    assert chunker.chunk_it(documents) == expected
    assert [call.args[0] for call in process_document.call_args_list] == documents.documents
    assert chunker.chunk_it(doc_chunker.Documents(documents=[])) == []


def test_default_ranker_reorders_chunks_from_model_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the model's one-based order to rearrange retrieved chunks."""
    chunks = [
        doc_chunker.Result(page_content="first", metadata={"id": 1}),
        doc_chunker.Result(page_content="second", metadata={"id": 2}),
    ]
    model = Mock()
    model.text_chat.return_value = ranker.RankOrder(order=[2, 1])
    monkeypatch.setattr(ranker.Model, "instance", Mock(return_value=model))

    reranked = ranker.DefaultRanker().rerank("question", chunks)

    assert reranked == [chunks[1], chunks[0]]
    call = model.text_chat.call_args
    assert call.kwargs["response_format"] is ranker.RankOrder
    assert call.kwargs["messages"][0]["role"] == "system"
    assert "question" in call.kwargs["messages"][1]["content"]
    assert "# CHUNK ID: 1:" in call.kwargs["messages"][1]["content"]
    assert "# CHUNK ID: 2:" in call.kwargs["messages"][1]["content"]


def _chunk(headline: str, source: str = "source.md") -> doc_chunker.Chunk:
    """Create a compact chunk fixture for vector database tests."""
    return doc_chunker.Chunk(
        headline=headline, summary=f"{headline} summary", original_text=f"{headline} original",
        type="guide", source=source,
    )


@pytest.fixture
def vector_setup(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock]:
    """Provide mocked vector storage, model embedding, and ranking collaborators."""
    monkeypatch.setenv("VECTOR_DB_URL", "settings-path")
    monkeypatch.setenv("VECTOR_RETRIEVAL_K", "2")
    client = Mock()
    monkeypatch.setattr(vector_db_wrapper, "PersistentClient", Mock(return_value=client))
    model = Mock()
    model.create_embeddings.return_value = [[0.25, 0.5]]
    monkeypatch.setattr(vector_db_wrapper.Model, "instance", Mock(return_value=model))
    return client, model, Mock()


def test_vector_wrapper_initializes_with_path_and_custom_ranker(
    vector_setup: tuple[Mock, Mock, Mock], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use an explicit path and ranker when provided."""
    client, _, ranker_mock = vector_setup
    persistent_client = Mock(return_value=client)
    monkeypatch.setattr(vector_db_wrapper, "PersistentClient", persistent_client)

    wrapper = vector_db_wrapper.DefaultVectorDbWrapper(path="explicit-path", ranker=ranker_mock)

    persistent_client.assert_called_once_with(path="explicit-path")
    assert wrapper._ranker is ranker_mock


def test_vector_wrapper_uses_settings_path_and_default_ranker(
    vector_setup: tuple[Mock, Mock, Mock], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall back to the configured path and construct a default ranker."""
    client, _, _ = vector_setup
    persistent_client = Mock(return_value=client)
    default_ranker = Mock()
    monkeypatch.setattr(vector_db_wrapper, "PersistentClient", persistent_client)
    monkeypatch.setattr(vector_db_wrapper, "DefaultRanker", Mock(return_value=default_ranker))

    wrapper = vector_db_wrapper.DefaultVectorDbWrapper()

    persistent_client.assert_called_once_with(path="settings-path")
    assert wrapper._ranker is default_ranker


def test_vector_wrapper_delete_existing_or_missing_collection(vector_setup: tuple[Mock, Mock, Mock]) -> None:
    """Delete an existing collection and leave a missing collection alone."""
    client, _, ranker_mock = vector_setup
    client.list_collections.return_value = [SimpleNamespace(name="present")]
    wrapper = vector_db_wrapper.DefaultVectorDbWrapper(path="db", ranker=ranker_mock)

    wrapper.delete("present")
    wrapper.delete("absent")

    client.delete_collection.assert_called_once_with(name="present")


def test_vector_wrapper_add_creates_and_populates_collection(vector_setup: tuple[Mock, Mock, Mock]) -> None:
    """Create an absent collection and add chunk documents, metadata, and embeddings."""
    client, model, ranker_mock = vector_setup
    collection = Mock()
    collection.count.return_value = 1
    client.list_collections.return_value = []
    client.get_collection.return_value = collection
    wrapper = vector_db_wrapper.DefaultVectorDbWrapper(path="db", ranker=ranker_mock)
    chunk = _chunk("Heading")

    wrapper.add("knowledge", [chunk])

    client.create_collection.assert_called_once_with(name="knowledge")
    client.get_collection.assert_called_once_with(name="knowledge")
    model.create_embeddings.assert_called_once_with([chunk.as_result().page_content])
    collection.add.assert_called_once_with(
        ids=["0"], embeddings=[[0.25, 0.5]], documents=[chunk.as_result().page_content],
        metadatas=[chunk.as_result().metadata],
    )


def test_vector_wrapper_add_uses_existing_collection(vector_setup: tuple[Mock, Mock, Mock]) -> None:
    """Do not create a collection that already exists."""
    client, _, ranker_mock = vector_setup
    client.list_collections.return_value = [SimpleNamespace(name="knowledge")]
    client.get_collection.return_value = Mock()
    wrapper = vector_db_wrapper.DefaultVectorDbWrapper(path="db", ranker=ranker_mock)

    wrapper.add("knowledge", [])

    client.create_collection.assert_not_called()
    client.get_collection.assert_called_once_with(name="knowledge")


def test_vector_wrapper_query_reranks_and_limits_results(vector_setup: tuple[Mock, Mock, Mock]) -> None:
    """Embed the query, build results, rerank them, and enforce retrieval K."""
    client, model, ranker_mock = vector_setup
    collection = Mock()
    collection.query.return_value = {
        "documents": [["first", "second", "third"]],
        "metadatas": [[{"id": 1}, {"id": 2}, {"id": 3}]],
    }
    client.get_collection.return_value = collection
    reranked = [
        doc_chunker.Result(page_content="third", metadata={"id": 3}),
        doc_chunker.Result(page_content="second", metadata={"id": 2}),
        doc_chunker.Result(page_content="first", metadata={"id": 1}),
    ]
    ranker_mock.rerank.return_value = reranked
    wrapper = vector_db_wrapper.DefaultVectorDbWrapper(path="db", ranker=ranker_mock)

    results = wrapper.query("knowledge", "question")

    model.create_embeddings.assert_called_once_with(["question"])
    client.get_collection.assert_called_once_with(name="knowledge")
    collection.query.assert_called_once_with(query_embeddings=[[0.25, 0.5]], n_results=2)
    ranker_mock.rerank.assert_called_once_with("question", [
        doc_chunker.Result(page_content="first", metadata={"id": 1}),
        doc_chunker.Result(page_content="second", metadata={"id": 2}),
        doc_chunker.Result(page_content="third", metadata={"id": 3}),
    ])
    assert results == reranked[:2]

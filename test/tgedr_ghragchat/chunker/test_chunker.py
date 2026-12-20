"""Unit tests for the chunker module."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


from tgedr_ghragchat.chunker.impl_model import ImplModel
from tgedr_ghragchat.chunker.abstract import Chunker
import tgedr_ghragchat.chunker.impl_model as chunker_module
from tgedr_ghragchat.document.document import Document
from tgedr_ghragchat.document.chunk import Chunk


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for async chunker tests."""
    return "asyncio"


@pytest.mark.anyio
async def test_model_chunker_prompt_message_and_process_document(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build the model prompt and map the returned JSON into a typed chunk."""
    doc = Document(type="faq", source="faq.md", text="How to proceed")
    chunker_instance = ImplModel()
    response_json = json.dumps(
        {
            "headline": "Next steps",
            "summary": "Instructions for moving forward.",
            "original_text": "How to proceed",
        }
    )
    model = Mock()
    model.text_chat = AsyncMock(
        return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=response_json))])
    )
    monkeypatch.setattr(chunker_module.Model, "instance", Mock(return_value=model))

    prompt = chunker_instance.make_prompt(doc)
    message = chunker_instance.make_message(doc)
    chunk = (await chunker_instance.chunkify([doc]))[0]

    assert "How to proceed" in prompt
    assert message == {"role": "user", "content": prompt}
    assert chunk == Chunk(
        headline="Next steps",
        summary="Instructions for moving forward.",
        original_text="How to proceed",
        type="faq",
        source="faq.md",
    )
    model.text_chat.assert_awaited_once_with(messages=[message])


@pytest.mark.anyio
async def test_model_chunker_chunks_each_document_and_handles_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunk documents in order, and return no chunks for an empty collection."""
    chunker_instance = ImplModel()
    documents = [
        Document(type="a", source="a.md", text="A"),
        Document(type="b", source="b.md", text="B"),
    ]
    expected = [Mock(spec=Chunk), Mock(spec=Chunk)]
    process_document = AsyncMock(side_effect=expected)
    monkeypatch.setattr(chunker_instance, "_process_document", process_document)

    assert await chunker_instance.chunkify(documents) == expected
    assert [call.args[0] for call in process_document.await_args_list] == documents
    assert (await chunker_instance.chunkify([])) == []


def test_chunker_is_abstract() -> None:
    """The base chunker cannot be instantiated without implementing chunkify."""
    with pytest.raises(TypeError):
        Chunker()

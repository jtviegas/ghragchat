"""Unit tests for the ranker module."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tgedr_ghragchat.ranker import impl_default
from tgedr_ghragchat.document.chunk import Result


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for async ranker tests."""
    return "asyncio"


@pytest.mark.anyio
async def test_default_ranker_reorders_chunks_from_model_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the model's one-based order to rearrange retrieved chunks."""
    chunks = [
        Result(page_content="first", metadata={"id": 1}),
        Result(page_content="second", metadata={"id": 2}),
    ]
    model = Mock()
    model.text_chat = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=impl_default.RankOrder(order=[2, 1])))]
        )
    )
    monkeypatch.setattr(impl_default.Model, "instance", Mock(return_value=model))

    reranked = await impl_default.ImplDefault().rerank("question", chunks)

    assert reranked == [chunks[1], chunks[0]]
    call = model.text_chat.await_args
    assert call.kwargs["response_format"] is impl_default.RankOrder
    assert call.kwargs["messages"][0]["role"] == "system"
    assert "question" in call.kwargs["messages"][1]["content"]
    assert "# CHUNK ID: 1:" in call.kwargs["messages"][1]["content"]
    assert "# CHUNK ID: 2:" in call.kwargs["messages"][1]["content"]


def test_rank_order_model() -> None:
    """Create a rank order with a list of chunk ids."""
    order = impl_default.RankOrder(order=[3, 1, 2])
    assert order.order == [3, 1, 2]


def test_ranker_is_abstract() -> None:
    """The base ranker cannot be instantiated without implementing rerank."""
    with pytest.raises(TypeError):
        impl_default.Ranker()

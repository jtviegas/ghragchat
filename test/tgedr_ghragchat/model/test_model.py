"""Unit tests for model API wrappers."""

# ruff: noqa: SLF001

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tgedr_pycommons.utils.singleton import SingletonMeta
from tgedr_ghragchat.model import abstract as model_abstract
from tgedr_ghragchat.model import impl_openrouter as model_module


@pytest.fixture
def anyio_backend() -> str:
    """Use asyncio for async model tests."""
    return "asyncio"


@pytest.fixture(autouse=True)
def reset_model_singleton() -> None:
    """Reset singleton state so tests do not share a model instance."""
    SingletonMeta._instances.pop(model_abstract.Model, None)
    SingletonMeta._instances.pop(model_module.ImplOpenRouter, None)
    model_abstract.Model._Model__instance = None


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> tuple[model_module.ImplOpenRouter, Mock, Mock]:
    """Create a model with a mocked OpenAI client."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-api-key")
    monkeypatch.setenv("VECTOR_DB_URL", "test-vector-db")
    api = Mock()
    api.chat.completions.create = AsyncMock()
    api.chat.completions.parse = AsyncMock()
    api.images.generate = AsyncMock()
    api.audio.speech.create = AsyncMock()
    api.audio.transcriptions.create = AsyncMock()
    api.embeddings.create = AsyncMock()
    openai_constructor = Mock(return_value=api)
    monkeypatch.setattr(model_module, "AsyncOpenAI", openai_constructor)
    instance = model_abstract.Model.instance()
    assert isinstance(instance, model_module.ImplOpenRouter)
    return instance, api, openai_constructor


def test_instance_returns_singleton_and_initializes_once(model: tuple[model_module.ImplOpenRouter, Mock, Mock]) -> None:
    """Return the same cached model instance on repeated calls."""
    expected_model, _, openai_constructor = model

    assert model_abstract.Model.instance() is expected_model
    assert model_abstract.Model.instance() is expected_model
    openai_constructor.assert_called_once_with(
        base_url="https://openrouter.ai/api/v1",
        api_key="test-api-key",
    )


def test_init_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise a clear error when the OpenRouter key is missing."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("VECTOR_DB_URL", "test-vector-db")

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY environment variable is not set"):
        model_module.ImplOpenRouter()


@pytest.mark.anyio
async def test_text_chat_defaults_tools_to_empty_list(model: tuple[model_module.ImplOpenRouter, Mock, Mock]) -> None:
    """Send a non-streaming request and return the completion response."""
    instance, api, _ = model
    response = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="Hello from the model"))]
    )
    api.chat.completions.create.return_value = response
    messages = [{"role": "user", "content": "Hello"}]

    result = await instance.text_chat(messages)

    assert result is response
    api.chat.completions.create.assert_awaited_once_with(
        model="auto",
        messages=messages,
        reasoning_effort="medium",
        stream=False,
        tools=[],
    )


@pytest.mark.anyio
async def test_text_chat_passes_optional_arguments(model: tuple[model_module.ImplOpenRouter, Mock, Mock]) -> None:
    """Pass supplied tools, reasoning effort, and streaming option through."""
    from mcp.server import MCPServer

    instance, api, _ = model
    stream = object()
    api.chat.completions.create.return_value = stream
    messages = [{"role": "user", "content": "Think carefully"}]
    server = MCPServer("lookup-server")

    def lookup(term: str) -> str:
        return term

    server.add_tool(lookup, name="lookup")

    result = await instance.text_chat(messages, model_abstract.ReasoningEffort.HIGH, stream=True, tools=[server])

    assert result is stream
    call = api.chat.completions.create.await_args
    assert call.kwargs["model"] == "auto"
    assert call.kwargs["messages"] == messages
    assert call.kwargs["reasoning_effort"] == "high"
    assert call.kwargs["stream"] is True
    assert call.kwargs["tools"][0]["function"]["name"] == "lookup"


@pytest.mark.anyio
async def test_image_generate_decodes_image_and_passes_parameters(
    model: tuple[model_module.ImplOpenRouter, Mock, Mock],
) -> None:
    """Decode the returned base64 image and pass chosen image settings."""
    instance, api, _ = model
    image_bytes = b"fake-image-bytes"
    api.images.generate.return_value = SimpleNamespace(
        data=[SimpleNamespace(b64_json=base64.b64encode(image_bytes).decode("ascii"))]
    )

    result = await instance.image_generate(
        "A test image",
        aspect_ratio=model_abstract.AspectRatio.SIXTEEN_NINE,
        resolution=model_abstract.ImageResolution.TWO_K,
    )

    assert result == image_bytes
    api.images.generate.assert_awaited_once_with(
        model="x-ai/grok-imagine-image-2.0",
        prompt="A test image",
        extra_body={"aspect_ratio": "16:9", "resolution": "2K"},
        n=1,
    )


@pytest.mark.anyio
async def test_audio_generate_returns_audio_bytes(model: tuple[model_module.ImplOpenRouter, Mock, Mock]) -> None:
    """Return generated audio bytes and pass custom voice and format."""
    instance, api, _ = model
    audio_bytes = b"fake-mp3-data"
    api.audio.speech.create.return_value = SimpleNamespace(content=audio_bytes)

    result = await instance.audio_generate("Say hello", voice="custom-voice", output_format="wav")

    assert result == audio_bytes
    api.audio.speech.create.assert_awaited_once_with(
        model="mistralai/voxtral-mini-tts-2603",
        voice="custom-voice",
        input="Say hello",
        response_format="wav",
    )


@pytest.mark.anyio
async def test_audio_transcript_returns_text(model: tuple[model_module.ImplOpenRouter, Mock, Mock]) -> None:
    """Return transcript response and pass custom format and language."""
    instance, api, _ = model
    audio_file = object()
    response = SimpleNamespace(text="Recognized words")
    api.audio.transcriptions.create.return_value = response

    result = await instance.audio_transcript(audio_file, output_format="text", language="fr")

    assert result is response
    api.audio.transcriptions.create.assert_awaited_once_with(
        model="openai/gpt-4o-mini-transcribe",
        file=audio_file,
        response_format="text",
        language="fr",
    )


@pytest.mark.anyio
async def test_text_chat_parses_structured_response(model: tuple[model_module.ImplOpenRouter, Mock, Mock]) -> None:
    """Use the parse endpoint and return its parsed response when a format is supplied."""
    instance, api, _ = model
    response = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(parsed={"answer": "structured"}))]
    )
    api.chat.completions.parse.return_value = response
    messages = [{"role": "user", "content": "Return structured data"}]
    response_format = Mock()

    result = await instance.text_chat(messages, response_format=response_format)

    assert result is response
    api.chat.completions.parse.assert_awaited_once_with(
        model="auto",
        messages=messages,
        reasoning_effort="medium",
        tools=[],
        response_format=response_format,
    )
    api.chat.completions.create.assert_not_called()


@pytest.mark.anyio
async def test_create_embeddings_returns_embedding_vectors(
    model: tuple[model_module.ImplOpenRouter, Mock, Mock],
) -> None:
    """Return each vector from the embedding endpoint."""
    instance, api, _ = model
    vectors = [[0.1, 0.2], [0.3, 0.4]]
    api.embeddings.create.return_value = SimpleNamespace(data=[SimpleNamespace(embedding=vector) for vector in vectors])
    texts = ["first", "second"]

    result = await instance.create_embeddings(texts)

    assert result == vectors
    api.embeddings.create.assert_awaited_once_with(model="text-embedding-3-small", input=texts)

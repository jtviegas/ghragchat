"""Model module for interacting with various AI models."""

from abc import ABC, abstractmethod
from enum import Enum
import os

from typing import Any, ClassVar
from mcp.server import MCPServer
from openai.types.audio.transcription import Transcription
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ParsedChatCompletion
from openai import AsyncStream

from tgedr_pycommons.utils.singleton import SingletonMeta
from tgedr_pycommons.utils.reflection import UtilsReflection


class ReasoningEffort(Enum):
    """Reasoning effort levels supported by the model."""

    NONE = "none"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class ImageResolution(Enum):
    """Image resolution levels supported by the model."""

    ONE_K = "1K"
    TWO_K = "2K"


class AspectRatio(Enum):
    """Aspect ratio levels supported by the model."""

    ONE_ONE = "1:1"
    SIXTEEN_NINE = "16:9"
    NINE_SIXTEEN = "9:16"
    FOUR_THREE = "4:3"
    THREE_FOUR = "3:4"
    THREE_TWO = "3:2"
    TWO_THREE = "2:3"
    AUTO = "auto"


class AbstractModel(ABC):
    """Model manager for interacting with various AI models."""

    @abstractmethod
    async def text_chat(
        self,
        messages: list[dict[str, Any]],
        reasoning_effort: ReasoningEffort = ReasoningEffort.MEDIUM,
        stream: bool = False,  # noqa: FBT001, FBT002
        tools: list[MCPServer] | None = None,
        response_format: Any | None = None,  # noqa: ANN401
        *,
        max_tool_rounds: int = 5,
    ) -> ChatCompletion | AsyncStream[ChatCompletionChunk] | ParsedChatCompletion[Any]:
        """Send a chat completion request to the model.

        Parameters
        ----------
        messages : list[dict[str, Any]]
            The conversation messages to send.
        reasoning_effort : ReasoningEffort, optional
            The reasoning effort level, is MEDIUM by default.
        stream : bool, optional
            Whether to stream the response, is False by default.
        tools : list[server.MCPServer] | None, optional
            Tools available to the model, omitted by default.
        response_format : Any | None, optional
            The response format for the model, omitted by default.
        max_tool_rounds : int, keyword-only
            Maximum number of MCP tool-call rounds before raising an error.

        Returns
        -------
        ChatCompletion | AsyncStream[ChatCompletionChunk] | ParsedChatCompletion[ResponseFormatT]
            The chat completion response, or a stream of chunks if streaming, or a parsed completion if a response format is provided.
        """
        raise NotImplementedError

    @abstractmethod
    async def image_generate(
        self,
        prompt: str,
        aspect_ratio: AspectRatio = AspectRatio.AUTO,
        resolution: ImageResolution = ImageResolution.ONE_K,
    ) -> bytes:
        """Generate an image from a text prompt.

        you can use the output image bytes in several ways:
            Image.open(BytesIO(response))

        You can also save it to a file using:
            output_path = Path("generated.png")
            output_path.write_bytes(response)
        or:
            with open(output_path, "wb") as f:
                f.write(response)

        and then open the saved image using:
            Image.open(output_path.resolve())

        Parameters
        ----------
        prompt : str
            The text prompt describing the image to generate.
        aspect_ratio : AspectRatio, optional
            The aspect ratio of the generated image, is AUTO by default.
        resolution : ImageResolution, optional
            The resolution of the generated image, is ONE_K by default.


        Returns
        -------
        bytes
            The generated image data as bytes.
        """
        raise NotImplementedError

    @abstractmethod
    async def audio_generate(
        self,
        text_input: str,
        voice: str = "en_paul_neutral",
        output_format: str = "mp3",
    ) -> bytes:
        """Generate audio speech from text.

        Parameters
        ----------
        text_input : str
            The text to convert to speech.
        voice : str, optional
            The voice to use, is "en_paul_neutral" by default.
        output_format : str, optional
            The audio format, is "mp3" by default.

        Returns
        -------
        bytes
            The generated audio speech response.
        """
        raise NotImplementedError

    @abstractmethod
    async def audio_transcript(
        self,
        audio_file: "FileTypes",  # pyright: ignore[reportUndefinedVariable]  # noqa: F821
        output_format: str = "json",
        language: str = "en",
    ) -> Transcription:
        """Transcribe audio to text.

        Parameters
        ----------
        audio_file : FileTypes
            The audio file to transcribe.
        output_format : str, optional
            The output format, is "json" by default.
        language : str, optional
            The language of the audio, is "en" by default.

        Returns
        -------
        Transcription
            The transcription response.
        """
        raise NotImplementedError

    @abstractmethod
    async def create_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Create embeddings for a list of texts.

        Parameters
        ----------
        texts : list[str]
            The texts to create embeddings for.

        Returns
        -------
        list[list[float]]
            The embeddings for each text.
        """
        raise NotImplementedError


class Model(metaclass=SingletonMeta):
    """Singleton class for managing the model instance."""

    ENV_VAR_DEFAULT_IMPL: ClassVar[str] = "MODEL_DEFAULT_IMPL"
    __instance: ClassVar["Model"] = None
    __default_impl: ClassVar[str] = "tgedr_ghragchat.model.impl_openrouter.ImplOpenRouter"

    def __init__(self) -> None:
        """Initialize the singleton and load the configured model implementation."""
        impl: str = os.getenv(self.ENV_VAR_DEFAULT_IMPL, self.__default_impl)
        self.__impl: AbstractModel = UtilsReflection.load_class(impl, parent_check=AbstractModel)()

    @classmethod
    def instance(cls) -> AbstractModel:
        """Return the singleton model implementation instance.

        Returns
        -------
        AbstractModel
            The configured model implementation instance.
        """
        if cls.__instance is None:
            cls.__instance = cls()
        return cls.__instance.__impl  # noqa: SLF001

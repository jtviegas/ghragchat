"""Model module for interacting with various AI models via OpenRouter API."""

from typing import Any, ClassVar
import base64
import os
import logging
from openai import OpenAI, Stream
from openai.types.audio.transcription import Transcription
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from tgedr_ghragchat.model.abstract import AbstractModel
from tgedr_ghragchat.model.abstract import ReasoningEffort, ImageResolution, AspectRatio


logger = logging.getLogger(__name__)


class ImplOpenRouter(AbstractModel):
    """Singleton model manager for interacting with various AI models via OpenRouter API."""

    __api_url: ClassVar[str] = "https://openrouter.ai/api/v1"

    __models: ClassVar[dict[str, dict[str, str]]] = {
        "text": "auto",
        "image": "x-ai/grok-imagine-image-2.0",
        "voice": "mistralai/voxtral-mini-tts-2603",
        "audio": "openai/gpt-4o-mini-transcribe",
        "embedding": "text-embedding-3-small",
    }

    def __init__(self) -> None:
        """Initialize the model with an OpenRouter API key."""
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is not set.")  # noqa: EM101, TRY003
        self._api = OpenAI(base_url=ImplOpenRouter.__api_url, api_key=api_key)

    def text_chat(
        self,
        messages: list[dict[str, Any]],
        reasoning_effort: ReasoningEffort = ReasoningEffort.MEDIUM,
        stream: bool = False,  # noqa: FBT001, FBT002
        tools: list[dict[str, Any]] | None = None,
        response_format: Any | None = None,  # noqa: ANN401
    ) -> ChatCompletion | Stream[ChatCompletionChunk]:
        """Send a chat completion request to the model.

        Parameters
        ----------
        messages : list[dict[str, Any]]
            The conversation messages to send.
        reasoning_effort : ReasoningEffort, optional
            The reasoning effort level, is MEDIUM by default.
        stream : bool, optional
            Whether to stream the response, is False by default.
        tools : list[dict[str, Any]] | Omit, optional
            Tools available to the model, omitted by default.
        response_format : Any | None, optional
            The response format for the model, omitted by default.

        Returns
        -------
        ChatCompletion | Stream[ChatCompletionChunk]
            The chat completion response, or a stream of chunks if streaming.
        """
        logger.info(f"[text_chat|in] Sending chat request with {len(messages)} messages")
        if tools is None:
            tools = []

        if response_format is None:
            response = self._api.chat.completions.create(
                model=self.__models["text"],
                messages=messages,
                reasoning_effort=reasoning_effort.value,
                stream=stream,
                tools=tools,
            )
            result = response if stream else response.choices[0].message.content
        else:
            response = self._api.chat.completions.parse(
                model=self.__models["text"],
                messages=messages,
                reasoning_effort=reasoning_effort.value,
                tools=tools,
                response_format=response_format,
            )
            result = response.choices[0].message.parsed

        logger.info(
            f"[text_chat|out] Received response with {len(result) if hasattr(result, '__len__') else 'unknown'} length"
        )
        return result

    def image_generate(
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
        logger.info(f"[image_generate|in] Generating image with prompt: {prompt}")
        response = self._api.images.generate(
            model=self.__models["image"],
            prompt=prompt,
            extra_body={"aspect_ratio": aspect_ratio.value, "resolution": resolution.value},
            n=1,
        )
        image_base64 = response.data[0].b64_json
        image_data = base64.b64decode(image_base64)

        logger.info(
            f"[image_generate|out] Generated image with {len(image_data) if hasattr(image_data, '__len__') else 'unknown'} length"
        )
        return image_data

    def audio_generate(
        self,
        text_input: str,
        voice: str = "en_paul_neutral",
        output_format: str = "mp3",
    ) -> Any:  # noqa: ANN401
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
        Any
            The generated audio speech response.
        """
        logger.info(
            f"[audio_generate|in] Generating audio with text_input: {text_input}, voice: {voice}, output_format: {output_format}"
        )
        response = self._api.audio.speech.create(
            model=self.__models["voice"], voice=voice, input=text_input, response_format=output_format
        )
        logger.info(
            f"[audio_generate|out] Generated audio with {len(response.content) if hasattr(response.content, '__len__') else 'unknown'} length"
        )
        return response.content

    def audio_transcript(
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
        logger.info(
            f"[audio_transcript|in] Transcribing audio with audio_file: {audio_file}, output_format: {output_format}, language: {language}"
        )
        response = self._api.audio.transcriptions.create(
            model=self.__models["audio"],
            file=audio_file,
            response_format=output_format,
            language=language,
        )
        logger.info(
            f"[audio_transcript|out] Transcribed audio with {len(response.text) if hasattr(response.text, '__len__') else 'unknown'} length"
        )
        return response.text

    def create_embeddings(self, texts: list[str]) -> list[list[float]]:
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
        logger.info(f"[create_embeddings|in] Creating embeddings for {len(texts)} texts")
        response = self._api.embeddings.create(model=self.__models["embedding"], input=texts).data
        vectors = [e.embedding for e in response]
        logger.info(f"[create_embeddings|out] Created embeddings for {len(vectors)} texts")
        return vectors

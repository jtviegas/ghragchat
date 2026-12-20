"""Model module for interacting with various AI models via OpenRouter API."""

import base64
import json
import logging
import os
from contextlib import AsyncExitStack
from typing import Any, ClassVar

from mcp import Client
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent, Tool
from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ParsedChatCompletion,
)
from openai.types.audio.transcription import Transcription
from openai.types.chat.chat_completion_tool_message_param import ChatCompletionToolMessageParam

from tgedr_ghragchat.model.abstract import AbstractModel, AspectRatio, ImageResolution, ReasoningEffort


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
        self._api: AsyncOpenAI = AsyncOpenAI(base_url=ImplOpenRouter.__api_url, api_key=api_key)

    @staticmethod
    def _to_model_tool(tool: Tool) -> dict[str, Any]:
        """Convert one MCP tool schema to the OpenAI function-tool shape."""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }

    @staticmethod
    def _tool_result_content(result: CallToolResult) -> str:
        """Serialize structured or text MCP content for the OpenAI tool message."""
        if result.structured_content is not None:
            payload = result.structured_content
        else:
            payload = [
                {"type": "text", "text": content.text}
                if isinstance(content, TextContent)
                else content.model_dump(exclude_none=True)
                for content in result.content
            ]
        if result.is_error:
            payload = {"error": payload}
        return json.dumps(payload, ensure_ascii=False)

    async def _call_mcp_tool(
        self,
        tool_call: ChatCompletionMessageFunctionToolCall,
        mcp_servers: list[MCPServer],
        tool_connections: dict[MCPServer, Client],
    ) -> str:
        """Resolve and execute one model-requested call via the active MCP clients."""
        if tool_call.type != "function":
            return json.dumps({"error": f"Unsupported tool-call type: {tool_call.type}"})

        arguments = self._parse_tool_arguments(tool_call.function.arguments)
        if isinstance(arguments, str):
            return json.dumps({"error": arguments}, ensure_ascii=False)

        try:
            matches = await self._find_tool_servers(tool_call.function.name, mcp_servers, tool_connections)
        except MCPError as exc:
            return json.dumps({"error": exc.message}, ensure_ascii=False)
        except Exception:
            logger.exception("Failed while discovering MCP tool %s", tool_call.function.name)
            return json.dumps({"error": "MCP tool discovery failed."})

        if not matches:
            return json.dumps({"error": f"Unknown MCP tool: {tool_call.function.name}"})
        if len(matches) > 1:
            server_names = ", ".join(mcp_server.name for mcp_server in matches)
            return json.dumps({"error": f"Tool name {tool_call.function.name!r} is ambiguous across: {server_names}"})

        result = await tool_connections[matches[0]].call_tool(tool_call.function.name, arguments)
        return self._tool_result_content(result)

    @staticmethod
    def _parse_tool_arguments(raw_arguments: str) -> dict[str, Any] | str:
        """Parse function arguments, returning an error message for invalid shapes."""
        try:
            arguments = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"Invalid JSON arguments: {exc.msg}"
        if not isinstance(arguments, dict):
            return "Tool arguments must be a JSON object"
        return arguments

    @staticmethod
    async def _find_tool_servers(
        tool_name: str,
        mcp_servers: list[MCPServer],
        tool_connections: dict[MCPServer, Client],
    ) -> list[MCPServer]:
        """Find all configured MCP servers advertising a tool name."""
        matching_servers = []
        for mcp_server in mcp_servers:
            client = tool_connections[mcp_server]
            listed = await client.list_tools()
            if any(tool.name == tool_name for tool in listed.tools):
                matching_servers.append(mcp_server)
        return matching_servers

    async def _handle_tool_call(
        self,
        message: ChatCompletionMessage,
        mcp_servers: list[MCPServer],
        *,
        tool_connections: dict[MCPServer, Client],
    ) -> list[ChatCompletionToolMessageParam]:
        """Handle tool calls requested by the model.

        Parameters
        ----------
        message : ChatCompletionMessage
            The assistant message containing the tool calls to handle.
        mcp_servers : list[MCPServer]
            The candidate MCP servers whose registered tools may be dispatched.
        tool_connections : dict[MCPServer, Client]
            Active MCP client sessions, opened by text_chat for this turn.

        Returns
        -------
        list[ChatCompletionToolMessageParam]
            The tool response messages to append to the conversation.
        """
        logger.info("[_handle_tool_call|in] Dispatching %d model tool call(s)", len(message.tool_calls))
        if not message.tool_calls:
            return []

        responses: list[ChatCompletionToolMessageParam] = []
        for tool_call in message.tool_calls:
            if tool_call.type != "function":
                content = json.dumps({"error": f"Unsupported tool-call type: {tool_call.type}"})
            else:
                try:
                    content = await self._call_mcp_tool(tool_call, mcp_servers, tool_connections)
                except MCPError as exc:
                    content = json.dumps({"error": exc.message}, ensure_ascii=False)
                except UnexpectedToolError as exc:
                    logger.exception("MCP tool failed for %s", tool_call.function.name)
                    content = json.dumps({"error": str(exc)}, ensure_ascii=False)
                except ToolError as exc:
                    content = json.dumps({"error": str(exc)}, ensure_ascii=False)
                except Exception:  # Keep one failed server call from aborting the rest of the turn.
                    logger.exception("MCP call failed for tool %s", tool_call.function.name)
                    content = json.dumps({"error": "MCP tool execution failed."})
            responses.append(
                ChatCompletionToolMessageParam(
                    role="tool",
                    tool_call_id=tool_call.id,
                    content=content,
                )
            )
        logger.info("[_handle_tool_call|out]")
        return responses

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
        logger.info(f"[text_chat|in] Sending chat request with {len(messages)} messages")

        if max_tool_rounds < 0:
            raise ValueError("max_tool_rounds must not be negative")  # noqa: EM101, TRY003

        mcp_servers = tools or []
        model_tools = []
        tool_connections: dict[MCPServer, Client] = {}
        assistant_messages: list[ChatCompletionAssistantMessageParam] = []
        tool_messages: list[ChatCompletionToolMessageParam] = []
        async with AsyncExitStack() as exit_stack:
            for mcp_server in mcp_servers:
                client = await exit_stack.enter_async_context(Client(mcp_server))
                tool_connections[mcp_server] = client
                listed = await client.list_tools()
                model_tools.extend(self._to_model_tool(item) for item in listed.tools)

            result: ChatCompletion | AsyncStream[ChatCompletionChunk] | ParsedChatCompletion[Any]
            for tool_round in range(max_tool_rounds + 1):
                request_messages = [*messages, *assistant_messages, *tool_messages]
                if response_format is None:
                    response: (
                        ChatCompletion | AsyncStream[ChatCompletionChunk]
                    ) = await self._api.chat.completions.create(
                        model=self.__models["text"],
                        messages=request_messages,
                        reasoning_effort=reasoning_effort.value,
                        stream=stream,
                        tools=model_tools,
                    )
                else:
                    response: ParsedChatCompletion[Any] = await self._api.chat.completions.parse(
                        model=self.__models["text"],
                        messages=request_messages,
                        reasoning_effort=reasoning_effort.value,
                        tools=model_tools,
                        response_format=response_format,
                    )

                if stream or response.choices[0].finish_reason != "tool_calls":
                    result = response
                    break
                if tool_round == max_tool_rounds:
                    message = f"Model exceeded the tool-call limit ({max_tool_rounds})"
                    raise RuntimeError(message)

                message = response.choices[0].message
                assistant_messages.append(
                    {
                        "role": "assistant",
                        "content": message.content,
                        "tool_calls": [call.model_dump() for call in message.tool_calls or []],
                    }
                )
                logger.info("[text_chat] Tool call requested by the model: %s", message)
                tool_messages.extend(
                    await self._handle_tool_call(
                        message,
                        mcp_servers,
                        tool_connections=tool_connections,
                    )
                )
        logger.info(
            f"[text_chat|out] Received response with {len(result) if hasattr(result, '__len__') else 'unknown'} length"
        )
        return result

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
        logger.info(f"[image_generate|in] Generating image with prompt: {prompt}")
        response = await self._api.images.generate(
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
        logger.info(
            f"[audio_generate|in] Generating audio with text_input: {text_input}, voice: {voice}, output_format: {output_format}"
        )
        response = await self._api.audio.speech.create(
            model=self.__models["voice"], voice=voice, input=text_input, response_format=output_format
        )
        logger.info(
            f"[audio_generate|out] Generated audio with {len(response.content) if hasattr(response.content, '__len__') else 'unknown'} length"
        )
        return response.content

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
        logger.info(
            f"[audio_transcript|in] Transcribing audio with audio_file: {audio_file}, output_format: {output_format}, language: {language}"
        )
        response = await self._api.audio.transcriptions.create(
            model=self.__models["audio"],
            file=audio_file,
            response_format=output_format,
            language=language,
        )
        logger.info(
            f"[audio_transcript|out] Transcribed audio with {len(response.text) if hasattr(response.text, '__len__') else 'unknown'} length"
        )
        return response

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
        logger.info(f"[create_embeddings|in] Creating embeddings for {len(texts)} texts")
        response = (await self._api.embeddings.create(model=self.__models["embedding"], input=texts)).data
        vectors = [e.embedding for e in response]
        logger.info(f"[create_embeddings|out] Created embeddings for {len(vectors)} texts")
        return vectors

# tgedr-ghragchat

![Coverage](./coverage.svg)
[![PyPI](https://img.shields.io/pypi/v/tgedr-ghragchat)](https://pypi.org/project/tgedr-ghragchat/)

`tgedr-ghragchat` is a Python toolkit for preparing and indexing documents and interacting with AI models through OpenRouter. It includes a configurable document loader, model-assisted chunking, a ChromaDB-backed vector store, relevance ranking, and an MCP server for exposing vector-store operations as tools.

## Features

- **Document ingestion:** Load files from a configurable `tgedr_dataops` source and represent them as typed documents.
- **Chunking:** Convert documents to structured chunks containing a headline, summary, source, type, and original text.
- **Vector search:** Persist chunks in ChromaDB, create embeddings, retrieve matches, and rerank results.
- **Model operations:** Use OpenRouter for chat completions, structured responses, image generation, text-to-speech, audio transcription, and embeddings.
- **MCP server:** Expose vector database `add` and `query` operations over streamable HTTP.
- **Extensible components:** Abstract interfaces allow alternative loaders, chunkers, rankers, model providers, vector stores, and MCP server implementations.

## Installation

Requires Python 3.12. Install from PyPI with pip:

```bash
pip install tgedr-ghragchat
```

Or install from a checkout using [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jtviegas/ghragchat.git
cd ghragchat
uv sync
```

## Configuration

Components read configuration from environment variables first, then from a configuration mapping passed to their constructors, then from defaults. Do not commit credentials; provide them through your shell, deployment environment, or an ignored local `.env` file.

### Model credentials

Set `OPENROUTER_API_KEY` before using the default model implementation:

```bash
export OPENROUTER_API_KEY="your-openrouter-api-key"
```

The `MODEL_DEFAULT_IMPL` setting can select another class implementing `AbstractModel`. If it is not set, the OpenRouter implementation is used.

### Vector database

The default vector database uses a temporary directory when no storage location is configured. Set these optional variables to persist data and tune retrieval:

| Environment variable | Purpose | Default |
| --- | --- | --- |
| `VECTORDBWRAPPER_STORAGE_URL` | ChromaDB persistence directory | Temporary directory |
| `VECTORDBWRAPPER_RETRIEVAL_K` | Maximum results returned by vector queries | `10` |
| `VECTORDBWRAPPER_RANKER_IMPL` | Fully qualified `Ranker` implementation class | Built-in default ranker |

The vector wrapper also accepts these values in a config dictionary, using lowercase keys such as `vectordbwrapper_storage_url`.

## Usage

### Load and chunk documents

```python
from tgedr_ghragchat.document.document import Documents
from tgedr_ghragchat.chunker.impl_model import ImplModel

# The directory contains one subdirectory per document type, with Markdown files below it.
documents = Documents.load("knowledge")
chunks = ImplModel().chunkify(documents.documents)
```

The model-based chunker requires `OPENROUTER_API_KEY` and returns `Chunk` objects with generated summaries and original source text.

### Use the vector database

```python
from tgedr_ghragchat.vector_db_wrapper.impl_default import ImplDefault

vector_db = ImplDefault()
vector_db.add("knowledge", chunks)
results = vector_db.query("knowledge", "How do I get started?")

for result in results:
    print(result.page_content, result.metadata)
```

Use `get(collection)` to retrieve every item and `delete(collection)` to remove a collection. ChromaDB storage is temporary by default; configure `VECTORDBWRAPPER_STORAGE_URL` to retain the database between runs.

### Start the MCP server

The default server provides `add(collection, chunks)` and `query(collection, msg)` tools using the configured vector database. Start it with:

```bash
uv run python -m tgedr_ghragchat.mcp.vector_db_server
```

It uses streamable HTTP on port `8000` by default. Configure `VECTORDBSERVER_NAME`, `VECTORDBSERVER_VECTOR_DB_WRAPPER_IMPL`, and `VECTORDBSERVER_PORT` to customize the server name, vector wrapper implementation, and port. Its client endpoint is typically `http://localhost:8000/mcp`.

### Test the MCP server

`VectorDbServer` is an application wrapper, not an MCP server itself. It owns an `MCPServer` instance in `_mcp`, and that is the object the MCP `Client` accepts for an in-process connection. Passing the wrapper directly fails with:

```text
TypeError: 'VectorDbServer' object does not support the asynchronous context manager protocol
```

Connect the client to `server._mcp` instead. No HTTP server, port, or network call is involved, so tests are fast and isolated:

```python
import pytest
from mcp import Client

from tgedr_ghragchat.mcp.vector_db_server import VectorDbServer


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def client():
    server = VectorDbServer()
    async with Client(server._mcp, raise_exceptions=True) as c:
        yield c


@pytest.mark.anyio
async def test_add_then_read_resource(client: Client) -> None:
    chunk = {
        "headline": "Heading",
        "summary": "Summary",
        "original_text": "Original text",
        "type": "guide",
        "source": "guide/example.md",
    }

    await client.call_tool("add", {"collection": "docs", "chunks": [chunk]})
    resource = await client.read_resource("all://docs")

    assert "Heading" in resource.contents[0].text
```

Points to keep in mind:

- **Use the real tool schema.** `add` takes `collection` and `chunks`, and returns `None`; `query` takes `collection` and `msg`. Arguments from unrelated examples (such as `{"a": 1, "b": 2}`) fail validation.
- **Replace the vector store.** The default wrapper writes to a temporary ChromaDB directory and calls the embedding model. For unit tests, inject a fake implementation through the `vectordbserver_vector_db_wrapper_impl` config key:

  ```python
  server = VectorDbServer(
      {"vectordbserver_vector_db_wrapper_impl": "tests.fake_vector_db.FakeVectorDb"}
  )
  ```

  The class must subclass `VectorDbWrapper` and implement `add`, `delete`, `get`, and `query`.
- **Resources and prompts are callable too.** Use `await client.read_resource("all://<collection>")` for the `all` resource and `await client.get_prompt("with_argument", {"argument": "..."})` for the prompt.
- **Discover what is registered** with `await client.list_tools()`, `await client.list_resources()`, `await client.list_resource_templates()`, and `await client.list_prompts()`.
- **Test over HTTP only when transport matters.** Start the server with `uv run python -m tgedr_ghragchat.mcp.vector_db_server` and connect with `Client("http://localhost:8000/mcp")`.

### Call the model directly

```python
from tgedr_ghragchat.model.abstract import Model

model = Model.instance()
reply = model.text_chat([{"role": "user", "content": "Summarize vector search."}])
embedding = model.create_embeddings(["A short sentence"])[0]
```

Additional model methods include `image_generate`, `audio_generate`, and `audio_transcript`. `text_chat` also accepts a reasoning-effort option, tool definitions, and a structured response format.

## Development and tests

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and Bash.

```bash
git clone https://github.com/jtviegas/ghragchat.git
cd ghragchat
./helper.sh reqs
```

Run unit tests with coverage reports:

```bash
./helper.sh test
```

The command writes terminal, HTML, XML, and JUnit reports. Generate the coverage badge referenced above after tests pass:

```bash
./helper.sh test_coverage_check 100
```

Run focused tests with:

```bash
uv run pytest test/tgedr_ghragchat/model/test_model.py --cov=src/tgedr_ghragchat/model --cov-report=term-missing
```

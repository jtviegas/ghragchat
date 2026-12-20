"""Utilities for chunking documents into smaller pieces."""

import logging
import json
from tenacity import retry, wait_exponential

from tgedr_ghragchat.chunker.abstract import Chunker
from tgedr_ghragchat.document.chunk import Chunk
from tgedr_ghragchat.document.document import Document
from tgedr_ghragchat.model.abstract import Model


logger = logging.getLogger(__name__)
wait = wait_exponential(multiplier=1, min=10, max=240)


class ImplModel(Chunker):
    """Utility class for chunking documents into smaller pieces."""

    def make_prompt(self, document: Document):  # noqa: ANN201, D102
        return f"""
      You take a document and you devise an `headline` describing it in one sentence and a `summary` describing the whole content in a paragraph.
      Return the result as a JSON object with `headline`, `summary`, and `original_text` fields.

      Here is the document:

      {document.text}

      Respond with the JSON object.
      """

    def make_message(self, document: Document):  # noqa: ANN201, D102
        return {"role": "user", "content": self.make_prompt(document)}

    @retry(wait=wait)
    async def _process_document(self, document: Document) -> Chunk:
        logger.info(f"[_process_document|in] Processing document from {document.source}")
        message = self.make_message(document)
        response = await Model.instance().text_chat(messages=[message])
        chunk: Chunk = Chunk(
            **(json.loads(response.choices[0].message.content)), source=document.source, type=document.type
        )
        logger.info(
            f"[_process_document|out] Processed document from {document.source} into chunk with headline: {chunk.headline}"
        )
        return chunk

    async def chunkify(self, documents: list[Document]) -> list[Chunk]:
        """Chunk each document in the collection into a list of Chunk objects."""
        logger.info(f"[chunkify|in] Processing {len(documents)} documents")
        chunks: list[Chunk] = [await self._process_document(document) for document in documents]
        logger.info(f"[chunkify|out] Processed {len(chunks)} chunks")
        return chunks

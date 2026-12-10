"""Reranking of document chunks by relevance to a question."""

from abc import ABC, abstractmethod
from pydantic import BaseModel, Field

from tgedr_ghragchat.document.chunk import Result


class RankOrder(BaseModel):  # noqa: D101
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


class Ranker(ABC):
    """Interface for reranking document chunks by relevance to a question."""

    @abstractmethod
    def rerank(self, question: str, chunks: list[Result]) -> list[Result]:
        """Rerank document chunks by relevance to a question.

        Args:
            question: The user's question to rank chunks against.
            chunks: List of document chunks to rerank.

        Returns:
            List of chunks reordered by relevance to the question.
        """
        raise NotImplementedError

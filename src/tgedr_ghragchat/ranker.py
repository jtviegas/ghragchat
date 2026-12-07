"""Reranking of document chunks by relevance to a question."""

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field
from tgedr_ghragchat.model import Model
from tgedr_ghragchat.doc_chunker import Result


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


class DefaultRanker(Ranker):
    """Reranks document chunks by relevance to a question."""

    def rerank(self, question: str, chunks: list[Result]) -> list[Result]:
        """Rerank chunks based on relevance to the question.

        Args:
            question: The user's question to rank chunks against.
            chunks: List of document chunks to rerank.

        Returns:
            List of chunks reordered by relevance to the question.
        """
        system_prompt = """
        You are a document re-ranker.
        You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
        The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance,
        but you may be able to improve on that.
        You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
        Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
        """
        user_prompt = (
            f"The user has asked the following question:\n\n{question}\n\n"
            f"Order all the chunks of text by relevance "
            f"to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
        )
        user_prompt += "Here are the chunks:\n\n"
        for index, chunk in enumerate(chunks):
            user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
        user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        order = Model.instance().text_chat(messages=messages, response_format=RankOrder)

        return [chunks[i - 1] for i in order.order]

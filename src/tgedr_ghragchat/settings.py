"""Application settings module."""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables and the .env file."""

    source_impl: str | None = Field(None, description="Source implementation class to retrieve data with")
    openrouter_api_key: str | None = Field(None, description="OpenRouter API key for accessing the model")
    vector_db_url: str = Field(..., description="URL for the vector database")
    vector_retrieval_k: int = Field(5, description="Number of results to retrieve from the vector database")

"""Document loaders for the ghragchat application."""

from abc import ABC, abstractmethod


class Loader(ABC):
    """Abstract base class for document loaders."""

    @abstractmethod
    def load(self, src: str, dest: str, **kwargs) -> None:  # noqa: ANN003
        """Load documents from a source into a destination path.

        Args:
            src: Source location to read documents from.
            dest: Destination path to write documents to.
            **kwargs: Additional keyword arguments for loading.
        """
        raise NotImplementedError

# src/models/backends/backends_base.py
from abc import ABC, abstractmethod


class LLMBackend(ABC):
    """
    Backend adapter interface.
    Backends are responsible ONLY for prompt -> text generation.
    """

    name: str
    max_safe_workers: int | None = None

    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass

    def generate_with_image(
        self,
        prompt: str,
        image_b64: str,
        mime_type: str = "image/jpeg",
        max_tokens: int | None = None,
    ) -> str:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support vision input"
        )

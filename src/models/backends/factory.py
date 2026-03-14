# src/models/backends/factory.py

from src.models.backends.openai_backend import OpenAIBackend
from src.models.backends.ollama_backend import OllamaBackend
from src.models.backends.openai_image_backend import OpenAIImageBackend
from src.config.config_classes import ModelConfig


def build_backend(model_cfg: ModelConfig):
    """
    Create execution backend from ModelConfig only.

    ModelConfig defines:
      - backend (openai | ollama | ...)
      - model_name
      - temperature
    """

    backend_type = model_cfg.backend

    if not backend_type:
        raise ValueError(
            "ModelConfig.backend must be set (e.g. 'openai', 'ollama')"
        )

    if backend_type == "openai":
        return OpenAIBackend(
            model_name=model_cfg.model_name,
            temperature=model_cfg.temperature,
        )

    if backend_type == "ollama":
        return OllamaBackend(
            model_name=model_cfg.model_name,
            temperature=model_cfg.temperature,
        )

    if backend_type == "openai_image":
        return OpenAIImageBackend(
            model_name=model_cfg.model_name,
            size=getattr(model_cfg, "image_size", "1024x1024"),
        )

    raise ValueError(f"Unknown backend type: {backend_type}")

from src.models.models_base import BaseModel
from src.models.model_registry import register_model
from src.models.backends.factory import build_backend
from src.config.config_classes import ModelConfig

@register_model("image_generation")
class ImageGenerationModel(BaseModel):
    def __init__(self, model_cfg: ModelConfig, llm_cfg=None, meta_cfg=None):
        super().__init__(model_cfg)
        self.backend = build_backend(model_cfg)

    def generate(self, prompt: str) -> str:
        """
        Generate image from prompt.
        Returns base64 string.
        """
        return self.backend.generate(prompt)

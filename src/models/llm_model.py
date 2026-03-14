# src/models/generic_llm_model.py

from src.models.models_base import LLMBaseModel
from src.parsers.parser_registry import get_parser
from src.prompts.prompt_registry import get_prompt
from src.models.model_registry import register_model
from pathlib import Path

@register_model("llm")
class GenericLLMModel(LLMBaseModel):
    """
    Generic, task-driven LLM model.
    Fully defined by:
      - ModelConfig (backend + model_name)
      - LLMConfig (task, template, parser)
    """

    def __init__(self, model_cfg, llm_cfg, meta_cfg):
        super().__init__(model_cfg, llm_cfg, meta_cfg)
        # Allow backend-only usage for vision/eval stages that do not need
        # parser/template-driven text generation.
        if llm_cfg is None:
            self.parser = None
            self.template = None
            self.cache = None
            return

        # -----------------------------
        # Resolve parser
        # -----------------------------
        self.parser = get_parser(llm_cfg.parser)

        # -----------------------------
        # Resolve prompt template
        # -----------------------------
        self.template = get_prompt(llm_cfg.template)

        # -----------------------------
        # Optional: cache
        # -----------------------------
        if meta_cfg.enable_cache:
            self.cache = self._init_cache(meta_cfg)
        else:
            self.cache = None

    def _init_cache(self, meta_cfg):
        from src.utils.llm_cache import LLMCache

        return LLMCache(
            cache_dir=Path(meta_cfg.cache_dir),
        )

    # -----------------------------
    # Explicitly unsupported APIs
    # -----------------------------
    def train_model(self, *args, **kwargs):
        raise NotImplementedError("LLM models do not support training")

    def predict_dataset(self, *args, **kwargs):
        raise NotImplementedError("LLM models do not support predict_dataset")

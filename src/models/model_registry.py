# src/models/model_registry.py

from typing import Type, Dict, List
from src.models.models_base import BaseModel


class ModelRegistry:
    """
    Central registry for model classes.

    Models register themselves via @register_model("name")
    when their module is imported.
    """

    def __init__(self):
        self._registry: Dict[str, Type[BaseModel]] = {}

    def register(self, name: str):
        def decorator(cls: Type[BaseModel]):
            if not issubclass(cls, BaseModel):
                raise TypeError(
                    f"Model '{cls.__name__}' must inherit from BaseModel"
                )

            if name in self._registry:
                raise ValueError(
                    f"Duplicate model registration: '{name}'"
                )

            self._registry[name] = cls
            cls.model_type = name  # optional metadata
            return cls

        return decorator

    def get(self, name: str) -> Type[BaseModel]:
        try:
            return self._registry[name]
        except KeyError as e:
            raise ValueError(
                f"❌ Unknown model type: '{name}'. "
                f"Available models: {self.available()}"
            ) from e

    def available(self) -> List[str]:
        return sorted(self._registry.keys())


# ------------------------------------------------------------------
# Singleton registry used across the app
# ------------------------------------------------------------------

MODEL_REGISTRY = ModelRegistry()
register_model = MODEL_REGISTRY.register


# ------------------------------------------------------------------
# Public helpers
# ------------------------------------------------------------------

def get_model_class(name: str) -> Type[BaseModel]:
    """
    Return a registered model class.

    Assumes `src.models` has already been imported somewhere
    (e.g. via bootstrap).
    """
    return MODEL_REGISTRY.get(name)


def load_model(model_cfg, llm_cfg=None, meta_cfg=None):
    """
    Instantiate and optionally load a model from disk.
    """
    model_cls = get_model_class(model_cfg.model_type)

    model = model_cls.from_config(
        model_cfg=model_cfg,
        llm_cfg=llm_cfg,
        meta_cfg=meta_cfg,
    )

    model_dir = getattr(model_cfg, "model_dir", None)
    if model_dir:
        model.load(model_dir)

    return model

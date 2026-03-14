import importlib
from typing import Callable, Dict, List


STAGE_MODULE_MAP: Dict[str, str] = {
    "derive_stage": "src.stages.derive",
    "fallacies_binary": "src.stages.eval_fallacies",
    "bayes_generate": "src.stages.bayes",
    "bayes_compute": "src.stages.bayes",
    "hungarian_generate": "src.stages.hungarian_matching",
    "hungarian_compute": "src.stages.hungarian_matching",
    "normalize_text": "src.stages.text_normalize",
    "therefore": "src.stages.therefore",
    "image_generation": "src.stages.image_generation",
    "clip_embeddings": "src.stages.clip_embedder",
    "clip_aspect_similarity": "src.stages.clip_aspect_similarity",
    "aspect_detection": "src.stages.aspect_detection",
    "image_description": "src.stages.image_description",
    "sbert_similarity": "src.stages.sbert_similarity",
    "llm_enrichment": "src.stages.llm",
}

class StageRegistry:
    """
    Registry for pipeline stage functions or classes.
    """

    def __init__(self):
        self._registry: Dict[str, Callable] = {}

    def register(self, name: str):
        def decorator(func: Callable):
            if name in self._registry:
                raise ValueError(f"Duplicate stage registration: '{name}'")
            self._registry[name] = func
            return func
        return decorator

    def get(self, name: str) -> Callable:
        if name not in self._registry:
            module_path = STAGE_MODULE_MAP.get(name)
            if module_path:
                importlib.import_module(module_path)

        try:
            return self._registry[name]
        except KeyError as e:
            raise ValueError(
                f"❌ Unknown stage: '{name}'. "
                f"Available stages: {self.available()}"
            ) from e

    def available(self) -> List[str]:
        return sorted(set(self._registry.keys()) | set(STAGE_MODULE_MAP.keys()))

# Singleton
STAGE_REGISTRY = StageRegistry()
register_stage = STAGE_REGISTRY.register

def get_stage_fn(name: str) -> Callable:
    return STAGE_REGISTRY.get(name)

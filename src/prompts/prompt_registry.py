# src/prompts/prompt_registry.py

from typing import Dict, List
from src.prompts.prompts_base import PromptTemplate


class PromptRegistry:
    def __init__(self):
        self._registry: Dict[str, PromptTemplate] = {}

    def register(self, name: str):
        def decorator(factory):
            template = factory()  # 👈 call factory

            if not isinstance(template, PromptTemplate):
                raise TypeError(
                    f"Prompt '{name}' must return a PromptTemplate"
                )

            if name in self._registry:
                raise ValueError(f"Duplicate prompt: '{name}'")

            self._registry[name] = template
            return factory

        return decorator


    def get(self, name: str) -> PromptTemplate:
        try:
            return self._registry[name]
        except KeyError as e:
            raise ValueError(
                f"❌ Unknown prompt: '{name}'. "
                f"Available prompts: {self.available()}"
            ) from e

    def available(self) -> List[str]:
        return sorted(self._registry.keys())


# ------------------------------------------------------------------
# Singleton
# ------------------------------------------------------------------

PROMPT_REGISTRY = PromptRegistry()
register_prompt = PROMPT_REGISTRY.register


# ------------------------------------------------------------------
# Public helpers
# ------------------------------------------------------------------

def get_prompt(name: str) -> PromptTemplate:
    """
    Retrieve a registered prompt.

    Assumes `src.prompts` has already been imported.
    """
    return PROMPT_REGISTRY.get(name)


def list_prompts() -> List[str]:
    return PROMPT_REGISTRY.available()

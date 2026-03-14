# src/data_split_strategies/split_strategy_registry.py

from typing import Dict, Type, List

from src.data_split_strategies.split_strategy_base import SplitStrategy


class SplitStrategyRegistry:
    """
    Registry for dataset split strategies.

    Split strategies register themselves via
    @register_split_strategy("name") when their module is imported.
    """

    def __init__(self):
        self._registry: Dict[str, Type[SplitStrategy]] = {}

    def register(self, name: str):
        def decorator(cls: Type[SplitStrategy]):
            if not issubclass(cls, SplitStrategy):
                raise TypeError(
                    f"Split strategy '{cls.__name__}' must inherit from SplitStrategy"
                )

            if name in self._registry:
                raise ValueError(
                    f"Duplicate split strategy registration: '{name}'"
                )

            self._registry[name] = cls
            cls.strategy_name = name  # optional metadata
            return cls

        return decorator

    def get(self, name: str) -> Type[SplitStrategy]:
        try:
            return self._registry[name]
        except KeyError as e:
            raise ValueError(
                f"❌ Unknown split strategy: '{name}'. "
                f"Available strategies: {self.available()}"
            ) from e

    def available(self) -> List[str]:
        return sorted(self._registry.keys())


# ------------------------------------------------------------------
# Singleton
# ------------------------------------------------------------------

SPLIT_STRATEGY_REGISTRY = SplitStrategyRegistry()
register_split_strategy = SPLIT_STRATEGY_REGISTRY.register


# ------------------------------------------------------------------
# Public helpers
# ------------------------------------------------------------------

def create_split_strategy(name: str, **kwargs) -> SplitStrategy:
    """
    Instantiate a registered split strategy.

    Assumes `src.data_split_strategies` has already been imported.
    """
    strategy_cls = SPLIT_STRATEGY_REGISTRY.get(name)
    return strategy_cls(**kwargs)

# src/parsers/parser_registry.py

from typing import Dict, Type, List
from src.parsers.parser_base import BaseResponseParser


class ParserRegistry:
    """
    Central registry for response parsers.

    Parsers register themselves via @register_parser("name")
    when their module is imported.
    """

    def __init__(self):
        self._registry: Dict[str, Type[BaseResponseParser]] = {}

    def register(self, name: str):
        def decorator(cls: Type[BaseResponseParser]):
            if not issubclass(cls, BaseResponseParser):
                raise TypeError(
                    f"Parser '{cls.__name__}' must inherit from BaseResponseParser"
                )

            if name in self._registry:
                raise ValueError(f"Duplicate parser registration: '{name}'")

            self._registry[name] = cls
            cls.parser_type = name  # optional metadata
            return cls

        return decorator

    def get(self, name: str) -> type[BaseResponseParser]:
        try:
            return self._registry[name]
        except KeyError as e:
            raise ValueError(
                f"❌ Unknown parser: '{name}'. "
                f"Available parsers: {self.available()}"
            ) from e

    def available(self) -> List[str]:
        return sorted(self._registry.keys())


# ------------------------------------------------------------------
# Singleton registry
# ------------------------------------------------------------------

PARSER_REGISTRY = ParserRegistry()
register_parser = PARSER_REGISTRY.register


# ------------------------------------------------------------------
# Public helpers
# ------------------------------------------------------------------

def get_parser(name: str) -> BaseResponseParser:
    """
    Instantiate and return a parser by name.

    Assumes `src.parsers` has already been imported.
    """
    parser_cls = PARSER_REGISTRY.get(name)
    parser = parser_cls()

    if not isinstance(parser, BaseResponseParser):
        raise TypeError(
            f"Parser '{name}' did not produce a BaseResponseParser instance"
        )

    return parser

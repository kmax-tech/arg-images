from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SplitConfig:
    strategy: str
    test_size: float
    dev_size: Optional[float] = None
    seed: int = 42

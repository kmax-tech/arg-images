# src/experiment/run_context.py

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunContext:
    exp_dir: Path
    run_type: str        # "train" | "eval" | "test"
    run_name: str

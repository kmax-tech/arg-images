import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class PipelineDataStore:
    """
    Stores intermediate pipeline outputs in a structured way.

    Structure:
        stages: {
            "stage_name": {
                "field_name": [value0, value1, value2, ...]
            }
        }

    Constraints:
        - All stored fields must be index-aligned with the dataset.
        - Values must be JSON-serializable (or convertible to string fallback).
    """

    stages: Dict[str, Dict[str, List[Any]]] = field(default_factory=dict)

    # ------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------
    def _ensure_stage(self, stage_name: str):
        if stage_name not in self.stages:
            self.stages[stage_name] = {}

    # ------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------
    def add_output(self, stage_name: str, field: str, values: List[Any]):
        self._ensure_stage(stage_name)
        if field in self.stages[stage_name]:
            raise ValueError(f"Pipeline output already exists: {stage_name}.{field}")
        self.stages[stage_name][field] = values

    def get(self, stage_name: str, field: str) -> Optional[List[Any]]:
        """Retrieve a stored field output."""
        return self.stages.get(stage_name, {}).get(field)

    def is_empty(self) -> bool:
        return all(not fields for fields in self.stages.values())

    # ------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------
    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""
        return self.stages

    @classmethod
    def from_dict(cls, data: dict):
        """Reconstruct a PipelineDataStore from serialized dict."""
        return cls(stages=data)

    @classmethod
    def from_disk(cls, dir_path: Path):
        """Load from <dir>/pipeline_outputs.json."""
        file_path = dir_path / "pipeline_outputs.json"
        if not file_path.exists():
            raise FileNotFoundError(f"No pipeline output found at: {file_path}")

        data = json.loads(file_path.read_text(encoding="utf-8"))
        return cls(stages=data)

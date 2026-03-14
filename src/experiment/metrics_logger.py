# src/experiment/metrics_logger.py
import json
from datetime import datetime
from pathlib import Path

from src.utils.serialization import save_json


class MetricsLogger:
    def __init__(self, metrics_dir: Path):
        self.dir = metrics_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def log(self, name: str, step: int, value):
        f = self.dir / f"{name}.jsonl"
        entry = {
            "step": step,
            "value": value,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        f.open("a", encoding="utf-8").write(json.dumps(entry) + "\n")

    def save_stage_metrics(self, stage_name: str, metrics: dict):
        save_json(metrics, self.dir / f"{stage_name}.json")

# src/utils/serialization.py
import json
import yaml
from pathlib import Path
from typing import Any
import numpy as np
from dataclasses import is_dataclass, asdict


def _to_jsonable(obj: Any):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)

    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))

    return obj


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _to_jsonable(obj)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_yaml(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)



def load_jsonl(path: Path) -> list:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]

def load_yaml(path: Path) -> Any:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def normalize_config(cfg: Any) -> Any:
    """Normalize a config object (dataclass, dict, or None) for JSON serialization."""
    if cfg is None:
        return None

    if is_dataclass(cfg) and not isinstance(cfg, type):
        cfg = asdict(cfg)

    if isinstance(cfg, dict):
        normalized = {}
        for k, v in cfg.items():
            if isinstance(v, Path):
                normalized[k] = str(v)
            elif is_dataclass(v) and not isinstance(v, type):
                normalized[k] = asdict(v)
            else:
                normalized[k] = v
        return normalized

    return cfg

from pathlib import Path
import json
from typing import Dict
from src.data_split_strategies.split_strategy_registry import create_split_strategy
from warnings import warn


class SplitManager:
    def __init__(self, split_dir: Path):
        self.split_dir = split_dir
        self.split_dir.mkdir(parents=True, exist_ok=True)

    def load(self, split_id: str, dataset=None) -> Dict:
        path = self.split_dir / f"{split_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Split not found: {path}")

        split = json.loads(path.read_text())

        # If no dataset provided, return raw split
        if dataset is None:
            return split

        # Build ID → index map
        id2idx = {id_: i for i, id_ in enumerate(dataset.ids)}

        resolved = {}

        for key in ("train", "dev", "test"):
            ids_key = f"{key}_ids"
            idx_key = f"{key}_idx"

            if ids_key in split:
                resolved[idx_key] = [
                    id2idx[id_] for id_ in split[ids_key] if id_ in id2idx
                ]
            else:
                resolved[idx_key] = split.get(idx_key, [])

        missing = set(split[ids_key]) - set(id2idx)
        if missing:
            warn(f"{len(missing)} IDs from split '{split_id}' not found in dataset")

        return resolved

    def create_and_save(self, split_id: str, strategy_name: str, dataset, **kwargs):
        strategy = create_split_strategy(strategy_name, **kwargs)
        split = strategy.apply(dataset)

        payload = {
            "split_id": split_id,
            "strategy": strategy_name,
            "params": kwargs,
            **split,
        }

        path = self.split_dir / f"{split_id}.json"
        if path.exists():
            raise FileExistsError(f"Split already exists: {path}")

        path.write_text(json.dumps(payload, indent=2))
        return payload

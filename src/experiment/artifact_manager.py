# src/experiment/artifact_manager.py
import json
from pathlib import Path
from src.utils.serialization import save_json

class ArtifactManager:
    def __init__(self, artifacts_dir: Path):
        self.dir = artifacts_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def save_stage_artifacts(self, stage_name: str, artifacts: dict):
        stage_dir = self.dir / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)

        for key, val in artifacts.items():
            if key == "pipeline_data":
                continue

            safe_key = key.replace(".", "_")
            if self._is_numpy_array(val):
                import numpy as np
                out_path = stage_dir / f"{safe_key}.npy"
                np.save(out_path, val)
                continue

            out_path = stage_dir / f"{safe_key}.json"

            try:
                save_json(val, out_path)
            except TypeError:
                (stage_dir / f"{safe_key}.txt").write_text(str(val), encoding="utf-8")
        return stage_dir

    def load_stage_artifacts(self, stage_name: str):
        stage_dir = self.dir / stage_name
        if not stage_dir.exists():
            return {}

        data = {}
        for file in stage_dir.glob("*.json"):
            key = file.stem.replace("_", ".")
            data[key] = json.loads(file.read_text(encoding="utf-8"))
        for file in stage_dir.glob("*.npy"):
            import numpy as np
            key = file.stem.replace("_", ".")
            data[key] = np.load(file)
        return data

    @staticmethod
    def _is_numpy_array(val) -> bool:
        try:
            import numpy as np
            return isinstance(val, np.ndarray)
        except Exception:
            return False

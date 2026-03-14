from pathlib import Path
import yaml
import json
from typing import Iterable, List


class InvalidConfigError(Exception):
    pass



def load_and_validate_config(yaml_path: Path) -> dict:
    """
    Phase 1 loader:
    - Load full YAML
    - Perform minimal structural validation
    - Return authoritative config
    """
    with yaml_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise InvalidConfigError(f"{yaml_path}: top-level YAML must be a mapping")

    # Minimal checks (only what would break downstream)
    if not config.get("model", {}).get("model_name"):
        raise InvalidConfigError(f"{yaml_path}: model.model_name missing")

    data_cfg = config.get("data", {})
    if not data_cfg.get("data_name"):
        raise InvalidConfigError(f"{yaml_path}: data.data_name missing")
    if not data_cfg.get("dataset_path"):
        raise InvalidConfigError(f"{yaml_path}: data.dataset_path missing")

    return config




# --------------------------------------------------
# Directory walker (GENERIC)
# --------------------------------------------------

def scan_dirs_for_configs(
    dirs: Iterable[str],
    *,
    config_filenames: Iterable[str] = (
        "config_used.yaml",
        "config_used.yml",
        "model_config.yaml",
        "model_config.yml",
    ),
    status_filename: str = "pipeline_status.json",
    allowed_statuses: Iterable[str] = ("success",),
    fail_fast: bool = False,
) -> List[dict]:
    """
    Phase 1:
    - Discover experiment configs
    - Verify pipeline success
    - Load full YAML configs
    - Return run directory + config
    """
    results: List[dict] = []
    config_filenames = set(config_filenames)
    allowed_statuses_set = {str(s) for s in allowed_statuses}

    def walk(dir_path: Path):
        if dir_path.name == "mlruns":
            return

        matches = [
            dir_path / name
            for name in config_filenames
            if (dir_path / name).is_file()
        ]

        # Enforce invariant: at most one config per directory
        if len(matches) > 1:
            raise ValueError(
                f"Multiple config files found in {dir_path}: "
                f"{[p.name for p in matches]}"
            )

        # Config found → validate + stop descending
        if len(matches) == 1:
            cfg_path = matches[0]
            status_path = dir_path / status_filename

            if not status_path.is_file():
                print(f"[WARN] Skipping {cfg_path}: status file missing")
                return

            try:
                with status_path.open("r", encoding="utf-8") as f:
                    status_data = json.load(f)
            except Exception as e:
                print(f"[WARN] Skipping {cfg_path}: {e}")
                return

            status_value = str(status_data.get("status"))
            if status_value not in allowed_statuses_set:
                print(
                    f"[WARN] Skipping {cfg_path}: "
                    f"pipeline status = {status_value}"
                )
                return

            try:
                config = load_and_validate_config(cfg_path)
            except InvalidConfigError as e:
                if fail_fast:
                    raise
                print(f"[WARN] Invalid config {cfg_path}: {e}")
                return

            results.append(
                {
                    "run_dir": dir_path.resolve(),
                    "config_path": cfg_path.resolve(),
                    "config": config,
                }
            )

            print(f"[INFO] Loaded {cfg_path}")
            return

        # No config here → recurse
        for child in dir_path.iterdir():
            if child.is_dir() and child.name != "mlruns":
                walk(child)

    for root in dirs:
        root_path = Path(root)
        if root_path.is_dir():
            walk(root_path)

    return results

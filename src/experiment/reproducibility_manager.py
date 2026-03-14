# src/experiment/reproducibility_manager.py
from src.config.config_classes import AppConfig
from dataclasses import is_dataclass, asdict
from pathlib import Path
from src.utils.serialization import save_json, save_yaml
import sys


class ReproducibilityManager:
    """
    Persists static experiment reproducibility artifacts.

    Called once at pipeline start (not per-stage).

    - config_used.yaml:
        Canonical, fully composed declarative configuration
        (after Hydra composition, defaults, and overrides),
        with runtime-resolved fields stripped.

    - environment.json:
        Execution environment metadata.
    """

    def __init__(self, exp_dir: Path):
        self.exp_dir = exp_dir

    # -------------------------------------------------
    def _config_to_repro_dict(self, cfg: AppConfig) -> dict:
        """Convert AppConfig to a reproducibility-safe dict."""
        cfg_dict = asdict(cfg)

        # ----------------------------------
        # Strip runtime-resolved stage fields
        # ----------------------------------
        stages = cfg_dict.get("pipeline", {}).get("stages", [])
        for stage in stages:
            stage.pop("model_cfg", None)
            stage.pop("llm_cfg", None)

        # ----------------------------------
        # Strip data-enriched runtime fields
        # ----------------------------------
        data = cfg_dict.get("data", {})
        data.pop("argument_label2id", None)
        data.pop("component_label2id", None)

        return cfg_dict

    # -------------------------------------------------
    def save_config_snapshot(self, cfg: AppConfig):
        """Save static reproducibility artifacts (config + environment). Call once."""
        if not is_dataclass(cfg):
            raise ValueError("Config must be a dataclass AppConfig instance.")

        cfg_dict = self._config_to_repro_dict(cfg)
        save_yaml(cfg_dict, self.exp_dir / "config_used.yaml")

        env = {
            "python_version": sys.version,
        }
        save_json(env, self.exp_dir / "environment.json")

import json
import os
import random
import uuid
from datetime import datetime

import numpy as np

from src.config.config_classes import AppConfig
import settings as s

try:
    import torch
except ImportError:
    torch = None


def configure_paths(cfg: AppConfig):
    """
    Ensures project_root, output_dir, and data split paths
    are fully resolved before anything uses them.
    """

    project_root = s.PROJECT_ROOT

    if not cfg.output_dir:
        cfg.output_dir = str(project_root / "outputs")

    return cfg


def add_metadata(cfg: AppConfig):
    """
    Adds timestamp + UUID to cfg.meta.
    Does NOT handle run_name — that is done separately.
    """

    cfg.meta.timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    cfg.meta.run_id = str(uuid.uuid4())



def add_run_name(cfg: AppConfig):
    if not cfg.meta.run_name:
        cfg.meta.run_name = f"{cfg.meta.experiment_name}_{cfg.meta.timestamp}_{cfg.meta.run_id}"

def make_run_context(cfg: AppConfig, run_type: str, group: str = "default"):
    from src.experiment.run_context import RunContext
    from pathlib import Path
    
    # Ensure paths are configured
    configure_paths(cfg)
    
    # Construct experiment directory
    # Structure: output_dir / group / run_name
    exp_dir = Path(cfg.output_dir) / group / cfg.meta.run_name
    
    return RunContext(
        exp_dir=exp_dir,
        run_type=run_type,
        run_name=cfg.meta.run_name
    )


def save_run_metadata(cfg: AppConfig, ctx) -> None:
    """Save runtime metadata (run_id, timestamp, model, etc.) to run_info.json."""
    meta = {
        "run_id": cfg.meta.run_id,
        "timestamp": cfg.meta.timestamp,
        "run_name": ctx.run_name,
        "run_type": ctx.run_type,
        "model_name": cfg.model.model_name if cfg.model else None,
        "data_loader": cfg.data.data_loader,
        "stage": cfg.stage,
    }
    path = ctx.exp_dir / "run_info.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved runtime metadata to {path}")


def set_global_seed(seed: int) -> int:
    """Set seed for Python, NumPy, and Torch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed
# src/utils/stage_utils.py
"""Shared boilerplate helpers for pipeline stages."""

from pathlib import Path
from typing import Dict, Any, Iterable


def resolve_output_dir(artifacts: dict, cfg, subdir: str = "") -> Path:
    """
    Resolve and create the output directory for a stage.

    Uses the injected _stage_dir from the runner if available,
    otherwise falls back to cfg.output_dir / subdir / run_id.
    """
    stage_dir = artifacts.get("_stage_dir")
    if stage_dir:
        out_dir = Path(stage_dir) / subdir if subdir else Path(stage_dir)
    else:
        parts = [cfg.output_dir]
        if subdir:
            parts.append(subdir)
        parts.append(cfg.meta.run_id)
        out_dir = Path(*parts)

    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_item_id(item: dict, index: int) -> str:
    """Extract a stable ID from a data item, with index fallback."""
    return (
        item.get("id")
        or item.get("argument_id")
        or item.get("_id")
        or item.get("uuid")
        or f"idx_{index}"
    )


def require_artifacts(
    artifacts: Dict[str, Any] | None,
    required_keys: Iterable[str],
    stage_name: str,
) -> Dict[str, Any]:
    """
    Ensure artifacts exist and contain required keys.
    Returns artifacts if valid, otherwise raises a clear error.
    """
    if artifacts is None:
        raise ValueError(
            f"Stage '{stage_name}' requires artifacts from previous stages"
        )
    missing = [k for k in required_keys if k not in artifacts]
    if missing:
        raise ValueError(
            f"Stage '{stage_name}' missing required artifact(s): {missing}"
        )
    return artifacts

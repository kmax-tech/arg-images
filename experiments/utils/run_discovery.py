from pathlib import Path
from typing import Iterable
from dataclasses import dataclass, field

from src.utils.serialization import load_json, load_yaml


@dataclass(frozen=True)
class RunSpec:
    run_root: str | Path
    experiment_name: str | None = None
    stage_model: str | None = None
    llm_task: str | None = None
    config_filename: str = "config_used.yaml"
    status_filename: str = "pipeline_status.json"
    allowed_statuses: tuple[str, ...] = field(default_factory=lambda: ("success",))


def find_runs(
    run_root: str | Path,
    *,
    experiment_name: str | None = None,
    stage_model: str | None = None,
    llm_task: str | None = None,
    config_filename: str = "config_used.yaml",
    status_filename: str = "pipeline_status.json",
    allowed_statuses: Iterable[str] = ("success",),
) -> list[Path]:
    """
    Discover runs under run_root with optional filters.

    By default, only runs with pipeline_status in allowed_statuses
    (default: {"success"}) are returned.
    """
    root = Path(run_root)
    allowed = {str(s) for s in allowed_statuses}
    out: list[tuple[str, Path]] = []  # (timestamp, run_dir)

    for cfg_path in root.rglob(config_filename):
        run_dir = cfg_path.parent
        status_path = run_dir / status_filename
        if not status_path.exists():
            continue

        status = load_json(status_path)
        status_value = str(status.get("status"))
        if status_value not in allowed:
            continue

        cfg = load_yaml(cfg_path)

        if experiment_name is not None:
            if cfg.get("meta", {}).get("experiment_name") != experiment_name:
                continue

        if stage_model is not None:
            stages = cfg.get("pipeline", {}).get("stages", [])
            first_stage_model = stages[0].get("model") if stages else None
            if first_stage_model != stage_model:
                continue

        if llm_task is not None:
            if cfg.get("llm", {}).get("task_name") != llm_task:
                continue

        timestamp = cfg.get("meta", {}).get("timestamp", "")
        out.append((timestamp, run_dir))

    # Sort by explicit meta.timestamp (YYYY-MM-DD_HH-MM-SS is lexicographically correct).
    # Falls back to empty string for runs without a timestamp field, placing them first.
    return [run_dir for _, run_dir in sorted(out, key=lambda t: t[0])]


def find_runs_for_spec(spec: RunSpec) -> list[Path]:
    return find_runs(
        run_root=spec.run_root,
        experiment_name=spec.experiment_name,
        stage_model=spec.stage_model,
        llm_task=spec.llm_task,
        config_filename=spec.config_filename,
        status_filename=spec.status_filename,
        allowed_statuses=spec.allowed_statuses,
    )


def resolve_latest_run(spec: RunSpec, *, context_label: str | None = None) -> Path:
    candidates = find_runs_for_spec(spec)
    if not candidates:
        raise FileNotFoundError(
            f"No runs found in {spec.run_root} for experiment={spec.experiment_name}"
        )
    if len(candidates) > 1:
        label = context_label or "run selection"
        print(
            f"[WARN] Multiple matching runs found for {label} "
            f"({len(candidates)} runs). Using latest: {candidates[-1]}"
        )
    return candidates[-1]

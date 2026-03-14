from pathlib import Path
from typing import Iterable, List, Optional, Union
from collections.abc import Iterable as IterableABC


def _as_set(
    value: Optional[Union[str, int, Iterable]],
) -> Optional[set]:
    """
    Normalize a filter value to a set.
    None        -> None
    scalar      -> {scalar}
    iterable    -> set(iterable)
    """
    if value is None:
        return None
    if isinstance(value, (str, int)):
        return {value}
    if isinstance(value, IterableABC):
        return set(value)
    return {value}


def filter_runs_for_spec(
    runs: Iterable[dict],
    *,
    dataset_name: str | Iterable[str] | None = None,
    experiment_dir: str | None = None,
    experiment_names: str | Iterable[str] | None = None,
    model_name: str | Iterable[str] | None = None,
    model_name_contains: str | None = None,
    run_group_contains: str | None = None,
    llm_task: str | Iterable[str] | None = None,
    llm_templates: str | Iterable[str] | None = None,
    prompt_nbr: int | Iterable[int] | None = None,
) -> List[dict]:
    out: List[dict] = []

    dataset_names = _as_set(dataset_name)
    experiment_names = _as_set(experiment_names)
    model_names = _as_set(model_name)
    llm_tasks = _as_set(llm_task)
    llm_templates = _as_set(llm_templates)
    prompt_nbrs = _as_set(prompt_nbr)

    exp_dir = Path(experiment_dir).resolve() if experiment_dir else None
    model_needle = model_name_contains.lower() if model_name_contains else None
    group_needle = run_group_contains.lower() if run_group_contains else None

    for r in runs:
        cfg = r["config"]
        meta = cfg.get("meta", {})
        model = cfg.get("model", {})
        llm = cfg.get("llm", {})
        data = cfg.get("data", {})

        if dataset_names is not None:
            if data.get("data_name") not in dataset_names:
                continue

        if experiment_names is not None:
            if meta.get("experiment_name") not in experiment_names:
                continue

        if model_names is not None:
            if model.get("model_name") not in model_names:
                continue

        if model_needle is not None:
            if model_needle not in str(model.get("model_name", "")).lower():
                continue

        if group_needle is not None:
            if group_needle not in str(meta.get("run_group", "")).lower():
                continue

        if prompt_nbrs is not None:
            if meta.get("prompt_nbr") not in prompt_nbrs:
                continue

        if llm_tasks is not None:
            if llm.get("task_name") not in llm_tasks:
                continue

        if llm_templates is not None:
            if llm.get("template") not in llm_templates:
                continue

        if exp_dir is not None:
            cfg_path = Path(r["config_path"]).resolve()
            try:
                cfg_path.relative_to(exp_dir)
            except ValueError:
                continue

        out.append(r)

    return out

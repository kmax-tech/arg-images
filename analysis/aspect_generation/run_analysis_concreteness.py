"""Concreteness analysis of hierarchical aspect trees.

Loops over all configured hierarchical LLM tasks (prompt templates).
Measures whether deeper tree nodes are more concrete using the
Brysbaert concreteness lexicon. Reports depth-concreteness correlation
and parent-to-child concreteness deltas, globally and per topic,
with a side-by-side comparison table at the end.

"""

from collections import defaultdict
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ConstantInputWarning

from experiments.utils.run_discovery import RunSpec, find_runs_for_spec
from analysis.aspect_generation.analysis_common import (
    find_predictions_file,
    map_predictions,
)
from analysis.aspect_generation import config as cfg
from data.concreteness.load_concreteness import load_concreteness_lexicon, get_concreteness_phrase
from src.utils.serialization import load_json, load_jsonl, save_json


def _as_float(value: Any) -> float:
    if isinstance(value, (tuple, list, np.ndarray)):
        if len(value) == 0:
            return float("nan")
        return _as_float(value[0])
    return float(value)


def extract_tree_nodes(
    node: Any, depth: int = 0, parent: str | None = None,
    out: list[tuple[str, int, str | None]] | None = None,
) -> list[tuple[str, int, str | None]]:
    if out is None:
        out = []

    if isinstance(node, dict):
        for k, v in node.items():
            out.append((k, depth, parent))
            extract_tree_nodes(v, depth + 1, k, out)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, str):
                out.append((item, depth, parent))
            else:
                extract_tree_nodes(item, depth, parent, out)
    return out


def analyze_tree_concreteness(
    tree: Any, lexicon: dict[str, float],
) -> tuple[float, dict[int, float], float | None] | None:
    nodes = extract_tree_nodes(tree)
    if not nodes:
        return None

    records = []
    for phrase, depth, parent in nodes:
        conc = get_concreteness_phrase(phrase, lexicon)
        if conc is None:
            continue
        records.append(
            {"phrase": phrase, "depth": depth, "parent": parent, "concreteness": conc}
        )

    if len(records) < 2:
        return None

    df = pd.DataFrame(records)
    if df["depth"].nunique() < 2 or df["concreteness"].nunique() < 2:
        corr = np.nan
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConstantInputWarning)
            corr, _ = spearmanr(df["depth"], df["concreteness"])
    level_means: dict[int, float] = {}
    for k, v in df.groupby("depth")["concreteness"].mean().items():
        if not isinstance(k, (int, float, np.integer, np.floating)):
            continue
        level_means[int(k)] = float(v)

    deltas = []
    for _, row in df.iterrows():
        if row["parent"] is None:
            continue
        parent_rows = df[df["phrase"] == row["parent"]]
        if len(parent_rows) == 0:
            continue
        parent_conc = parent_rows.iloc[0]["concreteness"]
        deltas.append(float(row["concreteness"] - parent_conc))

    mean_delta = float(np.mean(deltas)) if deltas else None
    return _as_float(corr), level_means, mean_delta


# -- Accumulator --

def _new_accum() -> dict:
    return {"trees": 0, "corrs": [], "deltas": []}


def _accumulate(acc: dict, tree: Any, lexicon: dict[str, float]) -> dict | None:
    acc["trees"] += 1
    res = analyze_tree_concreteness(tree, lexicon)
    if not res:
        return None
    corr, level_means, delta = res
    acc["corrs"].append(corr)
    if delta is not None:
        acc["deltas"].append(delta)
    return {
        "depth_concreteness_corr": corr,
        "level_means": level_means,
        "parent_child_delta": delta,
    }


def _summarize(acc: dict) -> dict:
    valid_corrs = [c for c in acc["corrs"] if c is not None and not np.isnan(c)]
    return {
        "arguments_with_tree": acc["trees"],
        "n_valid_corrs": len(valid_corrs),
        "n_valid_deltas": len(acc["deltas"]),
        "depth_concreteness_corr": float(np.mean(valid_corrs)) if valid_corrs else None,
        "parent_child_delta": float(np.mean(acc["deltas"])) if acc["deltas"] else None,
    }


# -- Main --

def analyze_run(run_dir: Path, canonical_rows: list[dict], lexicon: dict[str, float]) -> dict:
    preds = load_json(find_predictions_file(run_dir))
    mapped = map_predictions(preds, canonical_rows, arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE)

    global_acc = _new_accum()
    topic_accs: dict[str, dict] = defaultdict(_new_accum)
    per_argument: list[dict] = []

    for row in mapped:
        tree = row.get("tree")
        if not tree:
            continue

        topic = row.get("topic") or "unknown"
        record = _accumulate(global_acc, tree, lexicon)
        _accumulate(topic_accs[topic], tree, lexicon)

        entry = {"argument_id": row["argument_id"]}
        if record:
            entry.update(record)
        per_argument.append(entry)

    summary = {"run_dir": str(run_dir), **_summarize(global_acc)}

    per_topic = {}
    for topic in sorted(topic_accs):
        per_topic[topic] = _summarize(topic_accs[topic])

    return {"summary": summary, "per_topic": per_topic, "per_argument": per_argument}


def _print_summary(summary: dict, header: str | None = None) -> None:
    if header:
        print(header)
    print(f"Arguments with tree: {summary['arguments_with_tree']}")
    n_corrs = summary.get("n_valid_corrs", "?")
    n_deltas = summary.get("n_valid_deltas", "?")
    corr = summary["depth_concreteness_corr"]
    delta = summary["parent_child_delta"]
    print(f"Depth-concreteness corr: {corr:.3f} (n={n_corrs})" if corr is not None else f"Depth-concreteness corr: N/A (n={n_corrs})")
    print(f"Parent->child delta:     {delta:.3f} (n={n_deltas})" if delta is not None else f"Parent->child delta:     N/A (n={n_deltas})")


def _print_comparison(all_reports: dict[str, dict]) -> None:
    """Print a side-by-side comparison table across all templates."""
    if not all_reports:
        return

    print("\n" + "=" * 80)
    print("COMPARISON ACROSS TEMPLATES")
    print("=" * 80)

    task_names = list(all_reports.keys())
    col_w = max(len(t) for t in task_names) + 2
    col_w = max(col_w, 14)

    print(f"\n  {'metric':<24}", end="")
    for task in task_names:
        print(f"  {task:>{col_w}}", end="")
    print()
    print(f"  {'------':<24}", end="")
    for _ in task_names:
        print(f"  {'------':>{col_w}}", end="")
    print()

    # Row: arguments with tree
    print(f"  {'args_with_tree':<24}", end="")
    for task in task_names:
        val = all_reports[task]["summary"]["arguments_with_tree"]
        print(f"  {val:>{col_w}}", end="")
    print()

    # Row: n_valid_corrs
    print(f"  {'n_valid_corrs':<24}", end="")
    for task in task_names:
        val = all_reports[task]["summary"].get("n_valid_corrs", 0)
        print(f"  {val:>{col_w}}", end="")
    print()

    # Row: depth-concreteness correlation
    print(f"  {'depth_conc_corr':<24}", end="")
    for task in task_names:
        val = all_reports[task]["summary"]["depth_concreteness_corr"]
        if val is not None:
            print(f"  {val:>{col_w}.3f}", end="")
        else:
            print(f"  {'N/A':>{col_w}}", end="")
    print()

    # Row: n_valid_deltas
    print(f"  {'n_valid_deltas':<24}", end="")
    for task in task_names:
        val = all_reports[task]["summary"].get("n_valid_deltas", 0)
        print(f"  {val:>{col_w}}", end="")
    print()

    # Row: parent->child delta
    print(f"  {'parent_child_delta':<24}", end="")
    for task in task_names:
        val = all_reports[task]["summary"]["parent_child_delta"]
        if val is not None:
            print(f"  {val:>{col_w}.3f}", end="")
        else:
            print(f"  {'N/A':>{col_w}}", end="")
    print()


def main():
    canonical_rows = load_jsonl(cfg.CANONICAL_PATH)
    lexicon = load_concreteness_lexicon(str(cfg.CONCRETENESS_CSV))

    all_reports: dict[str, dict] = {}

    for llm_task in cfg.HIERARCHICAL_LLM_TASKS:
        run_spec = RunSpec(
            run_root=cfg.OUTPUT_ROOT,
            experiment_name=cfg.EXPERIMENT_NAME,
            stage_model=cfg.STAGE_MODEL,
            llm_task=llm_task,
        )
        run_dirs = find_runs_for_spec(run_spec)

        if not run_dirs:
            print(f"\n[SKIP] No runs found for llm_task={llm_task}")
            continue

        # Use the latest run for each task
        run_dir = run_dirs[-1]

        print(f"\n{'=' * 60}")
        print(f"Template: {llm_task}")
        print(f"Run dir:  {run_dir}")
        print("=" * 60)

        report = analyze_run(run_dir, canonical_rows, lexicon)
        report["llm_task"] = llm_task
        all_reports[llm_task] = report

        _print_summary(report["summary"])

        for topic, topic_summary in report["per_topic"].items():
            print(f"\n  --- {topic} ---")
            _print_summary(topic_summary)

    # Side-by-side comparison
    _print_comparison(all_reports)

    # Save combined report
    if cfg.SAVE_REPORT:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = cfg.OUTPUT_DIR / cfg.CONCRETENESS_REPORT_FILENAME
        save_json(all_reports, out_path)
        print(f"\nReport saved to {out_path}")


if __name__ == "__main__":
    main()

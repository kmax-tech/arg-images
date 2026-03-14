"""Hierarchical aspect generation analysis with oracle matching.

Loops over all configured hierarchical LLM tasks (prompt templates).
For each argument with a tree prediction, extracts candidate aspects
(leaves only or all nodes) and selects the best-k by semantic similarity
to the canonical aspects (k = number of canonical aspects, always 2).
Reports oracle recall and average similarity at multiple thresholds,
globally and per topic, with a side-by-side comparison table at the end.

"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from experiments.utils.run_discovery import RunSpec, find_runs_for_spec
from analysis.aspect_generation.analysis_common import (
    extract_tree_aspects,
    find_predictions_file,
    get_embedding_cache,
    map_predictions,
    similarity_matrix,
)
from analysis.aspect_generation import config as cfg
from src.utils.serialization import load_json, load_jsonl, save_json


def oracle_select(
    model: SentenceTransformer,
    canonical: list[str],
    candidates: list[str],
    k: int,
) -> list[str]:
    """Select the k candidates with highest semantic similarity to canonical aspects."""
    if not candidates or not canonical:
        return []
    sim = similarity_matrix(model, canonical, candidates)  # (n_canon, n_cand)
    best_per_cand = sim.max(axis=0)  # (n_cand,)
    idx = np.argsort(-best_per_cand)[:k]
    return [candidates[i] for i in idx]


# -- Accumulator --

def _new_accum() -> dict:
    return {
        "thresholds": {t: {"hits": 0} for t in cfg.SEMANTIC_THRESHOLDS},
        "canon": 0,
        "soft": 0.0, "soft_n": 0,
    }


def _accumulate(
    acc: dict,
    canonical: list[str],
    selected: list[str],
    model: SentenceTransformer,
) -> None:
    acc["canon"] += len(canonical)
    sim = similarity_matrix(model, canonical, selected)
    if sim.size > 0:
        best = sim.max(axis=1)
        acc["soft"] += float(best.sum())
        acc["soft_n"] += len(best)
        for t in cfg.SEMANTIC_THRESHOLDS:
            acc["thresholds"][t]["hits"] += int(np.sum(best >= t))


def _summarize(acc: dict) -> dict:
    avg_sim = acc["soft"] / acc["soft_n"] if acc["soft_n"] else 0.0
    summary: dict = {"oracle_avg_sim": round(avg_sim, 4), "thresholds": {}}

    for t in cfg.SEMANTIC_THRESHOLDS:
        recall = acc["thresholds"][t]["hits"] / acc["canon"] if acc["canon"] else 0.0
        summary["thresholds"][str(t)] = {"oracle_recall": round(recall, 4)}

    return summary


# -- Main analysis --

def analyze_run(
    run_dir: Path,
    canonical_rows: list[dict],
    embedder: SentenceTransformer,
    leaves_only: bool = True,
) -> dict:
    preds = load_json(find_predictions_file(run_dir))
    mapped = map_predictions(preds, canonical_rows, arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE)

    global_acc = _new_accum()
    topic_accs: dict[str, dict] = defaultdict(_new_accum)
    per_argument: list[dict] = []
    trees_found = 0

    for row in mapped:
        tree = row.get("tree")
        if not tree:
            continue
        trees_found += 1

        topic = row.get("topic") or "unknown"
        canonical = row["canonical"]

        candidates = extract_tree_aspects(tree, leaves_only=leaves_only)
        k = len(canonical)  # always 2 per the dataset
        selected = oracle_select(embedder, canonical, candidates, k)

        _accumulate(global_acc, canonical, selected, embedder)
        _accumulate(topic_accs[topic], canonical, selected, embedder)

        per_argument.append({
            "argument_id": row["argument_id"],
            "oracle_selected": selected,
            "n_candidates": len(candidates),
        })

    summary = {
        "run_dir": str(run_dir),
        "leaves_only": leaves_only,
        "arguments_with_tree": trees_found,
        **_summarize(global_acc),
    }

    per_topic = {}
    for topic in sorted(topic_accs):
        per_topic[topic] = _summarize(topic_accs[topic])

    return {"summary": summary, "per_topic": per_topic, "per_argument": per_argument}


def _print_summary(summary: dict, header: str | None = None) -> None:
    if header:
        print(header)
    if "arguments_with_tree" in summary:
        print("Arguments with tree:", summary["arguments_with_tree"])
    print(f"Oracle avg sim: {summary['oracle_avg_sim']:.3f}")

    print(f"\n  {'thresh':>6}  {'oracle_recall':>13}")
    print(f"  {'------':>6}  {'-------------':>13}")
    for t in cfg.SEMANTIC_THRESHOLDS:
        th = summary["thresholds"][str(t)]
        print(f"  {t:>6.2f}  {th['oracle_recall']:>13.3f}")


def _print_comparison(all_reports: dict[str, dict]) -> None:
    """Print a side-by-side comparison table across all templates."""
    if not all_reports:
        return

    print("\n" + "=" * 80)
    print("COMPARISON ACROSS TEMPLATES")
    print("=" * 80)

    task_names = list(all_reports.keys())
    col_w = max(len(t) for t in task_names) + 2
    col_w = max(col_w, 12)

    print(f"\n  {'metric':<20}", end="")
    for task in task_names:
        print(f"  {task:>{col_w}}", end="")
    print()
    print(f"  {'------':<20}", end="")
    for _ in task_names:
        print(f"  {'------':>{col_w}}", end="")
    print()

    # Row: oracle avg similarity
    print(f"  {'oracle_avg_sim':<20}", end="")
    for task in task_names:
        val = all_reports[task]["summary"]["oracle_avg_sim"]
        print(f"  {val:>{col_w}.3f}", end="")
    print()

    # Row: arguments with tree
    print(f"  {'args_with_tree':<20}", end="")
    for task in task_names:
        val = all_reports[task]["summary"]["arguments_with_tree"]
        print(f"  {val:>{col_w}}", end="")
    print()

    # Rows per threshold
    for t in cfg.SEMANTIC_THRESHOLDS:
        ts = str(t)
        print(f"  {'recall@' + ts:<20}", end="")
        for task in task_names:
            val = all_reports[task]["summary"]["thresholds"][ts]["oracle_recall"]
            print(f"  {val:>{col_w}.3f}", end="")
        print()


def main():
    canonical_rows = load_jsonl(cfg.CANONICAL_PATH)
    embedder = SentenceTransformer(cfg.SBERT_MODEL, local_files_only=cfg.EMBEDDINGS_LOCAL_ONLY)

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
        nodes_label = "leaves only" if cfg.HIERARCHICAL_LEAVES_ONLY else "all nodes"

        print(f"\n{'=' * 60}")
        print(f"Template: {llm_task}  ({nodes_label})")
        print(f"Run dir:  {run_dir}")
        print("=" * 60)

        report = analyze_run(
            run_dir, canonical_rows, embedder,
            leaves_only=cfg.HIERARCHICAL_LEAVES_ONLY,
        )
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
        out_path = cfg.OUTPUT_DIR / cfg.HIERARCHICAL_REPORT_FILENAME
        save_json(all_reports, out_path)
        print(f"\nReport saved to {out_path}")

    n = get_embedding_cache().flush()
    if n:
        print(f"\nFlushed {n} embedding cache shards.")


if __name__ == "__main__":
    main()

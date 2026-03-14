"""Analyze flat aspect generation quality against canonical aspects.

Loops over all configured flat LLM tasks (prompt templates), computes
recall, precision, F1, and recall@k at multiple semantic similarity
thresholds, and prints a side-by-side comparison table.

"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer

from experiments.utils.run_discovery import RunSpec, find_runs_for_spec
from analysis.aspect_generation.analysis_common import (
    find_predictions_file,
    get_embedding_cache,
    map_predictions,
    oracle_topk,
    select_topk_by_claim,
    similarity_matrix,
)
from analysis.aspect_generation import config as cfg
from src.utils.serialization import load_json, load_jsonl, save_json


def _new_accum() -> dict:
    return {
        "thresholds": {
            t: {"hits": 0, "prec_hits": 0} for t in cfg.SEMANTIC_THRESHOLDS
        },
        "canon": 0, "pred": 0,
        "soft": 0.0, "soft_n": 0,
        "topk": {
            k: {
                t: {"hits": 0, "oracle": 0, "oracle_matched": 0}
                for t in cfg.SEMANTIC_THRESHOLDS
            } | {"canon": 0}
            for k in cfg.TOP_K_VALUES
        },
    }


def _accumulate(acc: dict, row: dict, model: SentenceTransformer) -> None:
    canon = row["canonical"]
    pred = row["predicted"]
    claim = row["claim"]

    acc["canon"] += len(canon)
    acc["pred"] += len(pred)
    sim = similarity_matrix(model, canon, pred)

    if sim.size > 0:
        # Hungarian one-to-one assignment for Recall@τ (one pred → one canonical)
        n_canon = sim.shape[0]
        row_idx, col_idx = linear_sum_assignment(-sim)
        hungarian_scores = np.zeros(n_canon)
        hungarian_scores[row_idx] = sim[row_idx, col_idx]

        best_pred = sim.max(axis=0)
        acc["soft"] += float(hungarian_scores.sum())
        acc["soft_n"] += n_canon

        for t in cfg.SEMANTIC_THRESHOLDS:
            acc["thresholds"][t]["hits"] += int(np.sum(hungarian_scores >= t))
            acc["thresholds"][t]["prec_hits"] += int(np.sum(best_pred >= t))

    for k in cfg.TOP_K_VALUES:
        acc["topk"][k]["canon"] += len(canon)

        topk = select_topk_by_claim(model, claim, pred, k)
        sim_k = similarity_matrix(model, canon, topk)
        if sim_k.size > 0:
            n_canon_k = sim_k.shape[0]
            row_idx_k, col_idx_k = linear_sum_assignment(-sim_k)
            hung_k = np.zeros(n_canon_k)
            hung_k[row_idx_k] = sim_k[row_idx_k, col_idx_k]
            for t in cfg.SEMANTIC_THRESHOLDS:
                acc["topk"][k][t]["hits"] += int(np.sum(hung_k >= t))

        oracle = oracle_topk(sim, pred, k) if sim.size > 0 else []
        sim_o = similarity_matrix(model, canon, oracle)
        if sim_o.size > 0:
            best_o = sim_o.max(axis=1)
            for t in cfg.SEMANTIC_THRESHOLDS:
                acc["topk"][k][t]["oracle"] += int(np.sum(best_o >= t))

        if hungarian_sims:
            top_hungarian = hungarian_sims[:k]
            for t in cfg.SEMANTIC_THRESHOLDS:
                acc["topk"][k][t]["oracle_matched"] += int(
                    np.sum(np.asarray(top_hungarian) >= t)
                )


def _summarize(acc: dict) -> dict:
    avg_sim = acc["soft"] / acc["soft_n"] if acc["soft_n"] else 0.0

    summary: dict = {"avg_similarity": avg_sim, "thresholds": {}}

    for t in cfg.SEMANTIC_THRESHOLDS:
        th = acc["thresholds"][t]
        recall = th["hits"] / acc["canon"] if acc["canon"] else 0.0
        precision = th["prec_hits"] / acc["pred"] if acc["pred"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        t_summary: dict = {
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
        }

        for k in cfg.TOP_K_VALUES:
            canon_k = acc["topk"][k]["canon"]
            t_summary[f"recall_at_{k}"] = (
                round(acc["topk"][k][t]["hits"] / canon_k, 4) if canon_k else 0.0
            )
            t_summary[f"oracle_recall_at_{k}"] = (
                round(acc["topk"][k][t]["oracle"] / canon_k, 4) if canon_k else 0.0
            )
            t_summary[f"oracle_matched_recall_at_{k}"] = (
                round(acc["topk"][k][t]["oracle_matched"] / canon_k, 4)
                if canon_k else 0.0
            )

        summary["thresholds"][str(t)] = t_summary

    return summary


def analyze_run(run_dir: Path, canonical_rows: list[dict], model: SentenceTransformer) -> dict:
    preds = load_json(find_predictions_file(run_dir))
    mapped = map_predictions(preds, canonical_rows, arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE)

    global_acc = _new_accum()
    topic_accs: dict[str, dict] = defaultdict(_new_accum)

    for row in mapped:
        _accumulate(global_acc, row, model)
        topic = row.get("topic") or "unknown"
        _accumulate(topic_accs[topic], row, model)

    summary = _summarize(global_acc)
    summary["run_dir"] = str(run_dir)
    summary["n_arguments"] = len(mapped)
    summary["n_canonical"] = global_acc["canon"]
    summary["n_predicted"] = global_acc["pred"]

    per_topic = {}
    for topic in sorted(topic_accs):
        per_topic[topic] = _summarize(topic_accs[topic])

    return {"summary": summary, "per_topic": per_topic}


def _print_summary(summary: dict, header: str | None = None) -> None:
    if header:
        print(header)

    print(f"Avg similarity: {summary['avg_similarity']:.3f}")

    topk_cols = (
        [f"R@{k}" for k in cfg.TOP_K_VALUES]
        + [f"oR@{k}" for k in cfg.TOP_K_VALUES]
        + [f"hoR@{k}" for k in cfg.TOP_K_VALUES]
    )
    print(f"\n  {'thresh':>6}  {'recall':>7}  {'prec':>7}  {'F1':>7}  ", end="")
    print("  ".join(f"{c:>5}" for c in topk_cols))
    print(f"  {'------':>6}  {'-------':>7}  {'-------':>7}  {'-------':>7}  ", end="")
    print("  ".join("-----" for _ in topk_cols))

    for t in cfg.SEMANTIC_THRESHOLDS:
        ts = str(t)
        th = summary["thresholds"][ts]
        print(f"  {t:>6.2f}  {th['recall']:>7.3f}  {th['precision']:>7.3f}  {th['f1']:>7.3f}  ", end="")
        vals = [th[f"recall_at_{k}"] for k in cfg.TOP_K_VALUES]
        vals += [th[f"oracle_recall_at_{k}"] for k in cfg.TOP_K_VALUES]
        vals += [th[f"oracle_matched_recall_at_{k}"] for k in cfg.TOP_K_VALUES]
        print("  ".join(f"{v:>5.3f}" for v in vals))


def _print_comparison(all_reports: dict[str, dict]) -> None:
    """Print a side-by-side comparison table across all templates."""
    if not all_reports:
        return

    print("\n" + "=" * 80)
    print("COMPARISON ACROSS TEMPLATES")
    print("=" * 80)

    # Header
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

    # Row: avg similarity
    print(f"  {'avg_similarity':<20}", end="")
    for task in task_names:
        val = all_reports[task]["summary"]["avg_similarity"]
        print(f"  {val:>{col_w}.3f}", end="")
    print()

    # Row: n_predicted (avg aspects per argument)
    print(f"  {'avg_aspects/arg':<20}", end="")
    for task in task_names:
        s = all_reports[task]["summary"]
        n_args = s["n_arguments"] or 1
        avg = s["n_predicted"] / n_args
        print(f"  {avg:>{col_w}.1f}", end="")
    print()

    # Rows per threshold
    for t in cfg.SEMANTIC_THRESHOLDS:
        ts = str(t)
        print(f"\n  threshold = {t}")

        for metric in ["recall", "precision", "f1"]:
            print(f"    {metric:<18}", end="")
            for task in task_names:
                val = all_reports[task]["summary"]["thresholds"][ts][metric]
                print(f"  {val:>{col_w}.3f}", end="")
            print()

        for k in cfg.TOP_K_VALUES:
            print(f"    {'recall@' + str(k):<18}", end="")
            for task in task_names:
                val = all_reports[task]["summary"]["thresholds"][ts].get(f"recall_at_{k}", 0)
                print(f"  {val:>{col_w}.3f}", end="")
            print()


def main():
    canonical_rows = load_jsonl(cfg.CANONICAL_PATH)
    embedder = SentenceTransformer(cfg.SBERT_MODEL, local_files_only=cfg.EMBEDDINGS_LOCAL_ONLY)

    all_reports: dict[str, dict] = {}

    for llm_task in cfg.FLAT_LLM_TASKS:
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

        report = analyze_run(run_dir, canonical_rows, embedder)
        report["llm_task"] = llm_task
        all_reports[llm_task] = report

        _print_summary(report["summary"])

        # for topic, topic_summary in report["per_topic"].items():
        #     print(f"\n  --- {topic} ---")
        #     _print_summary(topic_summary)

    # Side-by-side comparison
    _print_comparison(all_reports)

    # Save combined report
    if cfg.SAVE_REPORT:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = cfg.OUTPUT_DIR / cfg.FLAT_REPORT_FILENAME
        save_json(all_reports, out_path)
        print(f"\nReport saved to {out_path}")

    n = get_embedding_cache().flush()
    if n:
        print(f"\nFlushed {n} embedding cache shards.")


if __name__ == "__main__":
    main()

"""Compare aspects from flat vs hierarchical generation runs.

Loops over all configured (flat, hierarchical) template pairs.
For each argument present in both runs, this script:
1. Extracts the flat aspect list and the hierarchical aspects (leaves only or all nodes).
2. Computes a semantic similarity matrix (SBERT).
3. Uses Hungarian matching to find optimal 1-to-1 pairings.
4. Reports agreement rates at multiple thresholds.
5. Prints a side-by-side comparison table across all pairs.

When ``matched_only`` is enabled, surplus aspects on the longer side are
ignored -- only the min(n_flat, n_hier) matched pairs count.

"""

import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer

from experiments.utils.run_discovery import RunSpec, resolve_latest_run
from analysis.aspect_generation.analysis_common import (
    extract_tree_aspects,
    find_predictions_file,
    get_embedding_cache,
    map_predictions,
    similarity_matrix,
)
from analysis.aspect_generation import config as cfg
from src.utils.serialization import load_json, load_jsonl, save_json


def _load_aspects_by_id(run_dir: Path, canonical_rows: list[dict]) -> dict[str, list[str]]:
    preds = load_json(find_predictions_file(run_dir))
    mapped = map_predictions(preds, canonical_rows, arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE)
    by_id = {row["argument_id"]: row["predicted"] for row in mapped}
    if not by_id:
        warnings.warn(f"No argument IDs matched between predictions and canonical data in {run_dir}")
    return by_id


def _load_hier_aspects_by_id(
    run_dir: Path, canonical_rows: list[dict], *, leaves_only: bool = True,
) -> dict[str, list[str]]:
    preds = load_json(find_predictions_file(run_dir))
    mapped = map_predictions(preds, canonical_rows, arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE)
    out: dict[str, list[str]] = {}
    for row in mapped:
        tree = row.get("tree")
        if tree:
            out[row["argument_id"]] = extract_tree_aspects(tree, leaves_only=leaves_only)
        else:
            out[row["argument_id"]] = row["predicted"]
    if not out:
        warnings.warn(f"No argument IDs matched between predictions and canonical data in {run_dir}")
    return out


def compare_aspects(
    flat: list[str],
    hier: list[str],
    model: SentenceTransformer,
    thresholds: list[float],
    matched_only: bool,
) -> dict:
    n_flat, n_hier = len(flat), len(hier)

    if n_flat == 0 or n_hier == 0:
        return {
            "n_flat": n_flat,
            "n_hier": n_hier,
            "n_matched": 0,
            "avg_matched_sim": 0.0,
            "thresholds": {str(t): {"agreement": 0.0, "count": 0} for t in thresholds},
        }

    sim = similarity_matrix(model, flat, hier)

    # Hungarian matching (maximize similarity -> minimize cost)
    cost = 1.0 - sim
    row_idx, col_idx = linear_sum_assignment(cost)
    matched_sims = np.array([sim[r, c] for r, c in zip(row_idx, col_idx)])
    n_matched = len(matched_sims)

    threshold_results = {}
    for t in thresholds:
        agreed = int(np.sum(matched_sims >= t))
        if matched_only:
            total = n_matched
        else:
            total = max(n_flat, n_hier)
        threshold_results[str(t)] = {
            "agreement": agreed / total if total else 0.0,
            "count": agreed,
        }

    return {
        "n_flat": n_flat,
        "n_hier": n_hier,
        "n_matched": n_matched,
        "avg_matched_sim": float(matched_sims.mean()) if n_matched else 0.0,
        "thresholds": threshold_results,
    }


def analyze_pair(
    flat_dir: Path,
    hier_dir: Path,
    canonical_rows: list[dict],
    model: SentenceTransformer,
    thresholds: list[float],
    matched_only: bool,
    leaves_only: bool = True,
) -> dict:
    flat_by_id = _load_aspects_by_id(flat_dir, canonical_rows)
    hier_by_id = _load_hier_aspects_by_id(hier_dir, canonical_rows, leaves_only=leaves_only)

    common_ids = sorted(set(flat_by_id) & set(hier_by_id))
    if not common_ids:
        warnings.warn(
            f"No common argument IDs between flat ({len(flat_by_id)} ids) "
            f"and hierarchical ({len(hier_by_id)} ids) runs"
        )
        return {"summary": {"n_arguments": 0}, "per_argument": []}

    per_argument: list[dict] = []
    agg_matched_sims: list[float] = []
    agg_threshold_counts = {str(t): 0 for t in thresholds}
    agg_totals = {str(t): 0 for t in thresholds}

    for arg_id in common_ids:
        result = compare_aspects(
            flat_by_id[arg_id], hier_by_id[arg_id], model, thresholds, matched_only,
        )
        result["argument_id"] = arg_id
        per_argument.append(result)

        if result["n_matched"] > 0:
            agg_matched_sims.append(result["avg_matched_sim"])
        for t in thresholds:
            ts = str(t)
            agg_threshold_counts[ts] += result["thresholds"][ts]["count"]
            if matched_only:
                agg_totals[ts] += result["n_matched"]
            else:
                agg_totals[ts] += max(result["n_flat"], result["n_hier"])

    summary_thresholds = {}
    for t in thresholds:
        ts = str(t)
        total = agg_totals[ts]
        summary_thresholds[ts] = {
            "agreement": agg_threshold_counts[ts] / total if total else 0.0,
            "count": agg_threshold_counts[ts],
            "total": total,
        }

    summary = {
        "flat_run": str(flat_dir),
        "hier_run": str(hier_dir),
        "matched_only": matched_only,
        "hier_leaves_only": leaves_only,
        "n_arguments": len(common_ids),
        "avg_matched_similarity": float(np.mean(agg_matched_sims)) if agg_matched_sims else 0.0,
        "thresholds": summary_thresholds,
    }
    return {"summary": summary, "per_argument": per_argument}


def print_aspect_count_stats(
    flat_by_id: dict[str, list[str]],
    hier_by_id: dict[str, list[str]],
    canonical_rows: list[dict],
) -> None:
    """Print per-topic aspect count statistics for flat and hierarchical runs."""
    topic_of = {r["argument_id"]: r.get("topic", "unknown") for r in canonical_rows}
    common_ids = sorted(set(flat_by_id) & set(hier_by_id))

    flat_by_topic: dict[str, list[int]] = defaultdict(list)
    hier_by_topic: dict[str, list[int]] = defaultdict(list)

    for arg_id in common_ids:
        topic = topic_of.get(arg_id, "unknown")
        flat_by_topic[topic].append(len(flat_by_id[arg_id]))
        hier_by_topic[topic].append(len(hier_by_id[arg_id]))

    print("\n--- Aspect counts per topic ---")
    print(f"{'Topic':<40} {'N':>4}  {'Flat (mean+/-std)':>16}  {'Hier (mean+/-std)':>16}")
    print("-" * 82)
    for topic in sorted(flat_by_topic):
        fc = np.array(flat_by_topic[topic])
        hc = np.array(hier_by_topic[topic])
        print(
            f"{topic:<40} {len(fc):>4}  "
            f"{fc.mean():>6.1f} +/- {fc.std():>4.1f}    "
            f"{hc.mean():>6.1f} +/- {hc.std():>4.1f}"
        )

    # Overall
    all_flat = np.array([n for counts in flat_by_topic.values() for n in counts])
    all_hier = np.array([n for counts in hier_by_topic.values() for n in counts])
    print("-" * 82)
    print(
        f"{'ALL':<40} {len(all_flat):>4}  "
        f"{all_flat.mean():>6.1f} +/- {all_flat.std():>4.1f}    "
        f"{all_hier.mean():>6.1f} +/- {all_hier.std():>4.1f}"
    )


def _print_pair_summary(s: dict) -> None:
    print(f"Flat run:  {s['flat_run']}")
    print(f"Hier run:  {s['hier_run']}")
    print(f"Arguments: {s['n_arguments']}")
    print(f"Matched only: {s['matched_only']}")
    print(f"Hier nodes:   {'leaves only' if s['hier_leaves_only'] else 'all nodes'}")
    print(f"Avg matched similarity: {s['avg_matched_similarity']:.3f}")
    print()
    for t in cfg.COMPARISON_THRESHOLDS:
        ts = str(t)
        th = s["thresholds"][ts]
        print(f"  threshold {t}: agreement {th['agreement']:.3f}  ({th['count']}/{th['total']})")


def _print_comparison(all_reports: dict[str, dict]) -> None:
    """Print a side-by-side comparison table across all pairs."""
    if not all_reports:
        return

    print("\n" + "=" * 80)
    print("COMPARISON ACROSS PAIRS")
    print("=" * 80)

    pair_labels = list(all_reports.keys())
    col_w = max(len(label) for label in pair_labels) + 2
    col_w = max(col_w, 14)

    print(f"\n  {'metric':<22}", end="")
    for label in pair_labels:
        print(f"  {label:>{col_w}}", end="")
    print()
    print(f"  {'------':<22}", end="")
    for _ in pair_labels:
        print(f"  {'------':>{col_w}}", end="")
    print()

    # Row: avg matched similarity
    print(f"  {'avg_matched_sim':<22}", end="")
    for label in pair_labels:
        val = all_reports[label]["summary"]["avg_matched_similarity"]
        print(f"  {val:>{col_w}.3f}", end="")
    print()

    # Row: n_arguments
    print(f"  {'n_arguments':<22}", end="")
    for label in pair_labels:
        val = all_reports[label]["summary"]["n_arguments"]
        print(f"  {val:>{col_w}}", end="")
    print()

    # Rows per threshold
    for t in cfg.COMPARISON_THRESHOLDS:
        ts = str(t)
        print(f"  {'agreement@' + ts:<22}", end="")
        for label in pair_labels:
            val = all_reports[label]["summary"]["thresholds"][ts]["agreement"]
            print(f"  {val:>{col_w}.3f}", end="")
        print()


def main():
    canonical_rows = load_jsonl(cfg.CANONICAL_PATH)
    embedder = SentenceTransformer(cfg.SBERT_MODEL, local_files_only=cfg.EMBEDDINGS_LOCAL_ONLY)

    all_reports: dict[str, dict] = {}

    for flat_task, hier_task in cfg.COMPARISON_PAIRS:
        pair_label = f"{flat_task} vs {hier_task}"

        flat_spec = RunSpec(
            run_root=cfg.OUTPUT_ROOT,
            experiment_name=cfg.EXPERIMENT_NAME,
            stage_model=cfg.STAGE_MODEL,
            llm_task=flat_task,
        )
        hier_spec = RunSpec(
            run_root=cfg.OUTPUT_ROOT,
            experiment_name=cfg.EXPERIMENT_NAME,
            stage_model=cfg.STAGE_MODEL,
            llm_task=hier_task,
        )

        try:
            flat_dir = resolve_latest_run(flat_spec, context_label=f"flat ({flat_task})")
            hier_dir = resolve_latest_run(hier_spec, context_label=f"hier ({hier_task})")
        except FileNotFoundError as e:
            print(f"\n[SKIP] {pair_label}: {e}")
            continue

        print(f"\n{'=' * 60}")
        print(f"Pair: {pair_label}")
        print("=" * 60)

        flat_by_id = _load_aspects_by_id(flat_dir, canonical_rows)
        hier_by_id = _load_hier_aspects_by_id(
            hier_dir, canonical_rows, leaves_only=cfg.HIER_LEAVES_ONLY,
        )
        print_aspect_count_stats(flat_by_id, hier_by_id, canonical_rows)

        report = analyze_pair(
            flat_dir, hier_dir, canonical_rows, embedder,
            thresholds=cfg.COMPARISON_THRESHOLDS,
            matched_only=cfg.MATCHED_ONLY,
            leaves_only=cfg.HIER_LEAVES_ONLY,
        )
        report["pair"] = pair_label
        all_reports[pair_label] = report

        print()
        _print_pair_summary(report["summary"])

    # Side-by-side comparison
    _print_comparison(all_reports)

    # Save combined report
    if cfg.SAVE_REPORT:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = cfg.OUTPUT_DIR / cfg.COMPARISON_REPORT_FILENAME
        save_json(all_reports, out_path)
        print(f"\nReport saved to {out_path}")

    n = get_embedding_cache().flush()
    if n:
        print(f"\nFlushed {n} embedding cache shards.")


if __name__ == "__main__":
    main()

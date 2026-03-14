"""Inspect Hungarian-matched aspect pairs between flat and hierarchical runs.

Loops over all configured (flat, hierarchical) template pairs.
For each argument, shows the optimal 1-to-1 pairing of flat <-> hierarchical
aspects with similarity scores, plus any unmatched surplus aspects.

Output is both printed (for quick manual inspection) and saved as JSON
(for downstream analysis or filtering).

"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer

from analysis.aspect_generation import config as cfg
from analysis.aspect_generation.analysis_common import (
    extract_tree_aspects,
    find_predictions_file,
    get_embedding_cache,
    map_predictions,
    similarity_matrix,
)
from experiments.utils.run_discovery import RunSpec, resolve_latest_run
from src.utils.serialization import load_json, load_jsonl, save_json


# -- Config --

# Similarity threshold for "good match" highlighting
SIM_THRESHOLD = 0.55

# How many examples to print per category (set None for all)
MAX_PRINT_EXAMPLES = None

# Sort order for printed arguments: "sim_asc" (worst first) or "sim_desc"
SORT_ORDER = "sim_asc"

# Output
REPORT_FILENAME = "hungarian_pairs_inspection.json"


# -- Core --

def build_matched_pairs(
    flat: list[str],
    hier: list[str],
    model: SentenceTransformer,
) -> dict:
    """Compute Hungarian matching and return detailed pair info."""
    n_flat, n_hier = len(flat), len(hier)

    if n_flat == 0 or n_hier == 0:
        return {
            "pairs": [],
            "unmatched_flat": flat,
            "unmatched_hier": hier,
            "avg_sim": 0.0,
        }

    sim = similarity_matrix(model, flat, hier)
    cost = 1.0 - sim
    row_idx, col_idx = linear_sum_assignment(cost)

    pairs = []
    matched_flat_idx = set()
    matched_hier_idx = set()
    for r, c in zip(row_idx, col_idx):
        pairs.append({
            "flat_aspect": flat[r],
            "hier_aspect": hier[c],
            "similarity": round(float(sim[r, c]), 4),
        })
        matched_flat_idx.add(r)
        matched_hier_idx.add(c)

    # Sort pairs by similarity descending
    pairs.sort(key=lambda p: p["similarity"], reverse=True)

    unmatched_flat = [flat[i] for i in range(n_flat) if i not in matched_flat_idx]
    unmatched_hier = [hier[i] for i in range(n_hier) if i not in matched_hier_idx]

    sims = [p["similarity"] for p in pairs]
    avg_sim = float(np.mean(sims)) if sims else 0.0

    return {
        "pairs": pairs,
        "unmatched_flat": unmatched_flat,
        "unmatched_hier": unmatched_hier,
        "avg_sim": round(avg_sim, 4),
    }


def _load_flat_by_id(run_dir: Path, canonical_rows: list[dict]) -> dict[str, list[str]]:
    preds = load_json(find_predictions_file(run_dir))
    mapped = map_predictions(preds, canonical_rows, arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE)
    return {row["argument_id"]: row["predicted"] for row in mapped}


def _load_hier_by_id(
    run_dir: Path, canonical_rows: list[dict], *, leaves_only: bool,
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
    return out


def _print_argument(
    arg_id: str,
    canonical: dict,
    match_info: dict,
    threshold: float,
) -> None:
    """Pretty-print one argument's matched pairs."""
    topic = canonical.get("topic", "")
    claim = canonical.get("claim", "")
    pairs = match_info["pairs"]
    unmatched_flat = match_info["unmatched_flat"]
    unmatched_hier = match_info["unmatched_hier"]

    n_good = sum(1 for p in pairs if p["similarity"] >= threshold)
    n_bad = len(pairs) - n_good

    print(f"\n  Argument: {arg_id}")
    print(f"  Topic:    {topic}")
    print(f"  Claim:    {claim}")
    print(f"  Avg sim:  {match_info['avg_sim']:.3f}  "
          f"({n_good} good, {n_bad} weak at threshold {threshold})")

    if pairs:
        print(f"  {'Flat aspect':<40} {'Hier aspect':<40} {'Sim':>6}")
        print(f"  {'-'*40} {'-'*40} {'-'*6}")
        for p in pairs:
            marker = " " if p["similarity"] >= threshold else "!"
            print(f" {marker} {p['flat_aspect']:<40} {p['hier_aspect']:<40} "
                  f"{p['similarity']:>6.3f}")

    if unmatched_flat:
        print(f"  Unmatched flat ({len(unmatched_flat)}):")
        for a in unmatched_flat:
            print(f"    - {a}")
    if unmatched_hier:
        print(f"  Unmatched hier ({len(unmatched_hier)}):")
        for a in unmatched_hier:
            print(f"    + {a}")


def _analyze_pair(
    flat_task: str,
    hier_task: str,
    canonical_rows: list[dict],
    canonical_by_id: dict[str, dict],
    embedder: SentenceTransformer,
) -> dict | None:
    """Run inspection for a single (flat, hier) pair. Returns report dict or None."""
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
        print(f"\n[SKIP] {flat_task} vs {hier_task}: {e}")
        return None

    print(f"\nFlat run:  {flat_dir}")
    print(f"Hier run:  {hier_dir}")
    print(f"Leaves only: {cfg.HIER_LEAVES_ONLY}")

    flat_by_id = _load_flat_by_id(flat_dir, canonical_rows)
    hier_by_id = _load_hier_by_id(hier_dir, canonical_rows, leaves_only=cfg.HIER_LEAVES_ONLY)

    common_ids = sorted(set(flat_by_id) & set(hier_by_id))
    print(f"Common arguments: {len(common_ids)}")

    # Build all matched pairs
    all_results: list[dict] = []

    for arg_id in common_ids:
        match_info = build_matched_pairs(flat_by_id[arg_id], hier_by_id[arg_id], embedder)
        all_results.append({
            "argument_id": arg_id,
            "topic": canonical_by_id.get(arg_id, {}).get("topic", ""),
            "claim": canonical_by_id.get(arg_id, {}).get("claim", ""),
            "canonical_aspects": canonical_by_id.get(arg_id, {}).get("canonical_aspects", []),
            "flat_aspects": flat_by_id[arg_id],
            "hier_aspects": hier_by_id[arg_id],
            **match_info,
        })

    # Sort
    reverse = SORT_ORDER == "sim_desc"
    all_results.sort(key=lambda r: r["avg_sim"], reverse=reverse)

    # Summary statistics
    all_sims = [s for r in all_results for s in (p["similarity"] for p in r["pairs"])]
    n_total_pairs = len(all_sims)
    n_good = sum(1 for s in all_sims if s >= SIM_THRESHOLD)
    n_weak = n_total_pairs - n_good
    n_unmatched_flat = sum(len(r["unmatched_flat"]) for r in all_results)
    n_unmatched_hier = sum(len(r["unmatched_hier"]) for r in all_results)

    avg_sims = [r["avg_sim"] for r in all_results if r["pairs"]]

    print(f"\nArguments:       {len(all_results)}")
    print(f"Total pairs:     {n_total_pairs}")
    if n_total_pairs:
        print(f"  good (>={SIM_THRESHOLD}):  {n_good} ({n_good/n_total_pairs*100:.1f}%)")
        print(f"  weak (<{SIM_THRESHOLD}):   {n_weak} ({n_weak/n_total_pairs*100:.1f}%)")
    print(f"Unmatched flat:  {n_unmatched_flat}")
    print(f"Unmatched hier:  {n_unmatched_hier}")
    if avg_sims:
        print(f"Per-argument avg sim: mean={np.mean(avg_sims):.3f}, "
              f"std={np.std(avg_sims):.3f}, "
              f"min={np.min(avg_sims):.3f}, max={np.max(avg_sims):.3f}")

    # Similarity distribution
    if all_sims:
        bins = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
        counts, _ = np.histogram(all_sims, bins=bins)
        print("\nPair similarity distribution:")
        for i, c in enumerate(counts):
            lo, hi = bins[i], bins[i+1]
            bar = "#" * int(c / max(counts) * 30) if max(counts) > 0 else ""
            print(f"  [{lo:.1f}, {hi:.1f})  {c:>4}  {bar}")

    # Per-topic breakdown
    by_topic: dict[str, list[float]] = defaultdict(list)
    for r in all_results:
        by_topic[r["topic"]].append(r["avg_sim"])

    print(f"\n{'Topic':<45} {'N':>4} {'avg_sim':>8} {'std':>7}")
    print("-" * 70)
    for topic in sorted(by_topic):
        sims = np.array(by_topic[topic])
        print(f"  {topic:<43} {len(sims):>4} {sims.mean():>8.3f} {sims.std():>7.3f}")

    # Print individual arguments
    to_print = all_results
    if MAX_PRINT_EXAMPLES is not None:
        to_print = all_results[:MAX_PRINT_EXAMPLES]

    order_label = "worst first" if SORT_ORDER == "sim_asc" else "best first"
    print(f"\nMATCHED PAIRS ({len(to_print)} arguments, {order_label})")
    print("-" * 90)

    for r in to_print:
        _print_argument(r["argument_id"], r, r, SIM_THRESHOLD)

    if MAX_PRINT_EXAMPLES is not None and len(all_results) > MAX_PRINT_EXAMPLES:
        print(f"\n  ... ({len(all_results) - MAX_PRINT_EXAMPLES} more arguments, "
              f"see JSON output for full list)")

    return {
        "config": {
            "flat_task": flat_task,
            "hier_task": hier_task,
            "flat_run": str(flat_dir),
            "hier_run": str(hier_dir),
            "hier_leaves_only": cfg.HIER_LEAVES_ONLY,
            "sim_threshold": SIM_THRESHOLD,
            "sort_order": SORT_ORDER,
            "sbert_model": cfg.SBERT_MODEL,
        },
        "summary": {
            "n_arguments": len(all_results),
            "n_total_pairs": n_total_pairs,
            "n_good_pairs": n_good,
            "n_weak_pairs": n_weak,
            "n_unmatched_flat": n_unmatched_flat,
            "n_unmatched_hier": n_unmatched_hier,
            "avg_pair_sim": round(float(np.mean(all_sims)), 4) if all_sims else 0.0,
            "avg_argument_sim": round(float(np.mean(avg_sims)), 4) if avg_sims else 0.0,
        },
        "arguments": all_results,
    }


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

    for metric in ["avg_pair_sim", "avg_argument_sim", "n_arguments",
                    "n_total_pairs", "n_good_pairs", "n_weak_pairs"]:
        print(f"  {metric:<22}", end="")
        for label in pair_labels:
            val = all_reports[label]["summary"][metric]
            if isinstance(val, float):
                print(f"  {val:>{col_w}.3f}", end="")
            else:
                print(f"  {val:>{col_w}}", end="")
        print()


def main():
    canonical_rows = load_jsonl(cfg.CANONICAL_PATH)
    canonical_by_id = {r["argument_id"]: r for r in canonical_rows}
    embedder = SentenceTransformer(cfg.SBERT_MODEL, local_files_only=cfg.EMBEDDINGS_LOCAL_ONLY)

    all_reports: dict[str, dict] = {}

    for flat_task, hier_task in cfg.COMPARISON_PAIRS:
        pair_label = f"{flat_task} vs {hier_task}"

        print(f"\n{'=' * 90}")
        print(f"PAIR: {pair_label}")
        print(f"{'=' * 90}")

        report = _analyze_pair(
            flat_task, hier_task, canonical_rows, canonical_by_id, embedder,
        )
        if report is not None:
            all_reports[pair_label] = report

    # Side-by-side comparison
    _print_comparison(all_reports)

    # Save combined report
    if cfg.SAVE_REPORT:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = cfg.OUTPUT_DIR / REPORT_FILENAME
        save_json(all_reports, out_path)
        print(f"\nSaved inspection report: {out_path}")

    n = get_embedding_cache().flush()
    if n:
        print(f"Flushed {n} embedding cache shards.")


if __name__ == "__main__":
    main()

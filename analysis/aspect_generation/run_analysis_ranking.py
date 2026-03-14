"""Compare unranked vs SBERT-ranked vs LLM-ranked aspect lists.

For each (model, llm_task) combination, groups runs by prompt_nbr,
evaluates recall/precision/F1/recall@k for three ranking methods,
and aggregates across runs with mean +/- std.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer

from analysis.aspect_generation import config as cfg
from analysis.aspect_generation.analysis_common import (
    get_embedding_cache,
    similarity_matrix,
)
from experiments.utils.run_discovery import RunSpec, find_runs_for_spec
from src.utils.serialization import load_json, load_jsonl, load_yaml, save_json

RANKING_METHODS = ["unranked", "sbert_ranked", "llm_ranked"]


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------

def load_ranking_artifacts(run_dir: Path, llm_task: str) -> dict | None:
    """Load all 3 artifact files from a run directory. Returns None on missing."""
    gen_path = run_dir / "artifacts" / "aspect_generation_stage" / f"{llm_task}_predictions.json"
    sbert_path = run_dir / "artifacts" / "sbert_aspect_ranking" / "sbert_aspect_ranking_results.json"
    llm_path = run_dir / "artifacts" / "llm_aspect_ranking" / "aspect_ranking_predictions.json"

    if not gen_path.exists():
        print(f"  [SKIP] Missing generation artifact: {gen_path}")
        return None
    if not sbert_path.exists():
        print(f"  [SKIP] Missing SBERT ranking artifact: {sbert_path}")
        return None
    if not llm_path.exists():
        print(f"  [SKIP] Missing LLM ranking artifact: {llm_path}")
        return None

    return {
        "generation": load_json(gen_path),
        "sbert_ranking": load_json(sbert_path),
        "llm_ranking": load_json(llm_path),
    }


def _build_aspect_lists(artifacts: dict, canonical_by_id: dict,
                        arg_ids_to_exclude: frozenset[str] | set[str] = frozenset()) -> list[dict]:
    """Build per-argument rows with 3 ranked aspect lists + canonical.

    Only includes arguments that appear in ALL 3 artifacts (strict intersection)
    to ensure a fair comparison across ranking methods.
    """
    def _get_id(p):
        uid = p.get("id")
        if uid is None:
            import warnings
            warnings.warn("Artifact record missing 'id' field, falling back to 'argument_id'")
            uid = p.get("argument_id")
        return uid

    gen_by_id = {_get_id(p): p for p in artifacts["generation"]}
    sbert_by_id = {_get_id(p): p for p in artifacts["sbert_ranking"]}
    llm_by_id = {_get_id(p): p for p in artifacts["llm_ranking"]}

    # Strict intersection: argument must be in all 3 artifacts + canonical
    common_ids = (
        set(gen_by_id) & set(sbert_by_id) & set(llm_by_id) & set(canonical_by_id)
    ) - arg_ids_to_exclude

    rows = []
    for arg_id in sorted(common_ids):
        canon_row = canonical_by_id[arg_id]
        canonical = canon_row.get("canonical_aspects", [])
        if not canonical:
            continue

        gen = gen_by_id[arg_id]
        unranked = gen.get("prediction", {}).get("aspects", [])
        sbert_ranked = sbert_by_id[arg_id]["ranked_aspects"]
        llm_ranked = llm_by_id[arg_id].get("prediction", {}).get("ranked_aspects", [])

        rows.append({
            "argument_id": arg_id,
            "canonical": canonical,
            "unranked": unranked,
            "sbert_ranked": sbert_ranked,
            "llm_ranked": llm_ranked,
        })
    return rows


# ---------------------------------------------------------------------------
# Per-run evaluation
# ---------------------------------------------------------------------------

def _new_accum() -> dict:
    return {
        "thresholds": {
            t: {"hits": 0, "prec_hits": 0} for t in cfg.SEMANTIC_THRESHOLDS
        },
        "canon": 0,
        "pred": 0,
        "soft": 0.0,
        "soft_n": 0,
        "topk": {
            k: {t: {"hits": 0} for t in cfg.SEMANTIC_THRESHOLDS} | {"canon": 0}
            for k in cfg.TOP_K_VALUES
        },
    }


def _hungarian_pair_similarities(sim: np.ndarray) -> list[float]:
    if sim.size == 0:
        return []
    cost = 1.0 - sim
    row_idx, col_idx = linear_sum_assignment(cost)
    pair_sims = [float(sim[r, c]) for r, c in zip(row_idx, col_idx)]
    pair_sims.sort(reverse=True)
    return pair_sims


def _accumulate(acc: dict, canonical: list[str], ranked: list[str],
                model: SentenceTransformer) -> None:
    acc["canon"] += len(canonical)
    acc["pred"] += len(ranked)

    sim = similarity_matrix(model, canonical, ranked)

    if sim.size > 0:
        best_canon = sim.max(axis=1)
        best_pred = sim.max(axis=0)
        acc["soft"] += float(best_canon.sum())
        acc["soft_n"] += len(best_canon)

        for t in cfg.SEMANTIC_THRESHOLDS:
            acc["thresholds"][t]["hits"] += int(np.sum(best_canon >= t))
            acc["thresholds"][t]["prec_hits"] += int(np.sum(best_pred >= t))

    # recall@k: take first k from the ranked list (ranking order matters here)
    for k in cfg.TOP_K_VALUES:
        acc["topk"][k]["canon"] += len(canonical)
        topk = ranked[:k]
        sim_k = similarity_matrix(model, canonical, topk)
        if sim_k.size > 0:
            best = sim_k.max(axis=1)
            for t in cfg.SEMANTIC_THRESHOLDS:
                acc["topk"][k][t]["hits"] += int(np.sum(best >= t))


def _summarize(acc: dict) -> dict:
    avg_sim = acc["soft"] / acc["soft_n"] if acc["soft_n"] else 0.0
    summary: dict = {"avg_similarity": round(avg_sim, 4), "thresholds": {}}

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
        summary["thresholds"][str(t)] = t_summary

    return summary


def analyze_run(rows: list[dict], model: SentenceTransformer) -> dict:
    """Evaluate all 3 ranking methods for one run. Returns {method: summary}."""
    results = {}
    for method in RANKING_METHODS:
        acc = _new_accum()
        for row in rows:
            _accumulate(acc, row["canonical"], row[method], model)
        results[method] = _summarize(acc)
        results[method]["n_arguments"] = len(rows)
    return results


# ---------------------------------------------------------------------------
# Cross-run aggregation
# ---------------------------------------------------------------------------

def _collect_metric_values(run_summaries: list[dict]) -> dict:
    """Collect metric arrays from multiple run summaries for mean/std."""
    out: dict = {"avg_similarity": [s["avg_similarity"] for s in run_summaries]}
    for ts in run_summaries[0]["thresholds"]:
        out.setdefault(ts, {})
        metric_keys = list(run_summaries[0]["thresholds"][ts].keys())
        for mk in metric_keys:
            out[ts][mk] = [s["thresholds"][ts][mk] for s in run_summaries]
    return out


def _aggregate(run_summaries: list[dict]) -> dict:
    """Compute mean +/- std across runs."""
    vals = _collect_metric_values(run_summaries)
    agg: dict = {
        "n_runs": len(run_summaries),
        "avg_similarity": {
            "mean": round(float(np.mean(vals["avg_similarity"])), 4),
            "std": round(float(np.std(vals["avg_similarity"])), 4),
        },
        "thresholds": {},
    }
    for ts in [k for k in vals if k != "avg_similarity"]:
        agg["thresholds"][ts] = {}
        for mk, arr in vals[ts].items():
            agg["thresholds"][ts][mk] = {
                "mean": round(float(np.mean(arr)), 4),
                "std": round(float(np.std(arr)), 4),
            }
    return agg


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def _print_ranking_comparison(agg_by_method: dict[str, dict], llm_task: str) -> None:
    """Print comparison table: rows = metrics, columns = ranking methods."""
    methods = [m for m in RANKING_METHODS if m in agg_by_method]
    if not methods:
        return

    print(f"\n{'=' * 80}")
    print(f"  {llm_task}  (n_runs={agg_by_method[methods[0]]['n_runs']})")
    print("=" * 80)

    col_w = 18

    # Header
    print(f"\n  {'metric':<22}", end="")
    for m in methods:
        print(f"  {m:>{col_w}}", end="")
    print()
    print(f"  {'------':<22}", end="")
    for _ in methods:
        print(f"  {'------':>{col_w}}", end="")
    print()

    # avg_similarity
    print(f"  {'avg_similarity':<22}", end="")
    for m in methods:
        v = agg_by_method[m]["avg_similarity"]
        print(f"  {v['mean']:.3f} ± {v['std']:.3f}".rjust(col_w), end="")
    print()

    # per-threshold metrics
    for t in cfg.SEMANTIC_THRESHOLDS:
        ts = str(t)
        print(f"\n  threshold = {t}")

        for metric in ["recall", "precision", "f1"]:
            print(f"    {metric:<20}", end="")
            for m in methods:
                v = agg_by_method[m]["thresholds"][ts][metric]
                print(f"  {v['mean']:.3f} ± {v['std']:.3f}".rjust(col_w), end="")
            print()

        for k in cfg.TOP_K_VALUES:
            label = f"recall@{k}"
            print(f"    {label:<20}", end="")
            for m in methods:
                v = agg_by_method[m]["thresholds"][ts][f"recall_at_{k}"]
                print(f"  {v['mean']:.3f} ± {v['std']:.3f}".rjust(col_w), end="")
            print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    canonical_rows = load_jsonl(cfg.CANONICAL_PATH)
    canonical_by_id = {r["argument_id"]: r for r in canonical_rows}
    embedder = SentenceTransformer(cfg.SBERT_MODEL, local_files_only=cfg.EMBEDDINGS_LOCAL_ONLY)

    full_report: dict = {}

    for llm_task in cfg.RANKING_LLM_TASKS:
        print(f"\n{'#' * 60}")
        print(f"# LLM task: {llm_task}")
        print(f"{'#' * 60}")

        run_spec = RunSpec(
            run_root=cfg.OUTPUT_ROOT,
            experiment_name=cfg.EXPERIMENT_NAME,
            stage_model=cfg.STAGE_MODEL,
            llm_task=llm_task,
        )
        run_dirs = find_runs_for_spec(run_spec)
        if not run_dirs:
            print(f"  [SKIP] No runs found for llm_task={llm_task}")
            continue

        # Group runs by prompt_nbr, keep latest per prompt_nbr
        by_prompt_nbr: dict[int, Path] = {}
        for rd in run_dirs:
            run_cfg = load_yaml(rd / "config_used.yaml")
            pnbr = run_cfg.get("meta", {}).get("prompt_nbr", 1)
            by_prompt_nbr[pnbr] = rd  # latest wins (runs sorted by timestamp)

        print(f"  Found {len(by_prompt_nbr)} prompt_nbr groups: {sorted(by_prompt_nbr.keys())}")

        # First pass: load rows per run and collect argument IDs
        rows_per_run: dict[int, list[dict]] = {}
        model_name = None

        for pnbr in sorted(by_prompt_nbr):
            rd = by_prompt_nbr[pnbr]
            if model_name is None:
                model_name = rd.relative_to(cfg.OUTPUT_ROOT).parts[0]

            artifacts = load_ranking_artifacts(rd, llm_task)
            if artifacts is None:
                continue

            rows = _build_aspect_lists(artifacts, canonical_by_id,
                                      arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE)
            if rows:
                rows_per_run[pnbr] = rows

        if not rows_per_run:
            print(f"  [SKIP] No complete runs for llm_task={llm_task}")
            continue

        # Intersect argument IDs across all runs for fair comparison
        id_sets = [{r["argument_id"] for r in rows} for rows in rows_per_run.values()]
        common_ids = set.intersection(*id_sets)
        print(f"  Common argument IDs across {len(rows_per_run)} runs: {len(common_ids)}"
              f" (per-run counts: {[len(s) for s in id_sets]})")

        if not common_ids:
            print(f"  [SKIP] No common arguments across runs for llm_task={llm_task}")
            continue

        # Second pass: evaluate only on common IDs
        method_summaries: dict[str, list[dict]] = defaultdict(list)

        for pnbr in sorted(rows_per_run):
            filtered = [r for r in rows_per_run[pnbr] if r["argument_id"] in common_ids]
            run_results = analyze_run(filtered, embedder)
            print(f"  prompt_nbr={pnbr}: {len(filtered)} arguments evaluated")

            for method, summary in run_results.items():
                method_summaries[method].append(summary)

        if not method_summaries:
            print(f"  [SKIP] No complete runs for llm_task={llm_task}")
            continue

        # Aggregate across runs
        agg_by_method = {}
        for method in RANKING_METHODS:
            if method in method_summaries and method_summaries[method]:
                agg_by_method[method] = _aggregate(method_summaries[method])

        _print_ranking_comparison(agg_by_method, llm_task)

        # Store in report
        model_name = model_name or "unknown"
        full_report.setdefault(model_name, {})[llm_task] = agg_by_method

    # Save report
    if cfg.SAVE_REPORT and full_report:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = cfg.OUTPUT_DIR / cfg.RANKING_REPORT_FILENAME
        save_json(full_report, out_path)
        print(f"\nReport saved to {out_path}")

    n = get_embedding_cache().flush()
    if n:
        print(f"\nFlushed {n} embedding cache shards.")


if __name__ == "__main__":
    main()

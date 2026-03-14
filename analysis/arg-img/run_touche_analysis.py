import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Union, Tuple, Any

import numpy as np
import pandas as pd
from tabulate import tabulate
from analysis.touche_analysis.relevance_scoring import load_relevance_from_merged_jsonl


# ======================================================
# CONFIG (edit variables)
# ======================================================
ANNOTATIONS_MERGED_JSONL = Path("data/derived/image_annotations_merged.jsonl")
RUNS_ROOT = Path("data/runs-submitted")
RUN_FILE_GLOB = "*/results.jsonl"

# Ranking cutoffs. "full" is added automatically.
TOP_KS = [1, 3, 5]

# Optional exclusion of specific argument IDs from evaluation.
ARG_IDS_TO_EXCLUDE: set[str] = set()

# Relevance strategies
RELEVANCE_STRATEGIES = ["mean", "benevolent", "min"]

# Output
SAVE_CSV = True
OUTPUT_DIR = Path("analysis/touche_analysis/output")
OUTPUT_FILE_PREFIX = "touche_ndcg_scores"


# ======================================================
# Loading and normalizing runs
# ======================================================

def load_run_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# Maps derived run names back to the original team name used in annotations.
# Needed when a run reuses images from another team (e.g. re-ranked variants).
TEAM_NAME_OVERRIDE: dict[str, str] = {
    "aspect-aware-sbert-desc-prompt":          "aspect-aware",
    "imagebaseline1.0-clip-claim":        "imagebaseline1.0",
    "imagebaseline3.5-clip-claim":        "imagebaseline3.5",
    "imagebaseline1.0-sbert-desc-prompt": "imagebaseline1.0",
    "imagebaseline3.5-sbert-desc-prompt": "imagebaseline3.5",
}


def normalize_run_image_id(run_file: Path, image_id: str) -> str:
    """
    Run files contain image_id like '1-1-1.jpg';
    annotations use 'team/image/1-1-1.jpg'.
    """
    team = TEAM_NAME_OVERRIDE.get(run_file.parent.name, run_file.parent.name)
    return f"{team}/image/{image_id}"


def prepare_runs(run_files: List[Path]) -> List[Dict[str, Any]]:
    prepared: List[Dict[str, Any]] = []

    for run_file in run_files:
        rows = load_run_jsonl(run_file)
        team = run_file.parent.name
        run_tag = "&".join(sorted({str(r.get("tag", "default")) for r in rows}))

        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for r in rows:
            arg_id = str(r.get("argument_id", ""))
            raw_image_id = str(r.get("image_id", ""))
            rank = r.get("rank")

            if not arg_id or not raw_image_id or rank is None:
                continue

            grouped[arg_id].append(
                {
                    "argument_id": arg_id,
                    "image_id": normalize_run_image_id(run_file, raw_image_id),
                    "rank": int(rank),
                }
            )

        run_dict = {
            arg_id: sorted(items, key=lambda x: x["rank"])
            for arg_id, items in grouped.items()
        }

        prepared.append(
            {
                "team": team,
                "run_tag": run_tag,
                "run_file": str(run_file),
                "run_dict": run_dict,
            }
        )

    return prepared


# ======================================================
# NDCG computation
# ======================================================

def dcg(relevances: List[float], k: int) -> float:
    rel = np.asarray(relevances[:k], dtype=float)
    if rel.size == 0:
        return 0.0
    return float(np.sum(rel / np.log2(np.arange(2, rel.size + 2))))


def ndcg_at_k(ideal: List[float], predicted: List[float], k: int) -> float:
    idcg = dcg(ideal, k)
    if idcg <= 0:
        return 0.0
    return dcg(predicted, k) / idcg


def compute_ndcg_scores(
    prepared_runs: List[Dict[str, Any]],
    relevance: Dict[Tuple[str, str], float],
    *,
    top_ks: List[int],
    arg_ids_to_exclude: set[str],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    ks = sorted(set(top_ks))

    for run in prepared_runs:
        team = run["team"]
        run_tag = run["run_tag"]
        run_dict: Dict[str, List[Dict[str, Any]]] = run["run_dict"]

        # Allow both int keys and "full"
        per_k_values: Dict[Union[int, str], List[float]] = {k: [] for k in ks}
        per_k_values["full"] = []

        skipped_pairs = 0

        for arg_id, items in run_dict.items():
            if arg_id in arg_ids_to_exclude:
                continue

            pred_rel: List[float] = []
            for item in items:
                key = (arg_id, item["image_id"])
                if key not in relevance:
                    skipped_pairs += 1
                    continue
                pred_rel.append(relevance[key])

            ideal = sorted(
                [v for (a, _), v in relevance.items() if a == arg_id],
                reverse=True,
            )

            if not pred_rel or not ideal:
                continue

            for k in ks:
                per_k_values[k].append(ndcg_at_k(ideal, pred_rel, k))

            per_k_values["full"].append(
                ndcg_at_k(ideal, pred_rel, min(len(ideal), len(pred_rel)))
            )

        row: Dict[str, Any] = {
            "team": team,
            "run_tag": run_tag,
            "run_file": run["run_file"],
            "n_args": int(len(run_dict)),
            "skipped_pairs_missing_relevance": int(skipped_pairs),
        }

        for k in ks:
            vals = per_k_values[k]
            row[f"ndcg@{k}"] = float(np.mean(vals)) if vals else np.nan

        vals_full = per_k_values["full"]
        row["ndcg@full"] = float(np.mean(vals_full)) if vals_full else np.nan

        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    sort_col = "ndcg@5" if "ndcg@5" in df.columns else "ndcg@full"
    return df.sort_values(sort_col, ascending=False).reset_index(drop=True)


# ======================================================
# Output helpers
# ======================================================

def print_ranked_table(df: pd.DataFrame) -> None:
    if df.empty:
        print("No NDCG scores computed.")
        return

    show = df.copy()
    float_cols = show.select_dtypes(include=[float]).columns
    show[float_cols] = show[float_cols].round(4)
    show.index = np.arange(1, len(show) + 1)

    print(tabulate(show.values, headers=list(show.columns), tablefmt="grid"))



# ======================================================
# Main
# ======================================================

def main() -> None:
    run_files = sorted(RUNS_ROOT.glob(RUN_FILE_GLOB))
    if not run_files:
        raise FileNotFoundError(f"No run files found via {RUNS_ROOT}/{RUN_FILE_GLOB}")

    print(f"Loaded run files: {len(run_files)}")

    runs = prepare_runs(run_files)

    for strategy in RELEVANCE_STRATEGIES:
        relevance = load_relevance_from_merged_jsonl(
            ANNOTATIONS_MERGED_JSONL,
            strategy=strategy,
        )

        print(f"\nLoaded relevance pairs: {len(relevance)}")
        print(f"Relevance strategy: {strategy}")

        results = compute_ndcg_scores(
            runs,
            relevance,
            top_ks=TOP_KS,
            arg_ids_to_exclude=ARG_IDS_TO_EXCLUDE,
        )

        print(f"\n=== NDCG Ranking ({strategy}) ===")
        print_ranked_table(results)

        if SAVE_CSV:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out_path = OUTPUT_DIR / f"{OUTPUT_FILE_PREFIX}_{strategy}.csv"
            results.to_csv(out_path, index=False)
            print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

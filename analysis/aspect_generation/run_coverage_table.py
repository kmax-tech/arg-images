"""
Compare aspect coverage (recall) for all generated aspects vs. top-2 SBERT-ranked.

For each (llm_task, model) combination and each of 5 runs:
  - "all":    use all N generated aspects
  - "top2":   rank by SBERT similarity to claim, keep top-2

Recall@τ = fraction of canonical aspects matched by any predicted aspect
           at cosine similarity >= τ (best-match per canonical aspect).

Output:
  analysis/aspect_generation/output/coverage_table.csv
  analysis/aspect_generation/output/coverage_table.json
  Console: LaTeX table rows

Usage:
    python analysis/aspect_generation/run_coverage_table.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sentence_transformers import SentenceTransformer

from analysis.aspect_generation import config as cfg
from analysis.aspect_generation.analysis_common import (
    get_embedding_cache,
    find_predictions_file,
    map_predictions,
    recall_hungarian,
    select_topk_by_claim,
    similarity_matrix,
)
from experiments.utils.run_discovery import RunSpec, find_runs_for_spec
from src.utils.serialization import load_json, load_jsonl, load_yaml, save_json

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
THRESHOLDS = [0.40, 0.50, 0.60, 0.70]
TOP_K      = 2
# Variants = column groups in the table
LLM_TASKS  = ["aspect_generation_5_simple", "aspect_generation_5"]
# Models = row groups in the table
MODELS = ["ollama_llama3", "openai_gpt5_nano"]
MODEL_LABELS = {
    "ollama_llama3":    "LLaMA",
    "openai_gpt5_nano": "GPT",
}
OUTPUT_CSV  = cfg.OUTPUT_DIR / "coverage_table.csv"
OUTPUT_JSON = cfg.OUTPUT_DIR / "coverage_table.json"

# Which single LLM task to render in the LaTeX table
TABLE_LLM_TASK = "aspect_generation_5_simple"

TASK_LABELS = {
    "aspect_generation_5_simple": "5-Simple",
    "aspect_generation_5":        "5-aspect",
    "aspect_generation_ref":      "Ref",
    "aspect_generation_open":     "Open",
    "aspect_generation_open_cmp": "Open-Cmp",
    "flat_aspects":               "Flat",
}

SELECTION_LABELS = {
    "all":           "All (best-match)",
    "all_hungarian": "All (Hungarian)",
    "top2":          f"Top-{TOP_K} (best-match)",
    "top2_hungarian": f"Top-{TOP_K} (Hungarian)",
}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def recall_at_thresholds(
    canonical: list[str],
    predicted: list[str],
    thresholds: list[float],
    model: SentenceTransformer,
) -> dict[float, float]:
    if not canonical or not predicted:
        return {t: 0.0 for t in thresholds}
    sim  = similarity_matrix(model, canonical, predicted)   # (n_canon, n_pred)
    best = sim.max(axis=1)
    return {t: float(np.mean(best >= t)) for t in thresholds}


def evaluate_rows(
    rows: list[dict],
    model: SentenceTransformer,
    thresholds: list[float],
    top_k: int,
) -> dict[str, dict[float, list[float]]]:
    """Return per-argument recall lists keyed by selection method."""
    results: dict[str, dict[float, list[float]]] = {
        "all":           {t: [] for t in thresholds},
        "all_hungarian": {t: [] for t in thresholds},
        "top2":          {t: [] for t in thresholds},
        "top2_hungarian": {t: [] for t in thresholds},
    }

    for row in rows:
        canonical = row["canonical"]
        predicted = row["predicted"]
        claim     = row["claim"]
        if not canonical or not predicted:
            continue

        sim = similarity_matrix(model, canonical, predicted)  # (n_canon, n_pred)

        # All aspects — best-match
        best = sim.max(axis=1)
        for t in thresholds:
            results["all"][t].append(float(np.mean(best >= t)))

        # All aspects — Hungarian
        r_hung_all = recall_hungarian(sim, thresholds)
        for t in thresholds:
            results["all_hungarian"][t].append(r_hung_all[t])

        # Top-k aspects — best-match
        top_k_aspects = select_topk_by_claim(model, claim, predicted, k=top_k)
        sim_top = similarity_matrix(model, canonical, top_k_aspects)
        best_top = sim_top.max(axis=1)
        for t in thresholds:
            results["top2"][t].append(float(np.mean(best_top >= t)))

        # Top-k aspects — Hungarian
        r_hung_top = recall_hungarian(sim_top, thresholds)
        for t in thresholds:
            results["top2_hungarian"][t].append(r_hung_top[t])

    return results


# ---------------------------------------------------------------------------
# LaTeX rendering
# ---------------------------------------------------------------------------

def _fmt_recall(value: float | None) -> str:
    if value is None:
        return "--"
    return f"${value:.3f}$"


def render_latex_table(all_results: dict, llm_task: str) -> str:
    """Render a LaTeX table matching the paper format for a single LLM task."""
    tau_cols = " & ".join(
        r"$\tau{=}" + f"{t:.2f}".lstrip("0") + "$"
        for t in THRESHOLDS
    )

    lines = [
        r"\begin{table}[t]",
        r"",
        r"\centering",
        r"\small",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\setlength{\tabcolsep}{12pt}",
        r"\begin{tabular}{@{~} l l@{\hspace{2em}} " + " ".join(["c@{~~}"] * len(THRESHOLDS)) + r" @{~}}",
        r"\toprule",
        r"",
        r"\bfseries Model & \bfseries AS & " + tau_cols + r" \\",
        r"",
        r"\midrule",
    ]

    for i, stage_model in enumerate(MODELS):
        model_label = MODEL_LABELS.get(stage_model, stage_model)
        tdata = all_results.get(stage_model, {}).get(llm_task)

        if i > 0:
            lines.append(r"\midrule")

        for sel, sel_label in [("all", "All"), ("top2", f"Top-{TOP_K}")]:
            cells = []
            for t in THRESHOLDS:
                if tdata is None:
                    cells.append("--")
                else:
                    v = tdata[sel].get(str(t), {})
                    cells.append(_fmt_recall(v.get("mean")))

            mr = rf"\multirow{{2}}{{*}}{{{model_label}}}" if sel == "all" else ""
            lines.append(f"{mr:<30} & {sel_label:<6} & " + " & ".join(cells) + r" \\")

    lines += [
        r"",
        r"\bottomrule",
        r"\end{tabular}",
        r"",
        r"\caption{Fraction of canonical aspects matched by at least one LLM-generated aspect, "
        r"using best-match SBERT cosine similarity $\geq \tau$ (recall over ground-truth aspects). "
        r"`AS' denotes the Aspect Selection method: \textit{All} considers all five generated aspects, "
        r"while \textit{Top-2} retains only the two aspects most similar to the claim (by SBERT) "
        r"before matching. Results are averaged over five runs.}",
        r"\label{table-aspect-generation}",
        r"",
        r"\end{table}",
    ]

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    canonical_rows  = load_jsonl(cfg.CANONICAL_PATH)
    canonical_by_id = {r["argument_id"]: r for r in canonical_rows}

    print(f"Loading SBERT ({cfg.SBERT_MODEL})...")
    model = SentenceTransformer(cfg.SBERT_MODEL, local_files_only=cfg.EMBEDDINGS_LOCAL_ONLY)

    # {model: {llm_task: {selection: {threshold: {mean, std}}}}}
    all_results: dict[str, dict] = {}

    for stage_model in MODELS:
        model_label = MODEL_LABELS.get(stage_model, stage_model)
        print(f"\n{'='*60}\n  Model: {model_label}\n{'='*60}")
        all_results[stage_model] = {}

        for llm_task in LLM_TASKS:
            print(f"\n  ── {llm_task} ──")

            run_spec = RunSpec(
                run_root=cfg.OUTPUT_ROOT,
                experiment_name=cfg.EXPERIMENT_NAME,
                llm_task=llm_task,
            )
            all_run_dirs = find_runs_for_spec(run_spec)
            # Filter by model via run_group (stage_model filter not supported by config structure)
            run_dirs = [
                rd for rd in all_run_dirs
                if load_yaml(rd / "config_used.yaml").get("meta", {}).get("run_group", "").endswith(stage_model)
            ]
            if not run_dirs:
                print("  [SKIP] no runs found")
                continue

            by_prompt_nbr: dict[int, Path] = {}
            for rd in run_dirs:
                run_cfg = load_yaml(rd / "config_used.yaml")
                pnbr = run_cfg.get("meta", {}).get("prompt_nbr", 1)
                by_prompt_nbr[pnbr] = rd

            print(f"  Found {len(by_prompt_nbr)} run(s): prompt_nbr={sorted(by_prompt_nbr)}")

            per_run: dict[str, dict[float, list[float]]] = {
                sel: {t: [] for t in THRESHOLDS} for sel in SELECTION_LABELS
            }

            for pnbr, rd in sorted(by_prompt_nbr.items()):
                try:
                    pred_file = find_predictions_file(rd)
                except FileNotFoundError as e:
                    print(f"  [SKIP] prompt_nbr={pnbr}: {e}")
                    continue

                predictions = load_json(pred_file)
                rows = map_predictions(predictions, list(canonical_by_id.values()),
                                      arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE)
                if not rows:
                    continue

                run_results = evaluate_rows(rows, model, THRESHOLDS, TOP_K)
                for sel in SELECTION_LABELS:
                    for t in THRESHOLDS:
                        per_run[sel][t].extend(run_results[sel][t])

                print(f"  prompt_nbr={pnbr}: n={len(rows)}  " +
                      "  ".join(
                          f"τ={t:.2f} "
                          f"all={np.mean(run_results['all'][t]):.3f} "
                          f"all_h={np.mean(run_results['all_hungarian'][t]):.3f} "
                          f"top2={np.mean(run_results['top2'][t]):.3f} "
                          f"top2_h={np.mean(run_results['top2_hungarian'][t]):.3f}"
                          for t in THRESHOLDS
                      ))

            task_result: dict[str, dict] = {}
            for sel in SELECTION_LABELS:
                task_result[sel] = {}
                for t in THRESHOLDS:
                    vals = per_run[sel][t]
                    task_result[sel][str(t)] = {
                        "mean": round(float(np.mean(vals)), 4),
                        "std":  round(float(np.std(vals)),  4),
                        "n":    len(vals),
                    }
            all_results[stage_model][llm_task] = task_result

    # ── Save ────────────────────────────────────────────────────────────────
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(all_results, OUTPUT_JSON)
    print(f"\nSaved: {OUTPUT_JSON}")

    # ── Console summary ──────────────────────────────────────────────────────
    col_w = 13
    header = f"  {'Model':<12}  {'Selection':<15}  " + \
             "  ".join(f"{TASK_LABELS.get(t, t):>{col_w}}" for t in LLM_TASKS)
    print(f"\n{'='*len(header)}")
    print(header)
    print("-" * len(header))

    for stage_model in MODELS:
        model_label = MODEL_LABELS.get(stage_model, stage_model)
        for sel, sel_label in SELECTION_LABELS.items():
            row_cells = []
            for llm_task in LLM_TASKS:
                tdata = all_results.get(stage_model, {}).get(llm_task)
                if tdata is None:
                    row_cells.append(f"{'--':>{col_w}}")
                    continue
                # show at τ=0.50 in console summary
                v = tdata[sel].get("0.5", tdata[sel].get("0.50", {}))
                row_cells.append(f"{v.get('mean', 0):.3f} ±{v.get('std', 0):.3f}".rjust(col_w))
            print(f"  {model_label:<12}  {sel_label:<15}  " + "  ".join(row_cells))

    # ── LaTeX table ──────────────────────────────────────────────────────────
    latex = render_latex_table(all_results, TABLE_LLM_TASK)
    print("\n── LaTeX table ──")
    print(latex)

    tex_path = cfg.OUTPUT_DIR / "coverage_table.tex"
    tex_path.write_text(latex)
    print(f"\nSaved: {tex_path}")

    n = get_embedding_cache().flush()
    if n:
        print(f"\nFlushed {n} embedding cache shard(s).")


if __name__ == "__main__":
    main()

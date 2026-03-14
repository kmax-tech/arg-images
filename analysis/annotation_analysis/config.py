from pathlib import Path

# ── Dataset presets ──────────────────────────────────────────────────
DATASETS = {
    "derived-merged": ["data/derived/image_annotations_merged.jsonl"],
    "derived-comfyui": ["data/derived/comfyui_scores.jsonl"],
}

# ── Input selection ──────────────────────────────────────────────────
DATASET_KEY = "derived-merged"

# ── Data sources ─────────────────────────────────────────────────────
CONCRETENESS_CSV = Path("data/concreteness/concreteness-scores.csv")
IMAGEABILITY_CSV = Path("data/imaginability/mrc_psycholinguistic_database.csv")

# ── Analysis options ─────────────────────────────────────────────────
SHOW_PLOTS = True
PRUNE_FRACTIONS = (0.1, 0.2, 0.3, 0.4)

# ── Output ───────────────────────────────────────────────────────────
SAVE_RESULTS = True
OUTPUT_DIR = Path("analysis/annotation_analysis/output")
OUTPUT_CSV = OUTPUT_DIR / "annotation_analysis_results.csv"

# --- Argument exclusion ---

ARG_IDS_TO_EXCLUDE: set[str] = {"1-1"}

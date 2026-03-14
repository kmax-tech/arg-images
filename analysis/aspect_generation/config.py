from pathlib import Path

# --- Shared across all aspect_generation analysis scripts ---

OUTPUT_ROOT = Path("output/aspect_generation")
CANONICAL_PATH = Path("data/canonical/arguments_canonical.jsonl")
EXPERIMENT_NAME = "aspect_generation"
STAGE_MODEL = None  # e.g. "openai_gpt5_nano"
SAVE_REPORT = True
OUTPUT_DIR = Path("analysis/aspect_generation/output")

# --- Flat analysis (run_analysis_aspect_generation_flat.py) ---

SBERT_MODEL = "all-MiniLM-L6-v2"
EMBEDDINGS_LOCAL_ONLY = True
SEMANTIC_THRESHOLDS = [0.4, 0.5, 0.55, 0.6, 0.7]
TOP_K_VALUES = [1, 2, 3, 5]
FLAT_REPORT_FILENAME = "aspect_generation_analysis_flat.json"

# LLM tasks to compare in the flat analysis (all flat-output prompts)
FLAT_LLM_TASKS = [
    "aspect_generation_5_simple",
    "aspect_generation_5",
    "aspect_generation_ref",
    "aspect_generation_open",
    "aspect_generation_open_cmp",
    "flat_aspects",
]

# --- Hierarchical analysis (run_analysis_aspect_generation_hierarchical.py) ---

LLM_TASK = "hierarchical_aspects"  # set None to include all tasks
HIERARCHICAL_LEAVES_ONLY = True  # True = leaf nodes only, False = all tree nodes
HIERARCHICAL_REPORT_FILENAME = "aspect_generation_analysis_hierarchical.json"

# LLM tasks to compare in the hierarchical analysis
HIERARCHICAL_LLM_TASKS = [
    "aspect_generation_hierarchical",
    "hierarchical_aspects",
]

# --- Concreteness analysis (run_analysis_concreteness.py) ---

CONCRETENESS_CSV = Path("data/concreteness/concreteness-scores.csv")
CONCRETENESS_REPORT_FILENAME = "aspect_generation_analysis_concreteness.json"

# --- Flat vs Hierarchical comparison (run_analysis_flat_vs_hierarchical.py) ---

# All (flat_task, hier_task) pairs to compare
COMPARISON_PAIRS = [
    ("aspect_generation_3", "aspect_generation_hierarchical"),
    ("aspect_generation_5", "aspect_generation_hierarchical"),
    ("aspect_generation_ref", "aspect_generation_hierarchical"),
    ("flat_aspects", "hierarchical_aspects"),
]
COMPARISON_THRESHOLDS = [0.4, 0.5, 0.55, 0.6, 0.7]
MATCHED_ONLY = True  # True = ignore unmatched surplus aspects
HIER_LEAVES_ONLY = True  # True = leaf nodes only, False = all tree nodes
COMPARISON_REPORT_FILENAME = "aspect_generation_analysis_flat_vs_hier.json"

# --- Ranking analysis (run_analysis_ranking.py) ---

RANKING_REPORT_FILENAME = "aspect_generation_analysis_ranking.json"
RANKING_LLM_TASKS = [
    "aspect_generation_ref",
    "aspect_generation_open",
    "aspect_generation_open_cmp",
]

# --- Argument exclusion (applies to all aspect_generation analyses) ---

ARG_IDS_TO_EXCLUDE: set[str] = {"1-1", "", " "}

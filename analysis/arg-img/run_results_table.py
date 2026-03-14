"""
Generate results table (CSV + LaTeX) with per-argument metrics and
pairwise Wilcoxon signed-rank tests with Holm correction.

All three system pairs are tested per metric (paired by argument_id).
Holm correction is applied across the three p-values per metric.
Significance markers are placed on the better-scoring system in each
significant pair:
  †  significantly better than SD 1.0   (Ours or SD 3.5)
  ‡  significantly better than SD 3.5   (Ours or SD 1.0)
  §  significantly better than Ours     (SD 1.0 or SD 3.5)

Outputs:
  analysis/touche_analysis/output/results_table.csv
  analysis/touche_analysis/output/results_table.tex

Usage:
  python analysis/touche_analysis/run_results_table.py
"""

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from itertools import combinations as _combinations
from scipy.stats import wilcoxon as _wilcoxon, rankdata as _rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

RUNS_ROOT  = Path("data/runs-submitted")
OUTPUT_DIR = Path("analysis/touche_analysis/output")

ANNOTATIONS_MERGED_JSONL = Path("data/derived/image_annotations_merged.jsonl")
CONC_CSV = Path("data/concreteness/concreteness-scores.csv")
IMAG_CSV = Path("data/imaginability/mrc_psycholinguistic_database.csv")

SBERT_MODEL_NAME    = "all-MiniLM-L6-v2"
CONTENT_WORDS_ONLY  = False # True   # score only nouns/verbs

# Caption file to use for SBERT metrics. 
CAPTIONS_FILENAME   = "captions_llava_describe-03.jsonl"
COMPUTE_CLIP        = True
CLIP_DEVICE         = "mps"  # "mps" on Apple Silicon if desired
USE_EMBEDDING_CACHE = False
EMBEDDING_CACHE_DIR = Path("data/cache/embeddings/sbert")
CLIP_CACHE_DIR      = Path("data/cache/embeddings/clip")

SIG_THRESHOLD = 0.05   # two-sided Mann-Whitney U p-value cutoff
SHOW_SIG_MARKERS = False # set False to omit †/‡ significance markers from the table

ARG_IDS_TO_EXCLUDE: set[str] = {"1-1"}

# Runs to analyse (in display order)
ARGVIS_RUN  = "aspect-aware"
BASELINE_RUNS = [
    "imagebaseline1.0",
    "imagebaseline3.5",
]
SOURCE_RUNS = [ARGVIS_RUN] + BASELINE_RUNS

# Maps a run directory name → base team name used in annotations.
# Needed for runs that reuse images from another team.
TEAM_NAME_OVERRIDE: dict[str, str] = {
    "aspect-aware-clip-prompt":            "aspect-aware",
    "imagebaseline1.0-clip-prompt":   "imagebaseline1.0",
    "imagebaseline3.5-clip-prompt":   "imagebaseline3.5",
    "aspect-aware-sbert-desc-prompt":      "aspect-aware",
    "imagebaseline1.0-sbert-desc-prompt": "imagebaseline1.0",
    "imagebaseline3.5-sbert-desc-prompt": "imagebaseline3.5",
}

# Human-readable labels (used in the LaTeX table)
RUN_LABELS = {
    "aspect-aware":          "Ours",
    "imagebaseline1.0": "SD~1.0",
    "imagebaseline3.5": "SD~3.5",
}

# ---------------------------------------------------------------------------
# Human score helpers  (per-argument values)
# ---------------------------------------------------------------------------

def _normalize_image_id(run_name: str, image_id: str) -> str:
    team = TEAM_NAME_OVERRIDE.get(run_name, run_name)
    return f"{team}/image/{image_id}"


def _load_image_scores(path: Path) -> dict[str, float]:
    """Return {normalized_image_id: human_score} using mean-of-mean strategy.

    Per image:
      1. For each aspect: mean of annotator scores  (raw 0..1 → scaled ×2 → 0..2)
      2. Mean over the two aspect scores → final image score in [0, 2]
    """
    scores: dict[str, float] = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            arg_id   = rec.get("argument_id")
            image_id = rec.get("image_id")
            if not arg_id or not image_id:
                continue
            anns = rec.get("annotations", {})
            # Collect raw scores per aspect across annotators
            aspect_raw: dict[str, list[float]] = {}
            for entries in anns.values():
                if not isinstance(entries, list):
                    continue
                for e in entries:
                    asp = e.get("aspect")
                    sc  = e.get("score")
                    if asp is not None and sc is not None:
                        aspect_raw.setdefault(str(asp), []).append(float(sc))
            if not aspect_raw:
                continue
            # Mean per aspect (×2 to reach 0..2 scale), then mean over aspects
            per_aspect = [sum(v) / len(v) * 2.0 for v in aspect_raw.values() if v]
            if per_aspect:
                scores[str(image_id)] = sum(per_aspect) / len(per_aspect)
    return scores


def compute_human_score_per_arg(run_dir: Path,
                                  image_scores: dict[str, float]) -> dict[str, float]:
    """Return {argument_id: mean human score over the 5 images}.

    image_scores keys are normalized image_ids (team/image/xxx.jpg).
    """
    run_name = run_dir.name
    arg_buckets: dict[str, list[float]] = defaultdict(list)
    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            rec    = json.loads(line)
            arg_id = str(rec.get("argument_id", ""))
            if arg_id in ARG_IDS_TO_EXCLUDE or not arg_id:
                continue
            norm_img = _normalize_image_id(run_name, str(rec["image_id"]))
            score = image_scores.get(norm_img)
            if score is not None:
                arg_buckets[arg_id].append(score)
    return {arg: float(np.mean(vals)) for arg, vals in arg_buckets.items()}


# ---------------------------------------------------------------------------
# Lexicon helpers  (per-argument / per-prompt)
# ---------------------------------------------------------------------------

def load_prompts_by_arg(run_dir: Path) -> dict[str, list[str]]:
    """Return {argument_id: [prompt, ...]}."""
    out: dict[str, list[str]] = {}
    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            arg_id = str(rec["argument_id"])
            if arg_id in ARG_IDS_TO_EXCLUDE:
                continue
            out.setdefault(arg_id, []).append(rec.get("prompt", ""))
    return out


def lexicon_topk_per_arg(prompts_by_arg: dict[str, list[str]], lexicon: dict,
                          k: int, pos_filter=None) -> dict[str, float]:
    from data.lexicon_scoring import score_phrase_topk_mean
    out = {}
    for arg_id, prompts in prompts_by_arg.items():
        scores = [s for p in prompts if (s := score_phrase_topk_mean(p, lexicon, k, pos_filter=pos_filter)) is not None]
        if scores:
            out[arg_id] = sum(scores) / len(scores)
        else:
            print(f"[lexicon_topk_per_arg] WARNING: no valid scores for argument {arg_id!r}")
    return out


# ---------------------------------------------------------------------------
# SBERT helpers  (per-argument)
# ---------------------------------------------------------------------------

def _get_sbert_cache():
    if not USE_EMBEDDING_CACHE:
        return None
    from src.utils.embedding_cache import SBERTEmbeddingCache
    return SBERTEmbeddingCache(EMBEDDING_CACHE_DIR)


def _load_captions_map(run_dir: Path) -> dict[str, list[str]]:
    """Return {image_id: [caption, ...]}."""
    path = run_dir / CAPTIONS_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"Captions file not found: {path}")
    out: dict[str, list[str]] = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["image_id"]] = rec.get("captions", [])
    return out


def _load_img_to_arg(run_dir: Path) -> dict[str, str]:
    """Return {image_id: argument_id} (excluding ARG_IDS_TO_EXCLUDE)."""
    out = {}
    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec["argument_id"] not in ARG_IDS_TO_EXCLUDE:
                    out[rec["image_id"]] = rec["argument_id"]
    return out


def _split_sentences(text: str) -> list[str]:
    import re
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 5]


def sbert_interpretability_per_arg(run_dir: Path, model, cache=None) -> dict[str, float]:
    """Mean pairwise caption similarity per argument (averaged over images)."""
    img_to_arg = _load_img_to_arg(run_dir)
    caps_map   = _load_captions_map(run_dir)

    img_scores: dict[str, float] = {}
    for img_id, caps in caps_map.items():
        if img_id not in img_to_arg:
            continue
        valid = [c for c in caps if c]
        if len(valid) < len(caps):
            print(f"  [sbert_interpretability] WARNING: {img_id} has {len(caps) - len(valid)} empty caption(s)")
        if len(valid) < 2:
            continue
        embs = cache.encode(model, valid) if cache else model.encode(
            valid, normalize_embeddings=True, show_progress_bar=False)
        sims = [float(np.dot(embs[i], embs[j]))
                for i, j in itertools.combinations(range(len(embs)), 2)]
        img_scores[img_id] = float(np.mean(sims))

    # Average over images per argument
    arg_buckets: dict[str, list[float]] = defaultdict(list)
    for img_id, score in img_scores.items():
        arg_buckets[img_to_arg[img_id]].append(score)
    return {arg: float(np.mean(vals)) for arg, vals in arg_buckets.items()}


def sbert_prompt_fidelity_per_arg(run_dir: Path, model, cache=None) -> dict[str, float]:
    """Per-argument mean SBERT similarity between prompt and image captions."""
    img_to_arg = _load_img_to_arg(run_dir)
    caps_map   = _load_captions_map(run_dir)

    prompts_map: dict[str, str] = {}
    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec["image_id"] in img_to_arg:
                    prompts_map[rec["image_id"]] = rec.get("prompt", "")

    img_scores: dict[str, float] = {}
    for img_id, caps in caps_map.items():
        if img_id not in img_to_arg:
            continue
        prompt = prompts_map.get(img_id, "")
        if not prompt:
            print(f"  [sbert_prompt_fidelity] WARNING: {img_id} has no prompt")
        valid  = [c for c in caps if c]
        if len(valid) < len(caps):
            print(f"  [sbert_prompt_fidelity] WARNING: {img_id} has {len(caps) - len(valid)} empty caption(s)")
        if not prompt or not valid:
            continue
        all_texts = [prompt] + valid
        embs = cache.encode(model, all_texts) if cache else model.encode(
            all_texts, normalize_embeddings=True, show_progress_bar=False)
        img_scores[img_id] = float((embs[1:] @ embs[0]).mean())

    arg_buckets: dict[str, list[float]] = defaultdict(list)
    for img_id, score in img_scores.items():
        arg_buckets[img_to_arg[img_id]].append(score)
    return {arg: float(np.mean(vals)) for arg, vals in arg_buckets.items()}


def sbert_aspect_coverage_per_arg(run_dir: Path, aspects_index: dict,
                                   model, cache=None) -> dict[str, float]:
    """Per-argument mean SBERT aspect-coverage (caption sentences vs canonical aspects)."""
    img_to_arg = _load_img_to_arg(run_dir)
    caps_map   = _load_captions_map(run_dir)

    arg_scores: dict[str, list[float]] = defaultdict(list)
    for img_id, caps in caps_map.items():
        arg_id  = img_to_arg.get(img_id)
        if not arg_id:
            continue
        aspects = aspects_index.get(arg_id, [])
        empty_caps = sum(1 for c in caps if not c)
        if empty_caps:
            print(f"  [sbert_aspect_coverage] WARNING: {img_id} has {empty_caps} empty caption(s)")
        sentences = [s for cap in caps if cap for s in _split_sentences(cap)]
        if not aspects or not sentences:
            continue
        all_texts = sentences + aspects
        embs = cache.encode(model, all_texts) if cache else model.encode(
            all_texts, normalize_embeddings=True, show_progress_bar=False)
        sent_embs = embs[:len(sentences)]
        asp_embs  = embs[len(sentences):]
        sim_matrix = asp_embs @ sent_embs.T
        arg_scores[arg_id].append(float(sim_matrix.max(axis=1).mean()))

    return {arg: float(np.mean(vals)) for arg, vals in arg_scores.items()}


# ---------------------------------------------------------------------------
# CLIP helpers  (per-argument)
# ---------------------------------------------------------------------------

def _load_clip(device: str):
    import clip
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, preprocess


def _get_clip_cache():
    if not USE_EMBEDDING_CACHE:
        return None
    from src.utils.embedding_cache import CLIPEmbeddingCache
    return CLIPEmbeddingCache(CLIP_CACHE_DIR)


def _clip_encode_image(clip_model, preprocess, image_path: Path, device: str) -> np.ndarray:
    import torch
    from src.utils.image_utils import load_image_as_pil
    pil_img = load_image_as_pil(image_path)
    preprocessed = preprocess(pil_img)
    if not isinstance(preprocessed, torch.Tensor):
        preprocessed = torch.tensor(preprocessed)
    img_tensor = preprocessed.unsqueeze(0).to(device)
    with torch.no_grad():
        emb = clip_model.encode_image(img_tensor)
        emb /= emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


def _clip_encode_text(clip_model, text: str, device: str) -> np.ndarray:
    import torch
    import clip
    tokens = clip.tokenize([text]).to(device)
    with torch.no_grad():
        emb = clip_model.encode_text(tokens)
        emb /= emb.norm(dim=-1, keepdim=True)
    return emb.cpu().numpy()[0]


def _clip_encode_texts_batch(clip_model, texts: list[str], device: str) -> np.ndarray:
    import torch
    import clip
    if not texts:
        return np.zeros((0, 512))
    tokens = clip.tokenize(texts).to(device)
    with torch.no_grad():
        embs = clip_model.encode_text(tokens)
        embs /= embs.norm(dim=-1, keepdim=True)
    return embs.cpu().numpy()


def clip_prompt_fidelity_per_arg(run_dir: Path, clip_model, preprocess,
                                  cache, device: str) -> dict[str, float]:
    image_dir = run_dir / "image"
    CLIP_MODEL = "ViT-B/32"

    arg_scores: dict[str, list[float]] = defaultdict(list)
    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            rec    = json.loads(line)
            arg_id = rec.get("argument_id", "")
            if arg_id in ARG_IDS_TO_EXCLUDE or not arg_id:
                continue
            prompt   = rec.get("prompt", "")
            img_path = image_dir / rec["image_id"]
            if not prompt or not img_path.exists():
                continue
            try:
                if cache:
                    img_emb = cache.encode_image(clip_model, preprocess, img_path, device,
                                                 model_name=CLIP_MODEL)
                    txt_emb = cache.encode_text(clip_model, prompt, device,
                                                model_name=CLIP_MODEL)
                else:
                    img_emb = _clip_encode_image(clip_model, preprocess, img_path, device)
                    txt_emb = _clip_encode_text(clip_model, prompt, device)
                arg_scores[arg_id].append(float(np.dot(img_emb, txt_emb)))
            except Exception as e:
                print(f"  [CLIP] {rec['image_id']}: {e}", file=sys.stderr)

    return {arg: float(np.mean(vals)) for arg, vals in arg_scores.items()}


def clip_aspect_coverage_per_arg(run_dir: Path, aspects_index: dict,
                                  clip_model, preprocess, cache, device: str) -> dict[str, float]:
    img_to_arg = _load_img_to_arg(run_dir)
    image_dir  = run_dir / "image"
    CLIP_MODEL = "ViT-B/32"

    arg_scores: dict[str, list[float]] = defaultdict(list)
    for img_id, arg_id in img_to_arg.items():
        aspects  = aspects_index.get(arg_id, [])
        img_path = image_dir / img_id
        if not aspects or not img_path.exists():
            continue
        try:
            if cache:
                img_emb  = cache.encode_image(clip_model, preprocess, img_path, device,
                                              model_name=CLIP_MODEL)
                asp_embs = cache.encode_texts_batch(clip_model, aspects, device,
                                                    model_name=CLIP_MODEL)
            else:
                img_emb  = _clip_encode_image(clip_model, preprocess, img_path, device)
                asp_embs = _clip_encode_texts_batch(clip_model, aspects, device)
            arg_scores[arg_id].append(float((asp_embs @ img_emb).mean()))
        except Exception as e:
            print(f"  [CLIP] {img_id}: {e}", file=sys.stderr)

    return {arg: float(np.mean(vals)) for arg, vals in arg_scores.items()}


# ---------------------------------------------------------------------------
# Collect all per-argument scores for every run
# ---------------------------------------------------------------------------

TOPK = 5   # fixed k for top-k mean

METRIC_KEYS = [
    "human_score",
    "concreteness_topk", "imageability_topk",
    "sbert_interpretability", "sbert_prompt_fidelity", "sbert_aspect_coverage",
    "clip_prompt_fidelity",   "clip_aspect_coverage",
]


def collect_per_arg_scores(run_dirs: list[Path]) -> dict[str, pd.DataFrame]:
    """Return {run_name: DataFrame(index=argument_id, columns=METRIC_KEYS)}."""

    # -- Report excluded argument IDs found in run files
    if ARG_IDS_TO_EXCLUDE:
        for run_dir in run_dirs:
            found = set()
            with (run_dir / "results.jsonl").open() as f:
                for line in f:
                    if line.strip():
                        arg_id = str(json.loads(line).get("argument_id", ""))
                        if arg_id in ARG_IDS_TO_EXCLUDE:
                            found.add(arg_id)
            if found:
                print(f"[INFO] {run_dir.name}: excluding argument(s) {sorted(found)} (ARG_IDS_TO_EXCLUDE)")

    # -- Human scores (mean-of-mean, per image)
    print("Loading human annotation scores...")
    image_scores = _load_image_scores(ANNOTATIONS_MERGED_JSONL)

    # -- Lexicons
    print("Loading lexicons...")
    from data.concreteness.load_concreteness import load_concreteness_lexicon
    from data.imaginability.load_imaginability import load_imageability_lexicon
    conc_lex = load_concreteness_lexicon(str(CONC_CSV))
    imag_lex = load_imageability_lexicon(str(IMAG_CSV))

    from data.lexicon_scoring import _NOUN_VERB_POS
    pos_filter = _NOUN_VERB_POS if CONTENT_WORDS_ONLY else None

    # -- Canonical aspects
    aspects_index: dict[str, list[str]] = {}
    with Path("data/canonical/arguments_canonical.jsonl").open(encoding="utf-8") as _f:
        for _line in _f:
            if _line.strip():
                _rec = json.loads(_line)
                aspects_index[_rec["argument_id"]] = _rec.get("canonical_aspects", [])

    if not aspects_index:
        raise ValueError("No canonical aspects found in data/canonical/arguments_canonical.jsonl")

    # -- SBERT
    any_captions = any(
        (d / CAPTIONS_FILENAME).exists()
        for d in run_dirs
    )
    sbert_model = None
    sbert_cache = None
    if any_captions:
        from sentence_transformers import SentenceTransformer
        print(f"Loading SBERT ({SBERT_MODEL_NAME})...")
        sbert_model = SentenceTransformer(SBERT_MODEL_NAME)
        sbert_cache = _get_sbert_cache()

    # -- CLIP
    clip_model = preprocess = clip_cache = None
    if COMPUTE_CLIP:
        print("Loading CLIP (ViT-B/32)...")
        clip_model, preprocess = _load_clip(CLIP_DEVICE)
        clip_cache = _get_clip_cache()

    per_run: dict[str, pd.DataFrame] = {}

    for run_dir in run_dirs:
        run = run_dir.name
        print(f"\n  Scoring {RUN_LABELS.get(run, run)} ({run})...")

        rows: dict[str, dict] = defaultdict(dict)

        # Human score per argument (mean over 5 images)
        for arg_id, v in compute_human_score_per_arg(run_dir, image_scores).items():
            rows[arg_id]["human_score"] = v

        # Lexicon scores (per prompt = per argument)
        prompts_by_arg = load_prompts_by_arg(run_dir)
        for arg_id, v in lexicon_topk_per_arg(prompts_by_arg, conc_lex, TOPK, pos_filter).items():
            rows[arg_id]["concreteness_topk"] = v
        for arg_id, v in lexicon_topk_per_arg(prompts_by_arg, imag_lex, TOPK, pos_filter).items():
            rows[arg_id]["imageability_topk"] = v

        # SBERT
        if sbert_model is not None:
            for arg_id, v in sbert_interpretability_per_arg(run_dir, sbert_model, sbert_cache).items():
                rows[arg_id]["sbert_interpretability"] = v
            for arg_id, v in sbert_prompt_fidelity_per_arg(run_dir, sbert_model, sbert_cache).items():
                rows[arg_id]["sbert_prompt_fidelity"] = v
            for arg_id, v in sbert_aspect_coverage_per_arg(run_dir, aspects_index, sbert_model, sbert_cache).items():
                rows[arg_id]["sbert_aspect_coverage"] = v

        # CLIP
        if clip_model is not None:
            for arg_id, v in clip_prompt_fidelity_per_arg(run_dir, clip_model, preprocess, clip_cache, CLIP_DEVICE).items():
                rows[arg_id]["clip_prompt_fidelity"] = v
            for arg_id, v in clip_aspect_coverage_per_arg(run_dir, aspects_index, clip_model, preprocess, clip_cache, CLIP_DEVICE).items():
                rows[arg_id]["clip_aspect_coverage"] = v

        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index.name = "argument_id"
        per_run[run] = df

    # Flush caches
    if sbert_cache is not None:
        n = sbert_cache.flush()
        if n:
            print(f"[SBERT cache] Flushed {n} shard(s)")
    if clip_cache is not None:
        n = clip_cache.flush()
        if n:
            print(f"[CLIP  cache] Flushed {n} shard(s)")

    return per_run


# ---------------------------------------------------------------------------
# Significance testing  (Wilcoxon signed-rank + Holm correction)
# ---------------------------------------------------------------------------

# Markers for each ordered pair (better system gets the marker).
# Pair order matches SOURCE_RUNS combinations.
_PAIR_MARKER = {
    (SOURCE_RUNS[0], SOURCE_RUNS[1]): "\\dagger",   # Ours vs SD 1.0
    (SOURCE_RUNS[0], SOURCE_RUNS[2]): "\\ddagger",  # Ours vs SD 3.5
    (SOURCE_RUNS[1], SOURCE_RUNS[2]): "\\S",        # SD 1.0 vs SD 3.5
}


def _wilcoxon_paired(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test for paired series (NaN-safe).

    Returns (p_value, effect_size_r) where r = |Z| / sqrt(N) is the
    rank-biserial correlation (0.1 small, 0.3 medium, 0.5 large).
    """
    common = a.index.intersection(b.index)
    x = a.loc[common].dropna()
    y = b.loc[common].dropna()
    idx = x.index.intersection(y.index)
    if len(idx) < 10:
        return 1.0, 0.0
    diff = (x.loc[idx] - y.loc[idx]).values
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return 1.0, 0.0
    try:
        _, p = _wilcoxon(x.loc[idx], y.loc[idx], alternative="two-sided")
        # Effect size r = |Z| / sqrt(N)
        n = len(nonzero)
        ranks = _rankdata(np.abs(nonzero))
        w_plus  = float(ranks[nonzero > 0].sum())
        w_minus = float(ranks[nonzero < 0].sum())
        w_min   = min(w_plus, w_minus)
        mu      = n * (n + 1) / 4
        sigma   = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z       = (w_min - mu) / sigma
        r       = abs(z) / np.sqrt(n)
        return float(p), float(r)
    except ValueError:
        return 1.0, 0.0


def _holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni correction. Returns adjusted p-values in original order."""
    k = len(pvals)
    order = sorted(range(k), key=lambda i: pvals[i])
    adjusted = [0.0] * k
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(pvals[idx] * (k - rank), 1.0)
        adj = max(adj, running_max)   # monotonicity
        adjusted[idx] = adj
        running_max = adj
    return adjusted


def significance_markers(per_run: dict[str, pd.DataFrame]) -> dict[str, dict[str, str]]:
    """Return {metric: {run: marker_string}}.

    All three pairwise Wilcoxon signed-rank tests per metric, Holm-corrected.
    The marker is placed on the better-scoring system in each significant pair.
    """
    all_pairs = list(_combinations(SOURCE_RUNS, 2))

    markers: dict[str, dict[str, str]] = {}
    for metric in METRIC_KEYS:
        markers[metric] = {run: "" for run in SOURCE_RUNS}

        # Collect raw p-values for all valid pairs
        valid_pairs: list[tuple[str, str]] = []
        raw_pvals: list[float] = []
        for run_a, run_b in all_pairs:
            df_a = per_run.get(run_a)
            df_b = per_run.get(run_b)
            if df_a is None or df_b is None:
                continue
            if metric not in df_a.columns or metric not in df_b.columns:
                continue
            p, _r = _wilcoxon_paired(df_a[metric], df_b[metric])
            valid_pairs.append((run_a, run_b))
            raw_pvals.append(p)

        if not raw_pvals:
            continue

        adj_pvals = _holm_adjust(raw_pvals)

        for (run_a, run_b), adj_p in zip(valid_pairs, adj_pvals):
            if adj_p >= SIG_THRESHOLD:
                continue
            mean_a = per_run[run_a][metric].mean()
            mean_b = per_run[run_b][metric].mean()
            winner = run_a if mean_a >= mean_b else run_b
            mk = _PAIR_MARKER.get((run_a, run_b), "\\ast")
            markers[metric][winner] += mk

    # Wrap non-empty markers in math superscript
    for metric in METRIC_KEYS:
        for run in SOURCE_RUNS:
            if markers[metric][run]:
                markers[metric][run] = "$^{" + markers[metric][run] + "}$"

    return markers


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def build_summary_csv(per_run: dict[str, pd.DataFrame],
                       markers: dict[str, dict[str, str]]) -> pd.DataFrame:
    """One row per run; columns = metric means + p-values vs each baseline."""
    rows = []

    for run in SOURCE_RUNS:
        df = per_run[run]
        row: dict[str, object] = {"run": run, "label": RUN_LABELS.get(run, run)}
        for metric in METRIC_KEYS:
            if metric in df.columns:
                row[f"{metric}_mean"] = df[metric].mean()
                row[f"{metric}_n"]    = df[metric].notna().sum()
            else:
                row[f"{metric}_mean"] = np.nan
                row[f"{metric}_n"]    = 0
        rows.append(row)

    # Add Holm-adjusted p-values and effect sizes for all pairs
    all_pairs = list(_combinations(SOURCE_RUNS, 2))
    for metric in METRIC_KEYS:
        valid_pairs, raw_pvals, effect_sizes = [], [], []
        for run_a, run_b in all_pairs:
            df_a, df_b = per_run.get(run_a), per_run.get(run_b)
            if df_a is None or df_b is None:
                continue
            if metric not in df_a.columns or metric not in df_b.columns:
                continue
            p, r = _wilcoxon_paired(df_a[metric], df_b[metric])
            valid_pairs.append((run_a, run_b))
            raw_pvals.append(p)
            effect_sizes.append(r)
        if not raw_pvals:
            continue
        adj_pvals = _holm_adjust(raw_pvals)
        for (run_a, run_b), raw_p, adj_p, r in zip(valid_pairs, raw_pvals, adj_pvals, effect_sizes):
            for row in rows:
                if row["run"] == run_a:
                    row[f"p_{metric}_{run_a}_vs_{run_b}"]     = raw_p
                    row[f"p_adj_{metric}_{run_a}_vs_{run_b}"] = adj_p
                    row[f"r_{metric}_{run_a}_vs_{run_b}"]     = r

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# LaTeX formatting
# ---------------------------------------------------------------------------

# \cellnumI:   [0,1] range  (SBERT, CLIP) — 3 decimal digits
# \cellnumII:  [0,2] range  (Human score) — 2 decimal digits
# \cellnumV:   [1,5] range  (Concreteness) — 2 decimal digits
# \cellnumVII: [1,7] range  (Imageability) — 2 decimal digits
_METRIC_MACRO = {
    "human_score":             "cellnumII",
    "concreteness":            "cellnumV",
    "concreteness_median":     "cellnumV",
    "concreteness_high_prop":  "cellnumI",
    "concreteness_topk":       "cellnumV",
    "imageability":            "cellnumVII",
    "imageability_median":     "cellnumVII",
    "imageability_high_prop":  "cellnumI",
    "imageability_topk":       "cellnumVII",
    "sbert_interpretability":  "cellnumI",
    "sbert_prompt_fidelity":   "cellnumI",
    "sbert_aspect_coverage":   "cellnumI",
    "clip_prompt_fidelity":    "cellnumI",
    "clip_aspect_coverage":    "cellnumI",
}

# Macros that use 2 decimal digits instead of 3
_MACRO_2DEC = {"cellnumII", "cellnumV", "cellnumVII"}

MACRO_DEFINITIONS = r"""\providecommand{\cellnumI}{}
\providecommand{\cellnumII}{}
\providecommand{\cellnumV}{}
\providecommand{\cellnumVII}{}


\renewcommand{\cellnumI}[2]{%
  \providecommand{\cellfg}{0.00}%
  \providecommand{\cellbgsat}{1.00}%
  \ifnum #1 = 0% 100% quantile with 10 intervals.
    \ifnum #2 >  000 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.00}\else\fi%
    \ifnum #2 >  100 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.05}\else\fi%
    \ifnum #2 >  200 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.07}\else\fi%
    \ifnum #2 >  300 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.10}\else\fi%
    \ifnum #2 >  400 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.15}\else\fi%
    \ifnum #2 >  500 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.25}\else\fi%
    \ifnum #2 >  600 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.40}\else\fi%
    \ifnum #2 >  700 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.60}\else\fi%
    \ifnum #2 >  800 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.65}\else\fi%
    \ifnum #2 >  900 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.80}\else\fi%
  \fi
  %%%
  \definecolor{cellfg}{gray}{\cellfg}%
  \definecolor{cellbg}{Hsb}{220, \cellbgsat, 1.0}%
  \definecolor{lightgray}{gray}{0.80}
  %%%
  \setlength{\fboxrule}{0.4pt}%
  \setlength{\fboxsep}{3pt}%
  \newcommand{\cellwidth}{3em}%
  %%%
  \fcolorbox{white}{cellbg}{\parbox{\cellwidth}{\centering\color{cellfg}#1.#2}}
  }

\renewcommand{\cellnumII}[2]{%
  \providecommand{\cellfg}{0.00}%
  \providecommand{\cellbgsat}{1.00}%
  \ifnum #1 = 1% 2nd 50% quantile with 5 intervals.
    \ifnum #2 >  00 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.25}\else\fi%
    \ifnum #2 >  20 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.40}\else\fi%
    \ifnum #2 >  40 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.60}\else\fi%
    \ifnum #2 >  59 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.65}\else\fi%
    \ifnum #2 >  80 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.80}\else\fi%
  \fi
  %%%
  \definecolor{cellfg}{gray}{\cellfg}%
  \definecolor{cellbg}{Hsb}{220, \cellbgsat, 1.0}%
  \definecolor{lightgray}{gray}{0.80}
  %%%
  \setlength{\fboxrule}{0.4pt}%
  \setlength{\fboxsep}{3pt}%
  \newcommand{\cellwidth}{3em}%
  %%%
  \fcolorbox{white}{cellbg}{\parbox{\cellwidth}{\centering\color{cellfg}#1.#2}}
  }

\renewcommand{\cellnumV}[2]{%
  \providecommand{\cellfg}{0.00}%
  \providecommand{\cellbgsat}{1.00}%
  \ifnum #1 = 3% 3rd 20% quantile with 3 intervals.
    \ifnum #2 >  00 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.35}\else\fi%
    \ifnum #2 >  30 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.40}\else\fi%
    \ifnum #2 >  60 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.50}\else\fi%
  \fi
  \ifnum #1 = 4% 4th 20% quantile with 3 intervals.
    \ifnum #2 >  00 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.70}\else\fi%
    \ifnum #2 >  40 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.80}\else\fi%
    \ifnum #2 >  60 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.90}\else\fi%
  \fi
  %%%
  \definecolor{cellfg}{gray}{\cellfg}%
  \definecolor{cellbg}{Hsb}{220, \cellbgsat, 1.0}%
  \definecolor{lightgray}{gray}{0.80}
  %%%
  \setlength{\fboxrule}{0.4pt}%
  \setlength{\fboxsep}{3pt}%
  \newcommand{\cellwidth}{3em}%
  %%%
  \fcolorbox{white}{cellbg}{\parbox{\cellwidth}{\centering\color{cellfg}#1.#2}}
  }

\renewcommand{\cellnumVII}[2]{%
  \providecommand{\cellfg}{0.00}%
  \providecommand{\cellbgsat}{1.00}%
  \ifnum #1 = 4% 4th 14% quantile with 2 intervals.
    \ifnum #2 >  000 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.25}\else\fi%
    \ifnum #2 >  500 \renewcommand{\cellfg}{0.00}\renewcommand{\cellbgsat}{0.40}\else\fi%
  \fi
  \ifnum #1 = 5% 5th 14% quantile with 2 intervals.
    \ifnum #2 >  000 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.60}\else\fi%
    \ifnum #2 >  500 \renewcommand{\cellfg}{1.00}\renewcommand{\cellbgsat}{0.65}\else\fi%
  \fi
  %%%
  \definecolor{cellfg}{gray}{\cellfg}%
  \definecolor{cellbg}{Hsb}{220, \cellbgsat, 1.0}%
  \definecolor{lightgray}{gray}{0.80}
  %%%
  \setlength{\fboxrule}{0.4pt}%
  \setlength{\fboxsep}{3pt}%
  \newcommand{\cellwidth}{3em}%
  %%%
  \fcolorbox{white}{cellbg}{\parbox{\cellwidth}{\centering\color{cellfg}#1.#2}}
  }



\renewcommand{\bscellA}[2][0.09]{\bscell{#1}{\centering #2}}
\renewcommand{\bscellB}[2][0.09]{\bscell{#1}{~\\ \centering #2}}"""


def _fmt_cell(value: float, metric: str) -> str:
    """Format a float as \\cellnumX{int_part}{dec_part}."""
    macro = _METRIC_MACRO.get(metric, "cellnumI")
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "---"
    ndec = 2 if macro in _MACRO_2DEC else 3
    s = f"{value:.{ndec}f}"
    int_part, dec_part = s.split(".")
    return f"\\{macro}{{{int_part}}}{{{dec_part}}}"


def build_latex_table(per_run: dict[str, pd.DataFrame],
                       markers: dict[str, dict[str, str]]) -> str:
    means: dict[str, dict[str, float]] = {}
    for run in SOURCE_RUNS:
        df = per_run[run]
        means[run] = {m: df[m].mean() if m in df.columns else float("nan")
                      for m in METRIC_KEYS}

    def cell(run: str, metric: str) -> str:
        base = _fmt_cell(means[run][metric], metric)
        mk   = markers.get(metric, {}).get(run, "") if SHOW_SIG_MARKERS else ""
        return base + mk

    lines = []
    lines.append(r"\begin{table*}[tb]")
    lines.append(r"")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"")
    lines.append(r"\setlength{\tabcolsep}{2pt}")
    lines.append(r"\renewcommand{\arraystretch}{1.2}")
    lines.append(r"")
    lines.append(r"\begin{tabular}{@{} lc r cc r ccc r cc @{}}")
    lines.append(r"")
    lines.append(r"\toprule")
    lines.append(
        r"& \bscellA[0.08]{\bfseries Human \\ assessment \\[-5ex]} & \hspace{2em} &"
        "\n"
        r"\multicolumn{2}{c}{\bfseries Prompt quality} & &"
        "\n"
        r"\multicolumn{3}{c}{\bfseries Image quality (SBERT)} & &"
        "\n"
        r"\multicolumn{2}{c}{\bfseries Image quality (CLIP)}"
        "\n\\\\"
    )
    lines.append(r"")
    lines.append(r"\cmidrule(l@{1em}r@{1em}){4-5}")
    lines.append(r"\cmidrule(l@{1em}r@{1em}){7-9}")
    lines.append(r"\cmidrule(l@{0.5em}r@{0.5em}){11-12}")
    lines.append(r"")
    lines.append(
        r"\bscellA{~\\~\\ \raggedright\bfseries System} & \bscellA[0.08]{~\\~\\ {[}0; 2{]}} & &"
        "\n"
        r"\bscellA[0.11]{Concreteness \\~\\ {[}1; 5{]}} & \bscellA[0.12]{Imageability \\~\\ {[}1; 7{]}} & &"
        "\n"
        r"\bscellA{Interpret- \\ ability \\ {[}0; 1{]}} & \bscellA{Prompt \\ fidelity \\ {[}0; 1{]}} & \bscellA{Aspect \\ coverage \\ {[}0; 1{]}} & &"
        "\n"
        r"\bscellA{Prompt \\ fidelity \\ {[}0; 1{]}} & \bscellA{Aspect \\ coverage \\ {[}0; 1{]}}"
        "\n\\\\"
    )
    lines.append(r"")
    lines.append(r"\cmidrule(l@{0em}r@{0.5em}){1-2}")
    lines.append(r"\cmidrule(l@{0.5em}r@{0em}){4-12}")
    lines.append(r"\addlinespace[1pt]")
    lines.append(r"")

    for run in SOURCE_RUNS:
        label = RUN_LABELS.get(run, run)
        lines.append(
            f"{label} & {cell(run, 'human_score')} & &\n"
            f"{cell(run, 'concreteness_topk')} & {cell(run, 'imageability_topk')} & &\n"
            f"{cell(run, 'sbert_interpretability')} & {cell(run, 'sbert_prompt_fidelity')} & {cell(run, 'sbert_aspect_coverage')} & &\n"
            f"{cell(run, 'clip_prompt_fidelity')} & {cell(run, 'clip_aspect_coverage')}\n\\\\"
        )

    lines.append(r"\addlinespace[1pt]")
    lines.append(r"")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"")
    lines.append(
        r"\caption{Comparison of our image generation approach using aspect-aware prompts (row ``Ours'') "
        r"with Stable Diffusion 1.0 XL and 3.5 Medium using literal argument prompts "
        r"(rows ``SD~1.0'' and ``SD~3.5''). "
        r"The second column (Human assessment) shows the achieved ground truths scores---you may recall "
        r"the overall distribution of the ground truth scores in Table~\ref{table-annotation-scores-distribution}, "
        r"third column. The columns~3-9 show algorithmically measured quality indicators for both the "
        r"prompts and the images. Please note that the value ranges of the indicators vary in size according "
        r"to their original definition. The computation of the quality indicators is explained in the text.}"
    )
    lines.append(r"\label{table-performance-comparison}")
    lines.append(r"")
    lines.append(r"\end{table*}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    run_dirs = []
    missing  = []
    for name in SOURCE_RUNS:
        d = RUNS_ROOT / name
        if d.is_dir():
            run_dirs.append(d)
        else:
            missing.append(name)
    if missing:
        print(f"[WARN] Missing run directories (skipped): {missing}")
    if not run_dirs:
        print("No run directories found. Exiting.")
        return

    print("=== Collecting per-argument scores ===")
    per_run = collect_per_arg_scores(run_dirs)

    print("\n=== Computing significance tests ===")
    markers = significance_markers(per_run)

    # Print per-metric Wilcoxon + Holm results for transparency
    all_pairs = list(_combinations(SOURCE_RUNS, 2))
    pair_labels = [f"{a} vs {b}" for a, b in all_pairs]
    header = f"  {'Metric':<30}" + "".join(f"  {lbl:>22}" for lbl in pair_labels)
    print(f"\n{header}")
    print("  " + "-" * (len(header) - 2))
    for metric in METRIC_KEYS:
        results: list[tuple[float, float] | None] = []
        for run_a, run_b in all_pairs:
            df_a, df_b = per_run.get(run_a), per_run.get(run_b)
            if df_a is None or df_b is None or metric not in df_a.columns or metric not in df_b.columns:
                results.append(None)
            else:
                results.append(_wilcoxon_paired(df_a[metric], df_b[metric]))
        valid_raw = [pr[0] for pr in results if pr is not None]
        adj = _holm_adjust(valid_raw) if valid_raw else []
        adj_iter = iter(adj)
        cells = []
        for pr in results:
            if pr is None:
                cells.append(f"{'---':>28}")
            else:
                p, r = pr
                adj_p = next(adj_iter)
                sig = "*" if adj_p < SIG_THRESHOLD else " "
                cells.append(f"  p={p:.4f} adj={adj_p:.4f} r={r:.3f}{sig}")
        print(f"  {metric:<30}" + "".join(cells))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # CSV
    summary = build_summary_csv(per_run, markers)
    csv_path = OUTPUT_DIR / "results_table.csv"
    summary.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"\nSaved CSV: {csv_path}")

    # LaTeX macros (include once in your preamble or via \input)
    macros_path = OUTPUT_DIR / "results_table_macros.tex"
    macros_path.write_text(MACRO_DEFINITIONS)
    print(f"Saved macros: {macros_path}")

    # LaTeX main table
    latex = build_latex_table(per_run, markers)
    tex_path = OUTPUT_DIR / "results_table.tex"
    tex_path.write_text(latex)
    print(f"Saved LaTeX: {tex_path}")

    print("\n=== LaTeX table ===")
    print(latex)

    # Also print raw means for sanity check
    print("\n=== Mean values per run ===")
    rows = []
    for run in SOURCE_RUNS:
        df = per_run[run]
        row = {"System": RUN_LABELS.get(run, run)}
        for m in METRIC_KEYS:
            if m in df.columns:
                row[m] = f"{df[m].mean():.4f}"
            else:
                row[m] = "---"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

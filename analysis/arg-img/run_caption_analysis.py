"""
Comprehensive image annotation combining:

  1. Caption consistency  — pairwise SBERT cosine similarity across the 5 GPT
                            captions per image, averaged over all C(5,2)=10 pairs.

  2. Lexical scores       — concreteness (Brysbaert) and imageability (MRC) for:
                              * the original generation prompt
                              * each of the 5 captions  (then averaged)

  3. Human relevance      — mean, benevolent, and min aggregation from
                            data/derived/image_annotations_merged.jsonl
                            via analysis/touche_analysis/relevance_scoring.py

Output:
    analysis/touche_analysis/output/caption_analysis.jsonl   (one record/image)
    analysis/touche_analysis/output/caption_analysis.csv     (flat, for spreadsheets)

Usage:
    python analysis/touche_analysis/run_caption_analysis.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
RUNS_ROOT = Path("data/runs-submitted")
ANNOTATIONS_MERGED_JSONL = Path("data/derived/image_annotations_merged.jsonl")
CONCRETENESS_CSV = Path("data/concreteness/concreteness-scores.csv")
MRC_CSV = Path("data/imaginability/mrc_psycholinguistic_database.csv")
CANONICAL_ASPECTS_JSONL = Path("data/canonical/arguments_canonical.jsonl")
OUTPUT_DIR = Path("analysis/touche_analysis/output")

SBERT_MODEL_NAME = "all-MiniLM-L6-v2"
RELEVANCE_STRATEGIES = ["mean", "benevolent", "min"]

USE_EMBEDDING_CACHE = True
EMBEDDING_CACHE_DIR = Path("data/cache/embeddings/sbert")

# Caption sources to analyze. Each entry is (label, filename).
# "gpt" uses captions.jsonl (GPT-4o-mini batch), "llava" uses captions_llava.jsonl.
CAPTION_SOURCES = [
    ("gpt", "captions.jsonl"),
    ("llava", "captions_llava.jsonl"),
]


# ---------------------------------------------------------------------------
# Lexicon loading
# ---------------------------------------------------------------------------

def load_concreteness(path: Path = CONCRETENESS_CSV) -> dict[str, float]:
    from data.concreteness.load_concreteness import load_concreteness_lexicon
    return load_concreteness_lexicon(str(path))


def load_imageability(path: Path = MRC_CSV) -> dict[str, float]:
    """Load MRC imageability lexicon from the project's imaginability CSV."""
    df = pd.read_csv(path)
    df = df.rename(columns={"Word": "word", "Imageability": "imageability"})
    df["word"] = (
        df["word"].str.lower().str.replace("&", "", regex=False).str.strip()
    )
    df = df[df["imageability"] > 0]
    return dict(zip(df["word"], df["imageability"]))


# ---------------------------------------------------------------------------
# Phrase scoring helpers
# ---------------------------------------------------------------------------

def _score_phrase(phrase: str, lexicon: dict[str, float], get_score_fn) -> float | None:
    return get_score_fn(phrase, lexicon)


def score_concreteness(text: str, lexicon: dict[str, float]) -> tuple:
    """Returns (score, tokens_found, tokens_total)."""
    from data.concreteness.load_concreteness import get_concreteness_phrase_with_coverage
    return get_concreteness_phrase_with_coverage(text, lexicon)


def score_imageability(text: str, lexicon: dict[str, float]) -> tuple:
    """Returns (score, tokens_found, tokens_total)."""
    from data.imaginability.load_imaginability import get_imageability_phrase_with_coverage
    return get_imageability_phrase_with_coverage(text, lexicon)


def mean_or_none(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _aggregate_coverage(results: list[tuple]) -> tuple:
    """Sum tokens_found and tokens_total across a list of (score, found, total) tuples."""
    found = sum(r[1] for r in results)
    total = sum(r[2] for r in results)
    return found, total


# ---------------------------------------------------------------------------
# SBERT pairwise caption consistency
# ---------------------------------------------------------------------------

_sbert_model = None
_embedding_cache = None


def get_sbert():
    global _sbert_model
    if _sbert_model is None:
        from sentence_transformers import SentenceTransformer
        print(f"[SBERT] Loading {SBERT_MODEL_NAME}...")
        _sbert_model = SentenceTransformer(SBERT_MODEL_NAME)
    return _sbert_model


def get_cache():
    global _embedding_cache
    if _embedding_cache is None and USE_EMBEDDING_CACHE:
        from src.utils.embedding_cache import SBERTEmbeddingCache
        _embedding_cache = SBERTEmbeddingCache(EMBEDDING_CACHE_DIR)
    return _embedding_cache


def caption_consistency(captions: list[str]) -> float | None:
    """Average pairwise cosine similarity across all C(n,2) caption pairs."""
    valid = [c for c in captions if c]
    if len(valid) < 2:
        return None

    model = get_sbert()
    cache = get_cache()
    if cache is not None:
        embs = cache.encode(model, valid)
    else:
        embs = model.encode(valid, normalize_embeddings=True, show_progress_bar=False)

    sims = []
    for i, j in itertools.combinations(range(len(embs)), 2):
        sims.append(float(np.dot(embs[i], embs[j])))

    return float(np.mean(sims)) if sims else None


# ---------------------------------------------------------------------------
# Aspect coverage (best-sentence SBERT similarity)
# ---------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    """Split a caption into sentences using punctuation boundaries."""
    import re
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 5]


def compute_prompt_caption_similarity(
    prompt: str,
    captions: list[str | None],
    model,
    cache=None,
) -> float | None:
    """Mean SBERT cosine similarity between the prompt and each caption.

    Measures how faithfully the image generation followed the prompt.
    """
    valid_caps = [c for c in captions if c]
    if not prompt or not valid_caps:
        return None

    all_texts = [prompt] + valid_caps
    if cache is not None:
        embs = cache.encode(model, all_texts)
    else:
        embs = model.encode(all_texts, normalize_embeddings=True, show_progress_bar=False)

    prompt_emb = embs[0]
    cap_embs   = embs[1:]
    return float((cap_embs @ prompt_emb).mean())


def compute_prompt_aspect_similarity(
    prompt: str,
    aspects: list[str],
    model,
    cache=None,
) -> float | None:
    """Mean SBERT cosine similarity between the prompt and each canonical aspect.

    Unlike aspect_coverage (which searches caption sentences), this measures
    how semantically aligned the *generation prompt* itself is with the aspects —
    testing whether scenic rewriting moves the prompt closer to the intended concepts.
    """
    if not prompt or not aspects:
        return None

    all_texts = [prompt] + aspects
    if cache is not None:
        embs = cache.encode(model, all_texts)
    else:
        embs = model.encode(all_texts, normalize_embeddings=True, show_progress_bar=False)

    prompt_emb = embs[0]        # (dim,)
    asp_embs   = embs[1:]       # (n_aspects, dim)
    sims = asp_embs @ prompt_emb  # (n_aspects,)
    return float(sims.mean())


def compute_aspect_coverage(
    captions: list[str | None],
    aspects: list[str],
    model,
    cache=None,
) -> float | None:
    """Mean over aspects of the max-sentence SBERT similarity.

    For each aspect, find the caption sentence (across all 5 captions) with the
    highest cosine similarity to the aspect text.  Average those per-aspect
    best scores to get a single coverage value for the image.

    Parameters
    ----------
    captions : list of caption strings (may contain None)
    aspects  : list of aspect strings for this image's argument
    model    : SentenceTransformer instance
    cache    : optional SBERTEmbeddingCache
    """
    if not aspects:
        return None

    sentences = []
    for cap in captions:
        if cap:
            sentences.extend(split_sentences(cap))
    if not sentences:
        return None

    all_texts = sentences + aspects
    if cache is not None:
        embs = cache.encode(model, all_texts)
    else:
        embs = model.encode(all_texts, normalize_embeddings=True, show_progress_bar=False)

    sent_embs = embs[:len(sentences)]   # (n_sentences, dim)
    asp_embs  = embs[len(sentences):]   # (n_aspects,  dim)

    # sim_matrix[i, j] = cosine sim between aspect i and sentence j
    sim_matrix = asp_embs @ sent_embs.T  # (n_aspects, n_sentences)
    best_per_aspect = sim_matrix.max(axis=1)  # (n_aspects,)
    return float(best_per_aspect.mean())


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_captions_index(run_dir: Path, filename: str = "captions.jsonl") -> dict[str, list[str | None]]:
    """Return {image_id: [caption_0, ..., caption_4]}."""
    path = run_dir / filename
    if not path.exists():
        return {}
    index = {}
    for rec in load_jsonl(path):
        index[rec["image_id"]] = rec.get("captions", [])
    return index


def load_prompts_index(run_dir: Path) -> dict[str, str]:
    """Return {image_id: prompt_text}."""
    index = {}
    for rec in load_jsonl(run_dir / "results.jsonl"):
        index[rec["image_id"]] = rec.get("prompt", "")
    return index


def load_image_arg_index(run_dir: Path) -> dict[str, str]:
    """Return {image_id: argument_id}."""
    index = {}
    for rec in load_jsonl(run_dir / "results.jsonl"):
        index[rec["image_id"]] = rec["argument_id"]
    return index


def load_aspects_index(path: Path = CANONICAL_ASPECTS_JSONL) -> dict[str, list[str]]:
    """Return {argument_id: [aspect, ...]}."""
    index = {}
    for rec in load_jsonl(path):
        index[rec["argument_id"]] = rec.get("canonical_aspects", [])
    return index


def load_human_scores(
    path: Path = ANNOTATIONS_MERGED_JSONL,
) -> dict[str, dict[str, float]]:
    """
    Returns {normalized_image_id: {"mean": score, "benevolent": score}}.
    normalized_image_id format: "<team>/image/<filename>"
    """
    from analysis.touche_analysis.relevance_scoring import load_relevance_from_merged_jsonl

    result: dict[str, dict[str, float]] = {}
    for strategy in RELEVANCE_STRATEGIES:
        relevance = load_relevance_from_merged_jsonl(path, strategy=strategy)
        for (arg_id, image_id), score in relevance.items():
            result.setdefault(image_id, {})[strategy] = score
    return result


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------

def analyze_run(
    run_dir: Path,
    conc_lex: dict[str, float],
    imag_lex: dict[str, float],
    human_scores: dict[str, dict[str, float]],
    caption_source_label: str,
    caption_filename: str,
    image_arg_index: dict[str, str] | None = None,
    aspects_index: dict[str, list[str]] | None = None,
) -> list[dict]:
    run_name = run_dir.name
    prompts = load_prompts_index(run_dir)
    img_to_arg = image_arg_index or load_image_arg_index(run_dir)
    captions = load_captions_index(run_dir, caption_filename)

    if not captions:
        print(f"  [{run_name}] No {caption_filename} — skipping.", file=sys.stderr)
        return []

    records = []
    for image_id, caps in captions.items():
        prompt = prompts.get(image_id, "")

        # Normalized image ID (matches annotation format)
        normalized_id = f"{run_name}/image/{image_id}"

        # 1. Caption consistency (pairwise SBERT)
        consistency = caption_consistency(caps)

        # 2. Lexical scores — prompt
        if prompt:
            p_conc, p_conc_found, p_conc_total = score_concreteness(prompt, conc_lex)
            p_imag, p_imag_found, p_imag_total = score_imageability(prompt, imag_lex)
        else:
            p_conc = p_conc_found = p_conc_total = None
            p_imag = p_imag_found = p_imag_total = None

        # 3. Lexical scores — captions (per-caption then averaged)
        cap_conc_results = [score_concreteness(c, conc_lex) for c in caps if c]
        cap_imag_results = [score_imageability(c, imag_lex) for c in caps if c]

        captions_conc_mean = mean_or_none([r[0] for r in cap_conc_results])
        captions_imag_mean = mean_or_none([r[0] for r in cap_imag_results])

        cap_conc_found, cap_conc_total = _aggregate_coverage(cap_conc_results)
        cap_imag_found, cap_imag_total = _aggregate_coverage(cap_imag_results)

        # 4. Aspect-based SBERT metrics
        arg_id = img_to_arg.get(image_id)
        aspects = (aspects_index or {}).get(arg_id, []) if arg_id else []
        model = get_sbert()
        cache = get_cache()
        if aspects:
            asp_coverage      = compute_aspect_coverage(caps, aspects, model, cache=cache)
            prompt_asp_sim    = compute_prompt_aspect_similarity(prompt, aspects, model, cache=cache)
        else:
            asp_coverage   = None
            prompt_asp_sim = None
        prompt_caption_sim = compute_prompt_caption_similarity(prompt, caps, model, cache=cache)

        # 5. Human scores
        h = human_scores.get(normalized_id, {})

        records.append({
            "run": run_name,
            "caption_source": caption_source_label,
            "image_id": image_id,
            "normalized_image_id": normalized_id,
            "prompt": prompt,
            "captions": caps,
            # caption consistency
            "caption_consistency_sbert": consistency,
            # aspect-based SBERT metrics
            "aspect_coverage_sbert": asp_coverage,
            "prompt_aspect_similarity": prompt_asp_sim,
            "prompt_caption_similarity": prompt_caption_sim,
            # concreteness
            "prompt_concreteness": p_conc,
            "prompt_concreteness_tokens_found": p_conc_found,
            "prompt_concreteness_tokens_total": p_conc_total,
            "captions_concreteness_mean": captions_conc_mean,
            "captions_concreteness_tokens_found": cap_conc_found,
            "captions_concreteness_tokens_total": cap_conc_total,
            # imageability
            "prompt_imageability": p_imag,
            "prompt_imageability_tokens_found": p_imag_found,
            "prompt_imageability_tokens_total": p_imag_total,
            "captions_imageability_mean": captions_imag_mean,
            "captions_imageability_tokens_found": cap_imag_found,
            "captions_imageability_tokens_total": cap_imag_total,
            # human scores
            **{f"human_score_{s}": h.get(s) for s in RELEVANCE_STRATEGIES},
        })

    print(f"  [{run_name}][{caption_source_label}] {len(records)} images analyzed.")
    return records


# ---------------------------------------------------------------------------
# Correlation analysis
# ---------------------------------------------------------------------------

AUTO_SCORE_COLS = [
    "caption_consistency_sbert",
    "aspect_coverage_sbert",
    "prompt_aspect_similarity",
    "prompt_caption_similarity",
    "prompt_concreteness",
    "captions_concreteness_mean",
    "prompt_imageability",
    "captions_imageability_mean",
]


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Pearson and Spearman correlations between every automatic score
    and every human score strategy, restricted to rows where both values exist.

    Returns a DataFrame with columns:
        auto_score, human_score, n, pearson_r, pearson_p, spearman_r, spearman_p
    """
    human_cols = [f"human_score_{s}" for s in RELEVANCE_STRATEGIES]
    rows = []

    for auto_col in AUTO_SCORE_COLS:
        if auto_col not in df.columns:
            continue
        for human_col in human_cols:
            if human_col not in df.columns:
                continue

            paired = df[[auto_col, human_col]].dropna()
            n = len(paired)
            if n < 3:
                continue

            pr, pp = pearsonr(paired[auto_col], paired[human_col])
            sr, sp = spearmanr(paired[auto_col], paired[human_col])

            rows.append({
                "auto_score":  auto_col,
                "human_score": human_col,
                "n":           n,
                "pearson_r":   round(pr, 4),
                "pearson_p":   round(pp, 4),
                "spearman_r":  round(sr, 4),
                "spearman_p":  round(sp, 4),
            })

    return pd.DataFrame(rows)


def print_correlations(corr_df: pd.DataFrame, label: str = "") -> None:
    if corr_df.empty:
        print("  No correlations computed (insufficient paired data).")
        return

    header = f"=== Correlations{': ' + label if label else ''} ==="
    print(f"\n{header}")
    print(f"  {'auto_score':<32} {'human_score':<22} {'n':>5}  "
          f"{'pearson_r':>10} {'p':>8}  {'spearman_r':>10} {'p':>8}")
    print("  " + "-" * 100)
    for _, row in corr_df.iterrows():
        print(
            f"  {row['auto_score']:<32} {row['human_score']:<22} {int(row['n']):>5}  "
            f"{row['pearson_r']:>10.4f} {row['pearson_p']:>8.4f}  "
            f"{row['spearman_r']:>10.4f} {row['spearman_p']:>8.4f}"
        )


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_outputs(all_records: list[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_dir / "caption_analysis.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")
    print(f"Saved JSONL: {jsonl_path}  ({len(all_records)} records)")

    # Flat CSV — exclude the full captions list
    flat = []
    for rec in all_records:
        row = {k: v for k, v in rec.items() if k != "captions"}
        flat.append(row)

    csv_path = output_dir / "caption_analysis.csv"
    pd.DataFrame(flat).to_csv(csv_path, index=False)
    print(f"Saved CSV:  {csv_path}")

    # Correlation tables — one pooled, one per caption source
    df = pd.DataFrame(flat)
    corr_all = compute_correlations(df)
    if not corr_all.empty:
        corr_path = output_dir / "caption_analysis_correlations.csv"
        corr_all.to_csv(corr_path, index=False)
        print(f"Saved correlations: {corr_path}")

    for source, grp in df.groupby("caption_source"):
        corr = compute_correlations(grp)
        if not corr.empty:
            p = output_dir / f"caption_analysis_correlations_{source}.csv"
            corr.to_csv(p, index=False)
            print(f"Saved correlations [{source}]: {p}")


def print_summary(all_records: list[dict]) -> None:
    if not all_records:
        print("No records to summarize.")
        return

    df = pd.DataFrame(all_records)
    numeric_cols = [
        "caption_consistency_sbert",
        "prompt_concreteness", "captions_concreteness_mean",
        "prompt_imageability", "captions_imageability_mean",
        *[f"human_score_{s}" for s in RELEVANCE_STRATEGIES],
    ]
    existing = [c for c in numeric_cols if c in df.columns]

    print("\n=== Summary (mean ± std per run × caption source) ===")
    group_cols = [c for c in ["run", "caption_source"] if c in df.columns]
    for group_key, grp in df.groupby(group_cols):
        label = " | ".join(str(k) for k in (group_key if isinstance(group_key, tuple) else (group_key,)))
        print(f"\n  [{label}]  n={len(grp)}")
        for col in existing:
            vals = grp[col].dropna()
            if vals.empty:
                print(f"    {col:<40}  N/A")
            else:
                print(f"    {col:<40}  {vals.mean():.4f} ± {vals.std():.4f}")

    print("\n=== Lexicon coverage (tokens found / tokens total) ===")
    coverage_pairs = [
        ("prompt_concreteness",  "prompt_concreteness_tokens_found",   "prompt_concreteness_tokens_total"),
        ("captions_concreteness","captions_concreteness_tokens_found",  "captions_concreteness_tokens_total"),
        ("prompt_imageability",  "prompt_imageability_tokens_found",    "prompt_imageability_tokens_total"),
        ("captions_imageability","captions_imageability_tokens_found",  "captions_imageability_tokens_total"),
    ]
    for group_key, grp in df.groupby(group_cols):
        label = " | ".join(str(k) for k in (group_key if isinstance(group_key, tuple) else (group_key,)))
        print(f"\n  [{label}]")
        for name, found_col, total_col in coverage_pairs:
            if found_col not in grp.columns or total_col not in grp.columns:
                continue
            found = grp[found_col].sum()
            total = grp[total_col].sum()
            ratio = found / total if total > 0 else float("nan")
            print(f"    {name:<28}  {int(found):>6} / {int(total):>6} tokens  ({ratio:.1%})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading lexicons...")
    conc_lex = load_concreteness()
    imag_lex = load_imageability()
    print(f"  Concreteness: {len(conc_lex)} entries")
    print(f"  Imageability: {len(imag_lex)} entries")

    print("Loading human scores...")
    human_scores = load_human_scores()
    print(f"  Human score entries: {len(human_scores)}")

    print("Loading canonical aspects...")
    aspects_index = load_aspects_index()
    print(f"  {len(aspects_index)} arguments with aspects")

    run_dirs = sorted(d for d in RUNS_ROOT.iterdir() if d.is_dir())
    if not run_dirs:
        print(f"No run directories found in {RUNS_ROOT}", file=sys.stderr)
        sys.exit(1)

    all_records = []
    for run_dir in run_dirs:
        img_to_arg = load_image_arg_index(run_dir)
        for source_label, source_file in CAPTION_SOURCES:
            print(f"\nAnalyzing run: {run_dir.name}  source: {source_label}")
            records = analyze_run(
                run_dir, conc_lex, imag_lex, human_scores,
                caption_source_label=source_label,
                caption_filename=source_file,
                image_arg_index=img_to_arg,
                aspects_index=aspects_index,
            )
            all_records.extend(records)

    print(f"\nTotal records: {len(all_records)}")
    print_summary(all_records)

    # Correlation analysis — pooled and per caption source
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "captions"} for r in all_records])
    corr_all = compute_correlations(df)
    print_correlations(corr_all, label="all sources pooled")

    for source, grp in df.groupby("caption_source"):
        corr = compute_correlations(grp)
        print_correlations(corr, label=source)

    save_outputs(all_records, OUTPUT_DIR)

    cache = get_cache()
    if cache is not None:
        n = cache.flush()
        if n:
            print(f"[EmbeddingCache] Flushed {n} shard(s) to {EMBEDDING_CACHE_DIR}")


if __name__ == "__main__":
    main()

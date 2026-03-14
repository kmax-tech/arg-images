"""
Create new run directories for baselines where images are re-ranked by
SBERT cosine similarity between the mean LLaVA description and the
generation prompt (SBERT_prompt-desc).

Captions are read from data/runs-submitted/aspect-aware/captions_llava.jsonl.
If that file does not exist, the script raises an error.

New run dirs:
  data/runs-submitted/imagebaseline1.0-sbert-desc-prompt/
  data/runs-submitted/imagebaseline3.5-sbert-desc-prompt/

Usage:
    python analysis/touche_analysis/create_sbert_desc_prompt_runs.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sentence_transformers import SentenceTransformer

from src.utils.embedding_cache import SBERTEmbeddingCache

RUNS_ROOT       = Path("data/runs-submitted")
ARGVIS_DIR      = RUNS_ROOT / "aspect-aware"
CAPTIONS_FILE   = ARGVIS_DIR / "captions_llava.jsonl"
SBERT_MODEL     = "all-MiniLM-L6-v2"
EMBEDDING_CACHE = Path("data/cache/embeddings/sbert")
SOURCE_RUNS     = ["aspect-aware", "imagebaseline1.0", "imagebaseline3.5"]
ARG_IDS_TO_EXCLUDE: set[str] = set()


def load_captions() -> dict[str, list[str]]:
    if not CAPTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Captions file not found: {CAPTIONS_FILE}\n"
            f"Run experiments/run_image_captioning_llava.py first."
        )
    idx = {}
    with CAPTIONS_FILE.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                idx[r["image_id"]] = r.get("captions", [])
    print(f"Loaded {len(idx)} image captions from {CAPTIONS_FILE}")
    return idx


def rerank(
    records: list[dict],
    captions_map: dict[str, list[str]],
    model: SentenceTransformer,
    cache: SBERTEmbeddingCache,
    arg_ids_to_exclude: set[str] | frozenset[str] = frozenset(),
) -> list[dict]:
    by_arg: dict[str, list[dict]] = {}
    for r in records:
        by_arg.setdefault(r["argument_id"], []).append(r)

    reranked = []
    for arg_id, items in by_arg.items():
        if arg_id in arg_ids_to_exclude:
            continue
        scored = []
        for item in items:
            caps   = [c for c in captions_map.get(item["image_id"], []) if c]
            prompt = item.get("prompt", "")
            if not caps or not prompt:
                scored.append((item, 0.0))
                continue
            embs       = cache.encode(model, [prompt] + caps, normalize=True)
            prompt_emb = embs[0]
            cap_embs   = embs[1:]
            scored.append((item, float((cap_embs @ prompt_emb).mean())))

        scored.sort(key=lambda x: x[1], reverse=True)
        for rank, (item, _) in enumerate(scored, start=1):
            reranked.append({**item, "rank": rank})

    return reranked


def main() -> None:
    captions_map = load_captions()

    print(f"Loading SBERT ({SBERT_MODEL})...")
    model = SentenceTransformer(SBERT_MODEL)
    cache = SBERTEmbeddingCache(EMBEDDING_CACHE)

    for source_name in SOURCE_RUNS:
        source_dir  = RUNS_ROOT / source_name
        target_name = f"{source_name}-sbert-desc-prompt"
        target_dir  = RUNS_ROOT / target_name

        print(f"\n── {source_name} → {target_name} ──")
        target_dir.mkdir(exist_ok=True)

        # Symlink image directory and captions
        for name, src in [("image", source_dir / "image"),
                           ("captions_llava.jsonl", CAPTIONS_FILE)]:
            tgt = target_dir / name
            if tgt.exists() or tgt.is_symlink():
                tgt.unlink()
            tgt.symlink_to(src.resolve())
            print(f"  Symlinked: {name}")

        # Load, re-rank, write
        with (source_dir / "results.jsonl").open() as f:
            records = [json.loads(line) for line in f if line.strip()]

        reranked = rerank(records, captions_map, model, cache,
                          arg_ids_to_exclude=ARG_IDS_TO_EXCLUDE)

        out_path = target_dir / "results.jsonl"
        with out_path.open("w") as f:
            for r in sorted(reranked, key=lambda x: (x["argument_id"], x["rank"])):
                f.write(json.dumps(r) + "\n")
        print(f"  Written: {out_path}  ({len(reranked)} records)")

    n = cache.flush()
    if n:
        print(f"\nFlushed {n} SBERT cache shard(s) to {EMBEDDING_CACHE}")


if __name__ == "__main__":
    main()

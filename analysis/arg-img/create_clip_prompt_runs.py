"""
Create new run directories where images are re-ranked by CLIP cosine similarity
between the image and the generation prompt (CLIP_prompt-image).

This is the ranking procedure described in the paper: for each argument, the
five generated images are ordered by CLIP(image, prompt) similarity.

For each source run:
  - image/ directory is symlinked (not copied)
- captions_llava.jsonl / captions.jsonl are symlinked if present
  - results.jsonl is rewritten with updated ranks

New run dirs:
  data/runs-submitted/aspect-aware-clip-prompt/
  data/runs-submitted/imagebaseline1.0-clip-prompt/
  data/runs-submitted/imagebaseline3.5-clip-prompt/

Usage:
    python analysis/touche_analysis/create_clip_prompt_runs.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

RUNS_ROOT   = Path("data/runs-submitted")
CLIP_MODEL  = "ViT-B/32"
CLIP_DEVICE = "cpu"
CACHE_DIR   = Path("data/cache/embeddings/clip")

SOURCE_RUNS = ["aspect-aware", "imagebaseline1.0", "imagebaseline3.5"]
ARG_IDS_TO_EXCLUDE: set[str] = set()


def load_results(run_dir: Path) -> list[dict]:
    with (run_dir / "results.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


def rerank_by_clip_prompt(
    records: list[dict],
    clip_model,
    preprocess,
    cache,
    image_dir: Path,
    device: str,
    arg_ids_to_exclude: set[str] | frozenset[str] = frozenset(),
) -> list[dict]:
    """Re-rank images per argument by CLIP(image, prompt) similarity."""

    by_arg: dict[str, list[dict]] = {}
    for r in records:
        by_arg.setdefault(r["argument_id"], []).append(r)

    reranked = []
    for arg_id, items in by_arg.items():
        if arg_id in arg_ids_to_exclude:
            continue
        scored = []
        for item in items:
            prompt = item.get("prompt", "")
            img_path = image_dir / item["image_id"]
            if not prompt or not img_path.exists():
                scored.append((item, 0.0))
                continue
            try:
                prompt_emb = cache.encode_text(
                    clip_model, prompt, device, model_name=CLIP_MODEL
                )
                img_emb = cache.encode_image(
                    clip_model, preprocess, img_path, device, model_name=CLIP_MODEL
                )
                sim = float(np.dot(img_emb, prompt_emb))
            except Exception as e:
                print(f"  [CLIP] {item['image_id']}: {e}", file=sys.stderr)
                sim = 0.0
            scored.append((item, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        for rank, (item, _) in enumerate(scored, start=1):
            reranked.append({**item, "rank": rank})

    return reranked


def main() -> None:
    import clip
    from src.utils.embedding_cache import CLIPEmbeddingCache

    print(f"Loading CLIP ({CLIP_MODEL}) on {CLIP_DEVICE}...")
    clip_model, preprocess = clip.load(CLIP_MODEL, device=CLIP_DEVICE)
    clip_model.eval()
    cache = CLIPEmbeddingCache(CACHE_DIR)

    for source_name in SOURCE_RUNS:
        source_dir  = RUNS_ROOT / source_name
        target_name = f"{source_name}-clip-prompt"
        target_dir  = RUNS_ROOT / target_name

        print(f"\n── {source_name} → {target_name} ──")
        target_dir.mkdir(exist_ok=True)

        # Symlink image directory
        src_image = source_dir / "image"
        tgt_image = target_dir / "image"
        if tgt_image.exists() or tgt_image.is_symlink():
            tgt_image.unlink()
        tgt_image.symlink_to(src_image.resolve())
        print(f"  Symlinked: image/ → {src_image.resolve()}")

        # Symlink captions if present
        for fname in ("captions_llava.jsonl", "captions.jsonl"):
            src_cap = source_dir / fname
            tgt_cap = target_dir / fname
            if src_cap.exists():
                if tgt_cap.exists() or tgt_cap.is_symlink():
                    tgt_cap.unlink()
                tgt_cap.symlink_to(src_cap.resolve())
                print(f"  Symlinked: {fname}")

        # Re-rank and write new results.jsonl
        records  = load_results(source_dir)
        reranked = rerank_by_clip_prompt(
            records, clip_model, preprocess, cache,
            image_dir=src_image, device=CLIP_DEVICE,
            arg_ids_to_exclude=ARG_IDS_TO_EXCLUDE,
        )

        out_path = target_dir / "results.jsonl"
        with out_path.open("w") as f:
            for r in sorted(reranked, key=lambda x: (x["argument_id"], x["rank"])):
                f.write(json.dumps(r) + "\n")
        print(f"  Written: {out_path}  ({len(reranked)} records)")

    n = cache.flush()
    if n:
        print(f"\nFlushed {n} CLIP cache shard(s) to {CACHE_DIR}")

    print("\nDone. New runs:")
    for name in SOURCE_RUNS:
        print(f"  data/runs-submitted/{name}-clip-prompt/")


if __name__ == "__main__":
    main()

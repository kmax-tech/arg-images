"""
Standalone CLIP similarity helpers for the touche analysis scripts.

Two metrics per run:
  clip_prompt_fidelity  — CLIP(prompt, image):   did the image generation follow the prompt?
  clip_aspect_coverage  — CLIP(aspect, image):   does the image depict the intended aspects?
                       (mean over canonical aspects per image, then mean over images)

Both use CLIPEmbeddingCache so embeddings are persisted to
data/cache/embeddings/clip/ and reused across runs.
"""

import json
import sys
from pathlib import Path

import numpy as np

CLIP_MODEL_NAME = "ViT-B/32"
CLIP_DEVICE     = "cpu"
CLIP_CACHE_DIR  = Path("data/cache/embeddings/clip")


def _load_clip(device: str = CLIP_DEVICE):
    import clip
    model, preprocess = clip.load(CLIP_MODEL_NAME, device=device)
    model.eval()
    return model, preprocess


def _get_cache():
    from src.utils.embedding_cache import CLIPEmbeddingCache
    return CLIPEmbeddingCache(CLIP_CACHE_DIR)


# ---------------------------------------------------------------------------
# Per-run aggregation
# ---------------------------------------------------------------------------

def clip_prompt_fidelity_mean(
    run_dir: Path,
    clip_model,
    preprocess,
    cache,
    device: str = CLIP_DEVICE,
    arg_ids_to_exclude: set[str] = frozenset(),
) -> float | None:
    """Mean CLIP cosine similarity between each generation prompt and its image (CLIP_prompt-image)."""
    image_dir = run_dir / "image"
    scores = []

    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            rec    = json.loads(line)
            if rec.get("argument_id") in arg_ids_to_exclude:
                continue
            prompt = rec.get("prompt", "")
            img_path = image_dir / rec["image_id"]
            if not prompt or not img_path.exists():
                continue
            try:
                img_emb = cache.encode_image(
                    clip_model, preprocess, img_path, device, model_name=CLIP_MODEL_NAME
                )
                txt_emb = cache.encode_text(
                    clip_model, prompt, device, model_name=CLIP_MODEL_NAME
                )
                scores.append(float(np.dot(img_emb, txt_emb)))
            except Exception as e:
                print(f"  [CLIP] {rec['image_id']}: {e}", file=sys.stderr)

    return float(np.mean(scores)) if scores else None


def clip_aspect_coverage_mean(
    run_dir: Path,
    aspects_index: dict,
    clip_model,
    preprocess,
    cache,
    device: str = CLIP_DEVICE,
    arg_ids_to_exclude: set[str] = frozenset(),
) -> float | None:
    """Mean CLIP cosine similarity between each canonical aspect and its image (CLIP_aspect-image).

    For each image: encode all aspects, compute similarity to image embedding,
    take mean over aspects.  Then take mean over images.
    """
    image_dir = run_dir / "image"

    # Build image_id → argument_id index
    img_to_arg: dict[str, str] = {}
    with (run_dir / "results.jsonl").open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec["argument_id"] not in arg_ids_to_exclude:
                    img_to_arg[rec["image_id"]] = rec["argument_id"]

    scores = []
    for image_id, arg_id in img_to_arg.items():
        aspects = aspects_index.get(arg_id, [])
        img_path = image_dir / image_id
        if not aspects or not img_path.exists():
            continue
        try:
            img_emb = cache.encode_image(
                clip_model, preprocess, img_path, device, model_name=CLIP_MODEL_NAME
            )
            asp_embs = cache.encode_texts_batch(
                clip_model, aspects, device, model_name=CLIP_MODEL_NAME
            )
            scores.append(float((asp_embs @ img_emb).mean()))
        except Exception as e:
            print(f"  [CLIP] {image_id}: {e}", file=sys.stderr)

    return float(np.mean(scores)) if scores else None


# ---------------------------------------------------------------------------
# Convenience: compute both metrics for all runs at once
# ---------------------------------------------------------------------------

def compute_clip_metrics(run_dirs: list[Path], aspects_index: dict, device: str = CLIP_DEVICE,
                         arg_ids_to_exclude: set[str] = frozenset()) -> dict[str, dict]:
    """Return {run_name: {"clip_prompt_fidelity": float, "clip_aspect_coverage": float}}."""
    print(f"[CLIP] Loading {CLIP_MODEL_NAME} on {device}...")
    clip_model, preprocess = _load_clip(device)
    cache = _get_cache()

    results = {}
    for run_dir in run_dirs:
        run = run_dir.name
        print(f"  [CLIP] Scoring {run}...")
        results[run] = {
            "clip_prompt_fidelity": clip_prompt_fidelity_mean(
                run_dir, clip_model, preprocess, cache, device,
                arg_ids_to_exclude=arg_ids_to_exclude,
            ),
            "clip_aspect_coverage": clip_aspect_coverage_mean(
                run_dir, aspects_index, clip_model, preprocess, cache, device,
                arg_ids_to_exclude=arg_ids_to_exclude,
            ),
        }

    n = cache.flush()
    if n:
        print(f"[CLIP] Flushed {n} cache shard(s) to {CLIP_CACHE_DIR}")

    return results

from pathlib import Path
from typing import Tuple, Any, List, Dict

from tqdm import tqdm
from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.utils.data_utils import get_field
from src.utils.image_utils import resolve_image_path
from src.utils.argument_image_data import load_canonical_argument_map, resolve_canonical_row
from src.utils.embedding_cache import CLIPEmbeddingCache


CLIP_CACHE = CLIPEmbeddingCache()


@register_stage("clip_embeddings")
class CLIPEmbeddingStage(PipelineStage):
    """
    Computes CLIP embeddings for canonical merged annotation rows.

    Input row contract:
        - argument_id
        - image_id
        - team (optional filter)

    Outputs:
        <stage_dir>/embeddings/image_embeddings.npy
        <stage_dir>/embeddings/text_embeddings.npy (optional)
        <stage_dir>/embeddings/index.json

    Adds to each item:
        - clip_image_index
        - claim
        - canonical_aspects
    """

    def run(
        self,
        model: Any,
        data: List[dict],
        cfg: Any,
        artifacts: dict,
        stage_cfg: Any
    ) -> Tuple[dict, dict, Any]:
        import numpy as np
        import clip

        if not data:
            return {}, {}, []

        # -----------------------
        # 2. Config
        # -----------------------
        co = (stage_cfg.config_override or {}) if stage_cfg else {}
        device = co.get("device", "cpu")
        model_name = co.get("clip_model_name", "ViT-B/32")
        text_field = co.get("text_field", None)
        base_image_dir = Path(co.get("base_image_dir", "data/runs-submitted"))
        team_filter = co.get("team")
        aspects_field = co.get("aspects_field", "canonical_aspects")
        canonical_arguments_path = co.get(
            "canonical_arguments_path", "data/canonical/arguments_canonical.jsonl"
        )

        print(f"🎨 CLIP Config: model={model_name}, device={device}")
        print(f"📁 Base image dir: {base_image_dir}")
        if text_field:
            print(f"📝 Text field: {text_field}")
        if team_filter:
            print(f"🏷 Team filter: {team_filter}")

        canonical_map = load_canonical_argument_map(canonical_arguments_path)
        if not canonical_map:
            raise ValueError(
                "canonical_arguments_path is required and must contain argument records."
            )

        # -----------------------
        # 3. Load CLIP
        # -----------------------
        clip_model, preprocess = clip.load(model_name, device=device)
        clip_model.eval()

        cache = CLIP_CACHE

        # -----------------------
        # 4. Compute embeddings
        # -----------------------
        image_embeddings = []
        text_embeddings = []
        index_map = []

        # Collect all unique aspects first so we can encode them once
        all_aspects_seen: List[str] = []
        aspect_to_index: Dict[str, int] = {}

        metrics = {
            "images_encoded": 0,
            "texts_encoded": 0,
            "aspects_encoded": 0,
            "entries_processed": 0,
            "failed": 0,
            "image_cache_hits": 0,
            "text_cache_hits": 0,
        }

        # First pass: resolve rows, encode images, collect aspects
        resolved_rows = []
        for i, item in enumerate(tqdm(data, desc="Computing CLIP embeddings")):
            if team_filter and item.get("team") != team_filter:
                continue

            normalized = resolve_canonical_row(
                item=item,
                idx=i,
                canonical_map=canonical_map,
                aspects_field=aspects_field,
            )
            argument_id = normalized["argument_id"]
            image_id = normalized["image_id"]
            claim = normalized["claim"]
            aspects = normalized["canonical_aspects"]

            img_path, err = resolve_image_path(base_image_dir, image_id)
            if err or img_path is None:
                print(f"⚠️ {err}")
                metrics["failed"] += 1
                continue

            # Encode optional text once per entry
            text_idx = None
            if text_field:
                if text_field == "claim":
                    text_val = claim
                else:
                    text_val = get_field(item, text_field)
                if text_val:
                    try:
                        txt_emb = cache.encode_text(
                            clip_model, str(text_val), device, model_name=model_name,
                        )
                        text_idx = len(text_embeddings)
                        text_embeddings.append(txt_emb)
                        metrics["texts_encoded"] += 1
                    except Exception as e:
                        print(f"❌ Text encoding failed for {argument_id}: {e}")

            try:
                img_emb = cache.encode_image(
                    clip_model, preprocess, img_path, device, model_name=model_name,
                )
                img_idx = len(image_embeddings)
                image_embeddings.append(img_emb)
                item["clip_image_index"] = img_idx
                item["claim"] = claim
                item[aspects_field] = aspects
                metrics["images_encoded"] += 1

                index_map.append({
                    "argument_id": argument_id,
                    "team": item.get("team"),
                    "run_id": item.get("run_id"),
                    "image_key": image_id,
                    "image_id": image_id,
                    "image_path": str(img_path),
                    "image_index": img_idx,
                    "text_index": text_idx
                })

                # Collect unique aspects for batch encoding
                if isinstance(aspects, list):
                    for asp in aspects:
                        asp_str = str(asp)
                        if asp_str not in aspect_to_index:
                            aspect_to_index[asp_str] = len(all_aspects_seen)
                            all_aspects_seen.append(asp_str)

                resolved_rows.append(item)

            except Exception as e:
                print(f"❌ Image encoding failed for {argument_id}/{image_id}: {e}")
                metrics["failed"] += 1

            metrics["entries_processed"] += 1

        # Second pass: encode all unique aspect strings via cache
        print(f"📝 Encoding {len(all_aspects_seen)} unique aspect strings...")
        aspect_embs = cache.encode_texts_batch(
            clip_model, all_aspects_seen, device, model_name=model_name,
        )
        metrics["aspects_encoded"] = len(all_aspects_seen)

        # -----------------------
        # 5. Build artifacts
        # -----------------------
        print(f"\n✅ Encoded {metrics['images_encoded']} images, {metrics['aspects_encoded']} unique aspects "
              f"from {metrics['entries_processed']} entries")

        # Flush cache to persist new embeddings
        n_flushed = cache.flush()
        if n_flushed:
            print(f"💾 Flushed {n_flushed} CLIP embedding cache shards")
        cache_stats = cache.stats()
        print(f"📊 Cache stats: {cache_stats}")

        if not image_embeddings:
            print("⚠️ No images were encoded!")
            return metrics, {}, data

        image_embeddings = np.array(image_embeddings, dtype=np.float32)
        text_embeddings_arr = None
        if text_embeddings:
            text_embeddings_arr = np.array(text_embeddings, dtype=np.float32)

        artifacts_out = {
            "clip_image_embeddings": image_embeddings,
            "clip_index": index_map,
            "clip_cache_stats": cache_stats,
        }

        if text_embeddings_arr is not None:
            artifacts_out["clip_text_embeddings"] = text_embeddings_arr

        aspect_embeddings_list = [aspect_embs[j] for j in range(len(all_aspects_seen))]
        if aspect_embeddings_list:
            asp_arr = np.array(aspect_embeddings_list, dtype=np.float32)
            artifacts_out["clip_aspect_text_embeddings"] = asp_arr
            artifacts_out["clip_aspect_index"] = aspect_to_index
            print(f"💾 Stored aspect text embeddings: shape={asp_arr.shape}")

        return metrics, artifacts_out, data

from typing import Tuple, Any, List

from tqdm import tqdm
from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.utils.stage_utils import get_item_id


@register_stage("clip_aspect_similarity")
class CLIPAspectSimilarityStage(PipelineStage):
    """
    Computes multimodal CLIP cosine similarity between image embeddings
    and canonical aspect text embeddings.

    Requires prior clip_embeddings stage to populate:
      - artifacts["clip_image_embeddings"]
      - item["clip_image_index"]
      - item["canonical_aspects"] (or configured aspects_field)

    If the clip_embeddings stage also produced:
      - artifacts["clip_aspect_text_embeddings"] / artifacts["clip_aspect_index"]
        → aspect embeddings reused directly (no re-encoding)
      - artifacts["clip_text_embeddings"] / artifacts["clip_index"]
        → claim-image similarity is also computed and stored in
          artifacts["clip_claim_similarity_results"]
    """

    def run(
        self,
        model: Any,
        data: List[dict],
        cfg: Any,
        artifacts: dict,
        stage_cfg: Any,
    ) -> Tuple[dict, dict, Any]:
        import numpy as np
        import torch
        import clip

        if not data:
            return {}, {}, []

        co = (stage_cfg.config_override or {}) if stage_cfg else {}
        device = co.get("device", "cpu")
        model_name = co.get("clip_model_name", "ViT-B/32")
        aspects_field = co.get("aspects_field", "canonical_aspects")
        image_index_field = co.get("image_index_field", "clip_image_index")

        image_embeddings_artifact = artifacts.get("clip_image_embeddings")
        if image_embeddings_artifact is None:
            raise ValueError(
                "Missing artifact 'clip_image_embeddings'. "
                "Ensure clip_aspect_similarity depends on clip_embeddings."
            )

        print(f"[CLIPAspectSimilarity] clip_model={model_name}, device={device}")
        print(f"[CLIPAspectSimilarity] aspects_field={aspects_field}")

        if isinstance(image_embeddings_artifact, str):
            image_embeddings = np.load(image_embeddings_artifact)
        else:
            image_embeddings = image_embeddings_artifact

        # Build image_index → text_index lookup for claim similarity
        # (populated when clip_embeddings ran with text_field="claim")
        clip_text_embeddings = artifacts.get("clip_text_embeddings")
        clip_index = artifacts.get("clip_index", [])
        img_to_text_idx = {}
        if clip_text_embeddings is not None and clip_index:
            if isinstance(clip_text_embeddings, str):
                clip_text_embeddings = np.load(clip_text_embeddings)
            img_to_text_idx = {
                int(entry["image_index"]): int(entry["text_index"])
                for entry in clip_index
                if entry.get("text_index") is not None
            }
            print(f"[CLIPAspectSimilarity] Claim embeddings available: "
                  f"{len(img_to_text_idx)} image→claim pairs")

        # Use pre-computed aspect text embeddings if available from the embedder stage
        precomputed_aspect_embs = artifacts.get("clip_aspect_text_embeddings")
        precomputed_aspect_index = artifacts.get("clip_aspect_index")  # {aspect_str: int}

        if precomputed_aspect_embs is not None and precomputed_aspect_index is not None:
            if isinstance(precomputed_aspect_embs, str):
                precomputed_aspect_embs = np.load(precomputed_aspect_embs)
            print(f"[CLIPAspectSimilarity] Using pre-computed aspect embeddings: "
                  f"shape={precomputed_aspect_embs.shape}, {len(precomputed_aspect_index)} unique aspects")
            clip_model = None

            def encode_text(text: str):
                idx = precomputed_aspect_index.get(text)
                if idx is None:
                    raise KeyError(f"Aspect not found in pre-computed index: '{text}'")
                return precomputed_aspect_embs[idx]
        else:
            print("[CLIPAspectSimilarity] No pre-computed aspect embeddings found; encoding on-the-fly.")
            clip_model, _ = clip.load(model_name, device=device)
            clip_model.eval()
            text_cache = {}

            @torch.no_grad()
            def encode_text(text: str):
                if text not in text_cache:
                    tokens = clip.tokenize([text]).to(device)
                    emb = clip_model.encode_text(tokens)
                    emb /= emb.norm(dim=-1, keepdim=True)
                    text_cache[text] = emb.cpu().numpy()[0]
                return text_cache[text]

        all_results = []
        claim_results = []
        metrics = {
            "total_pairs": 0,
            "successful": 0,
            "failed": 0,
            "avg_similarity": 0.0,
            "claim_pairs": 0,
        }
        similarity_sum = 0.0

        for i, item in enumerate(tqdm(data, desc="CLIP aspect similarity")):
            item_id = get_item_id(item, i)
            image_idx = item.get(image_index_field)
            aspects = item.get(aspects_field, [])

            if image_idx is None or not isinstance(aspects, list) or not aspects:
                continue

            try:
                img_emb = image_embeddings[int(image_idx)]
            except Exception as e:
                print(f"[CLIPAspectSimilarity] Invalid image index for {item_id}: {e}")
                metrics["failed"] += len(aspects)
                metrics["total_pairs"] += len(aspects)
                continue

            item_results = []
            image_key = item.get("image_id", item.get("image_key", ""))

            for aspect in aspects:
                metrics["total_pairs"] += 1
                try:
                    txt_emb = encode_text(str(aspect))
                    similarity = float(np.dot(img_emb, txt_emb))

                    result = {
                        "id": item_id,
                        "argument_id": item_id,
                        "image_key": image_key,
                        "image_id": image_key,
                        "team": item.get("team"),
                        "run_id": item.get("run_id"),
                        "aspect": aspect,
                        "similarity": round(similarity, 4),
                    }
                    item_results.append(result)
                    metrics["successful"] += 1
                    similarity_sum += similarity
                except Exception as e:
                    print(f"[CLIPAspectSimilarity] Failed for {item_id}/{aspect}: {e}")
                    metrics["failed"] += 1

            all_results.extend(item_results)
            item["clip_aspect_similarity"] = item_results

            # Claim-image similarity (only when embedder encoded claims)
            text_idx = img_to_text_idx.get(int(image_idx))
            if text_idx is not None:
                try:
                    claim_emb = clip_text_embeddings[text_idx]
                    claim_sim = float(np.dot(img_emb, claim_emb))
                    claim_result = {
                        "id": item_id,
                        "argument_id": item_id,
                        "image_key": image_key,
                        "image_id": image_key,
                        "team": item.get("team"),
                        "run_id": item.get("run_id"),
                        "similarity": round(claim_sim, 4),
                    }
                    claim_results.append(claim_result)
                    item["clip_claim_similarity"] = claim_sim
                    metrics["claim_pairs"] += 1
                except Exception as e:
                    print(f"[CLIPAspectSimilarity] Claim similarity failed for {item_id}: {e}")

        if metrics["successful"] > 0:
            metrics["avg_similarity"] = round(similarity_sum / metrics["successful"], 4)

        print(
            f"[CLIPAspectSimilarity] Done: {metrics['successful']}/{metrics['total_pairs']} pairs, "
            f"avg_similarity={metrics['avg_similarity']}"
        )

        artifacts_out = {
            "clip_aspect_similarity_results": all_results,
            "clip_aspect_similarity_count": len(all_results),
        }

        if claim_results:
            artifacts_out["clip_claim_similarity_results"] = claim_results
            print(f"[CLIPAspectSimilarity] Claim similarity: {len(claim_results)} pairs")

        return metrics, artifacts_out, data

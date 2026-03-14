from typing import Tuple, Any, List

from tqdm import tqdm
from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.utils.stage_utils import get_item_id
from src.utils.embedding_cache import SBERTEmbeddingCache


# ============================================================
# GLOBALS
# ============================================================

SBERT_MODEL = None
SBERT_CACHE = SBERTEmbeddingCache()


def get_sbert_model(model_name: str = "all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer
    global SBERT_MODEL
    if SBERT_MODEL is None:
        SBERT_MODEL = SentenceTransformer(model_name)
    return SBERT_MODEL


@register_stage("sbert_similarity")
class SBERTSimilarityStage(PipelineStage):
    """
    Computes semantic similarity between generated image descriptions and
    textual targets using SBERT embeddings + cosine similarity.

    Expects each item to have:
        - "image_descriptions": list of {image_key, description, ...}
        - target text field:
            - mode='aspects': list field (default 'canonical_aspects')
            - mode='claim': scalar field (default 'claim')

    Outputs:
        <stage_dir>/sbert_similarity_results.json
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

        if not data:
            return {}, {}, []

        # -----------------------
        # 2. Config from stage_cfg.config_override
        # -----------------------
        co = (stage_cfg.config_override or {}) if stage_cfg else {}
        sbert_model_name = co.get("sbert_model_name", "all-MiniLM-L6-v2")
        description_field = co.get("description_field", "image_descriptions")
        target_mode = co.get("target_mode", "aspects")  # aspects | claim
        aspects_field = co.get("aspects_field", "canonical_aspects")
        claim_field = co.get("claim_field", "claim")

        print(f"[SBERTSimilarity] model={sbert_model_name}")
        print(f"[SBERTSimilarity] description_field={description_field}")
        print(f"[SBERTSimilarity] target_mode={target_mode}")

        # -----------------------
        # 3. Load SBERT model
        # -----------------------
        sbert = get_sbert_model(sbert_model_name)
        cache = SBERT_CACHE

        # -----------------------
        # 4. Pre-compute aspect embeddings (aspects mode only)
        #
        # On the first sbert_similarity stage, we batch-encode all unique
        # aspects across every item and store them as artifacts so subsequent
        # sbert_similarity stages (e.g. on refined descriptions) can reuse
        # them without re-encoding.
        # -----------------------
        aspect_emb_lookup = None  # {aspect_str: np.ndarray}
        aspect_index_to_export = None  # set when we freshly encode aspects
        aspect_embs_to_export = None

        if target_mode == "aspects":
            precomputed_embs = artifacts.get("sbert_aspect_embeddings")
            precomputed_index = artifacts.get("sbert_aspect_index")  # {aspect_str: int}

            if precomputed_embs is not None and precomputed_index is not None:
                print(
                    f"[SBERTSimilarity] Reusing pre-computed aspect embeddings: "
                    f"shape={precomputed_embs.shape}, {len(precomputed_index)} unique aspects"
                )
                aspect_emb_lookup = {
                    asp: precomputed_embs[idx]
                    for asp, idx in precomputed_index.items()
                }
            else:
                # Collect all unique aspects across all items
                all_aspects: list = []
                seen: set = set()
                for item in data:
                    for asp in item.get(aspects_field, []):
                        s = str(asp)
                        if s not in seen:
                            seen.add(s)
                            all_aspects.append(s)

                if all_aspects:
                    print(f"[SBERTSimilarity] Encoding {len(all_aspects)} unique aspects...")
                    embs = cache.encode(sbert, all_aspects, normalize=False)
                    aspect_emb_lookup = {asp: embs[j] for j, asp in enumerate(all_aspects)}
                    aspect_index_to_export = {asp: j for j, asp in enumerate(all_aspects)}
                    aspect_embs_to_export = embs
                    print(f"[SBERTSimilarity] Aspect embeddings ready: shape={embs.shape}")

        # -----------------------
        # 5. Process items
        # -----------------------
        all_results = []
        metrics = {
            "total_pairs": 0,
            "successful": 0,
            "failed": 0,
            "avg_similarity": 0.0,
        }
        similarity_sum = 0.0

        for i, item in enumerate(tqdm(data, desc="SBERT similarity")):
            item_id = get_item_id(item, i)
            descriptions = item.get(description_field, [])

            if not descriptions:
                print(
                    f"[SBERTSimilarity][WARN] Missing or empty '{description_field}' for item_id={item_id}; skipping item."
                )
                continue

            if target_mode == "aspects":
                targets = item.get(aspects_field, [])
                if not isinstance(targets, list):
                    print(
                        f"[SBERTSimilarity][WARN] '{aspects_field}' is not a list for item_id={item_id}; skipping item."
                    )
                    targets = []
            elif target_mode == "claim":
                claim_text = item.get(claim_field, "")
                if not claim_text:
                    print(
                        f"[SBERTSimilarity][WARN] Missing or empty '{claim_field}' for item_id={item_id}; skipping item."
                    )
                targets = [claim_text] if claim_text else []
            else:
                raise ValueError(
                    f"Unsupported target_mode '{target_mode}'. Use 'aspects' or 'claim'."
                )

            if not targets:
                print(
                    f"[SBERTSimilarity][WARN] No targets resolved (mode={target_mode}) for item_id={item_id}; skipping item."
                )
                continue

            # Resolve target embeddings: prefer pre-computed lookup, fall back to cache.
            try:
                if aspect_emb_lookup is not None:
                    target_embs = np.stack([aspect_emb_lookup[str(t)] for t in targets])
                else:
                    target_embs = cache.encode(sbert, [str(t) for t in targets], normalize=False)
                target_norms = np.linalg.norm(target_embs, axis=1)
            except Exception as e:
                print(
                    f"[SBERTSimilarity] Failed to encode targets for {item_id}: {e}"
                )
                metrics["failed"] += len(targets) * len(descriptions)
                metrics["total_pairs"] += len(targets) * len(descriptions)
                continue

            item_results = []

            for desc_entry in descriptions:
                if not isinstance(desc_entry, dict):
                    print(
                        f"[SBERTSimilarity][WARN] Invalid description entry type for item_id={item_id}: {type(desc_entry).__name__}; skipping entry."
                    )
                    metrics["failed"] += len(targets)
                    metrics["total_pairs"] += len(targets)
                    continue

                description = desc_entry.get("description", "")

                if not description:
                    print(
                        f"[SBERTSimilarity][WARN] Missing or empty 'description' for item_id={item_id}, image_key={desc_entry.get('image_key', '?')}; skipping entry."
                    )
                    metrics["failed"] += len(targets)
                    metrics["total_pairs"] += len(targets)
                    continue

                try:
                    desc_emb = cache.encode(sbert, [description], normalize=False)[0]
                    desc_norm = np.linalg.norm(desc_emb)
                    den = target_norms * desc_norm
                    # Guard against zero vectors to avoid division-by-zero warnings.
                    similarities = np.where(
                        den > 0,
                        np.dot(target_embs, desc_emb) / den,
                        0.0,
                    )
                    metrics["total_pairs"] += len(targets)
                    for target_text, similarity in zip(targets, similarities):

                        result = {
                            "id": item_id,
                            "argument_id": item_id,
                            "image_key": desc_entry.get("image_key", ""),
                            "image_id": desc_entry.get("image_id", desc_entry.get("image_key", "")),
                            "description": description,
                            "target_mode": target_mode,
                            "target_text": target_text,
                            "aspect": target_text if target_mode == "aspects" else None,
                            "similarity": round(similarity, 4),
                        }
                        item_results.append(result)
                        metrics["successful"] += 1
                        similarity_sum += similarity

                except Exception as e:
                    print(
                        f"[SBERTSimilarity] Failed for {item_id}/{desc_entry.get('image_key', '?')}: {e}"
                    )
                    metrics["failed"] += len(targets)

            all_results.extend(item_results)

            # Attach results to item
            item["sbert_similarity"] = item_results

        # -----------------------
        # 5. Compute metrics
        # -----------------------
        if metrics["successful"] > 0:
            metrics["avg_similarity"] = round(similarity_sum / metrics["successful"], 4)

        print(
            f"[SBERTSimilarity] Done: {metrics['successful']}/{metrics['total_pairs']} pairs, "
            f"avg_similarity={metrics['avg_similarity']}"
        )

        # Flush cache to persist new embeddings
        n_flushed = cache.flush()
        if n_flushed:
            print(f"[SBERTSimilarity] Flushed {n_flushed} embedding cache shards")

        artifacts_out = {
            "sbert_similarity_results": all_results,
            "sbert_similarity_count": len(all_results),
        }

        # Export aspect embeddings so downstream sbert_similarity stages can reuse them
        if aspect_index_to_export is not None and aspect_embs_to_export is not None:
            exported_aspect_embs = aspect_embs_to_export
            artifacts_out["sbert_aspect_embeddings"] = exported_aspect_embs
            artifacts_out["sbert_aspect_index"] = aspect_index_to_export
            print(
                "[SBERTSimilarity] Exported aspect embeddings for downstream reuse: "
                f"shape={exported_aspect_embs.shape}"
            )

        return metrics, artifacts_out, data

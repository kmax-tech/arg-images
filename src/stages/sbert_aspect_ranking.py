from typing import Tuple, Any

import numpy as np
from tqdm import tqdm

from src.stages.base import PipelineStage
from src.pipeline.registry import register_stage
from src.utils.stage_utils import get_item_id
from src.utils.embedding_cache import SBERTEmbeddingCache


SBERT_MODEL = None
SBERT_CACHE = SBERTEmbeddingCache()


def get_sbert_model(model_name: str = "all-MiniLM-L6-v2"):
    from sentence_transformers import SentenceTransformer
    global SBERT_MODEL
    if SBERT_MODEL is None:
        SBERT_MODEL = SentenceTransformer(model_name)
    return SBERT_MODEL


def _build_aspect_lookup(artifacts: dict, source_task: str) -> dict[str, list[str]]:
    """Build {argument_id: [aspects]} from the generation stage's artifact."""
    predictions = artifacts.get(f"{source_task}.predictions", [])
    lookup: dict[str, list[str]] = {}
    for item in predictions:
        uid = item.get("id")
        pred = item.get("prediction")
        if uid is None or pred is None:
            continue
        aspects = pred.get("aspects", []) if isinstance(pred, dict) else []
        if aspects:
            lookup[str(uid)] = aspects
    return lookup


@register_stage("sbert_aspect_ranking")
class SBERTAspectRankingStage(PipelineStage):
    """
    Ranks generated aspects by SBERT cosine similarity to the claim.

    Reads aspects from the generation stage's artifact ('{source_task}.predictions'),
    computes cosine similarity between each aspect and the claim,
    and returns ranking results as stage artifacts.

    Config override keys:
        source_task: str  — task name whose artifact contains aspect predictions
        claim_field: str  — field name for the claim text (default: "claim")
        sbert_model_name: str — SBERT model (default: "all-MiniLM-L6-v2")
    """

    def run(
        self,
        model: Any,
        data: Any,
        cfg: Any,
        artifacts: dict,
        stage_cfg: Any,
    ) -> Tuple[dict, dict, Any]:

        co = (stage_cfg.config_override or {}) if stage_cfg else {}
        source_task = co.get("source_task", "")
        claim_field = co.get("claim_field", "claim")
        sbert_model_name = co.get("sbert_model_name", "all-MiniLM-L6-v2")

        if not source_task:
            raise ValueError(
                "[SBERTAspectRanking] 'source_task' must be set in config_override"
            )

        print(f"[SBERTAspectRanking] source_task={source_task}, claim_field={claim_field}")

        # Build lookup from generation artifact
        aspect_lookup = _build_aspect_lookup(artifacts, source_task)
        if not aspect_lookup:
            print("[SBERTAspectRanking] No aspects found in artifacts — nothing to rank.")
            return {"total_items": 0, "ranked_items": 0, "skipped_items": 0}, {}, data

        sbert = get_sbert_model(sbert_model_name)
        cache = SBERT_CACHE

        records = data.to_records() if hasattr(data, "to_records") else data

        metrics = {"total_items": 0, "ranked_items": 0, "skipped_items": 0}
        all_rankings = []

        for i, item in enumerate(tqdm(records, desc="SBERT aspect ranking")):
            metrics["total_items"] += 1
            item_id = get_item_id(item, i)

            aspects = aspect_lookup.get(str(item_id), [])
            claim = item.get(claim_field, "")

            if not claim:
                print(f"[SBERTAspectRanking][WARN] Empty '{claim_field}' for {item_id} — skipping")
                metrics["skipped_items"] += 1
                continue
            if not aspects:
                print(f"[SBERTAspectRanking][WARN] No aspects found for {item_id} — skipping")
                metrics["skipped_items"] += 1
                continue

            # Encode claim and aspects
            claim_emb = cache.encode(sbert, [claim], normalize=False)[0]
            aspect_embs = cache.encode(sbert, aspects, normalize=False)

            # Cosine similarity
            claim_norm = np.linalg.norm(claim_emb)
            aspect_norms = np.linalg.norm(aspect_embs, axis=1)
            denom = aspect_norms * claim_norm
            similarities = np.where(
                denom > 0,
                np.dot(aspect_embs, claim_emb) / denom,
                0.0,
            )

            # Sort descending by similarity
            ranked_indices = np.argsort(-similarities)
            ranked_aspects = [
                {
                    "aspect": aspects[idx],
                    "similarity": round(float(similarities[idx]), 4),
                }
                for idx in ranked_indices
            ]

            all_rankings.append({
                "id": item_id,
                "argument_id": item_id,
                "ranked_aspects": [r["aspect"] for r in ranked_aspects],
                "details": ranked_aspects,
            })
            metrics["ranked_items"] += 1

        # Flush cache
        n_flushed = cache.flush()
        if n_flushed:
            print(f"[SBERTAspectRanking] Flushed {n_flushed} embedding cache shards")

        print(
            f"[SBERTAspectRanking] Done: ranked {metrics['ranked_items']}/{metrics['total_items']} items"
        )

        stage_artifacts = {
            "sbert_aspect_ranking.results": all_rankings,
        }

        return metrics, stage_artifacts, data

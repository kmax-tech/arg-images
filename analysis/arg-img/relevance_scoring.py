import json
from pathlib import Path

from src.utils.human_score_aggregation import (
    aggregate_image_score_benevolent,
    aggregate_image_score_mean,
)
from src.utils.score_transforms import apply_score_transform

def _score_image_mean(rec: dict) -> float | None:
    """
    Strategy 1:
    1) For each annotator: average aspect scores.
    2) Average annotator means.
    Uses gain scale 0..2.
    """
    return aggregate_image_score_mean(
        rec.get("annotations", {}),
        score_field="score",
        score_transform="score_0_1_to_0_2",
    )


def _score_image_benevolent(rec: dict) -> float | None:
    """
    Strategy 2 (benevolent):
    1) For each aspect, combine annotators via ceil(mean(score_0_2)).
    2) Average combined aspect scores for final image score.
    """
    return aggregate_image_score_benevolent(
        rec.get("annotations", {}),
        score_field="score",
        aspect_field="aspect",
        score_transform="score_0_1_to_0_2",
        final_round=True,
    )


def _score_image_min(rec: dict) -> float | None:
    """
    Strategy 3 (min / weakest link):
    1) For each aspect, average scores across annotators.
    2) Take min over aspects → image score (conservative: worst aspect wins).
    Uses gain scale 0..2.
    """
    annotations = rec.get("annotations", {})
    if not annotations:
        return None

    # Collect raw scores per aspect across all annotators.
    # Assumes annotations = {annotator_id: [{aspect, score, ...}, ...]}
    aspect_scores: dict[str, list[float]] = {}
    for annotator_entries in annotations.values():
        if not isinstance(annotator_entries, list):
            continue
        for entry in annotator_entries:
            asp = entry.get("aspect")
            sc  = entry.get("score")
            if asp is None or sc is None:
                continue
            aspect_scores.setdefault(str(asp), []).append(float(sc))

    if not aspect_scores:
        return None

    # Min per aspect (in 0..1), transform to 0..2, then take min over aspects.
    per_aspect = []
    for scores in aspect_scores.values():
        if not scores:
            continue
        raw_min = min(scores)
        import pandas as _pd
        transformed = float(
            apply_score_transform(_pd.Series([raw_min]), "score_0_1_to_0_2").iloc[0]
        )
        per_aspect.append(transformed)

    return min(per_aspect) if per_aspect else None


_SCORERS = {
    "mean":       _score_image_mean,
    "benevolent": _score_image_benevolent,
    "min":        _score_image_min,
}


def load_relevance_from_merged_jsonl(path: Path, strategy: str) -> dict[tuple[str, str], float]:
    """
    Build relevance for NDCG from merged annotation JSONL.

    Args:
        path: merged annotation JSONL path
        strategy:
          - "mean"       : mean per aspect across annotators, then mean over aspects
          - "benevolent" : ceil(mean across annotators) per aspect, then ceil(mean over aspects)
          - "min"        : min per aspect across annotators, then min over aspects
    Returns:
        {(argument_id, image_id): relevance_gain_0_2}
    """
    if not path.exists():
        raise FileNotFoundError(f"Missing merged annotation file: {path}")

    if strategy not in _SCORERS:
        raise ValueError(f"strategy must be one of: {list(_SCORERS)}")

    scorer = _SCORERS[strategy]

    relevance = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            arg_id = rec.get("argument_id")
            image_id = rec.get("image_id")
            if not arg_id or not image_id:
                continue

            score = scorer(rec)
            if score is None:
                continue

            relevance[(str(arg_id), str(image_id))] = score

    return relevance

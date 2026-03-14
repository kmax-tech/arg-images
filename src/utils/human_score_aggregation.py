import math
from typing import Any

from src.utils.score_transforms import transform_score_value


def aggregate_image_score_mean(
    annotations: dict[str, list[dict[str, Any]]],
    *,
    score_field: str = "score",
    score_transform: str = "identity",
) -> float | None:
    """
    1) For each annotator: average aspect scores.
    2) Average annotator means.
    """
    if not isinstance(annotations, dict):
        return None

    annotator_means = []
    for _, aspects in annotations.items():
        if not isinstance(aspects, list):
            continue
        vals = []
        for a in aspects:
            if not isinstance(a, dict):
                continue
            score = a.get(score_field)
            if score is None:
                continue
            vals.append(transform_score_value(score, score_transform))
        if vals:
            annotator_means.append(sum(vals) / len(vals))

    if not annotator_means:
        return None
    return float(sum(annotator_means) / len(annotator_means))


def aggregate_image_score_benevolent(
    annotations: dict[str, list[dict[str, Any]]],
    *,
    score_field: str = "score",
    aspect_field: str = "aspect",
    score_transform: str = "identity",
    final_round: bool = True,
) -> float | None:
    """
    1) For each aspect, combine annotators via ceil(mean(score)).
    2) Average combined aspect scores for final image score.
    3) Optionally ceil final image score.
    """
    if not isinstance(annotations, dict):
        return None

    per_aspect: dict[str, list[float]] = {}
    for _, aspects in annotations.items():
        if not isinstance(aspects, list):
            continue
        for a in aspects:
            if not isinstance(a, dict):
                continue
            aspect = str(a.get(aspect_field, "")).strip().lower()
            score = a.get(score_field)
            if not aspect or score is None:
                continue
            per_aspect.setdefault(aspect, []).append(
                transform_score_value(score, score_transform)
            )

    if not per_aspect:
        return None

    combined_aspect_scores = [
        float(math.ceil(sum(vals) / len(vals))) for vals in per_aspect.values()
    ]
    score = float(sum(combined_aspect_scores) / len(combined_aspect_scores))
    if final_round:
        score = float(math.ceil(score))
    return score

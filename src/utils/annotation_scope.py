import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


def to_filter_set(value: Any) -> set[str] | None:
    if value is None:
        return None
    if isinstance(value, (str, int)):
        return {str(value)}
    return {str(v) for v in value}


@dataclass
class AnnotationScope:
    images: set[str]
    image_aspects: set[tuple[str, str]]
    total_records_scanned: int
    total_records_kept: int


def _extract_aspects(rec: dict, normalize_aspect: Callable[[str], str]) -> set[str]:
    aspects = set()

    # Format A: merged score annotations (annotations -> annotator -> list of aspect rows)
    ann = rec.get("annotations")
    if isinstance(ann, dict):
        for _, rows in ann.items():
            if not isinstance(rows, list):
                continue
            for a in rows:
                if not isinstance(a, dict):
                    continue
                aspect = normalize_aspect(str(a.get("aspect", "")))
                if aspect:
                    aspects.add(aspect)

    # # Format B: array entries with "aspects": [{aspect, ...}, ...]
    # rows = rec.get("aspects")
    # if isinstance(rows, list):
    #     for a in rows:
    #         if not isinstance(a, dict):
    #             continue
    #         aspect = normalize_aspect(str(a.get("aspect", "")))
    #         if aspect:
    #             aspects.add(aspect)

    return aspects


def load_annotation_scope_from_jsonl(
    path: str | Path,
    *,
    teams: set[str] | None = None,
    run_ids: set[str] | None = None,
    argument_ids: set[str] | None = None,
    image_ids: set[str] | None = None,
    normalize_aspect: Callable[[str], str] = lambda x: x,
) -> AnnotationScope:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing annotation scope file: {p}")

    images: set[str] = set()
    image_aspects: set[tuple[str, str]] = set()
    total_records_scanned = 0
    total_records_kept = 0

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            total_records_scanned += 1

            team = str(rec.get("team", ""))
            run_id = str(rec.get("run_id", ""))
            argument_id = str(rec.get("argument_id", ""))
            image_id = rec.get("image_id") or rec.get("imageId")

            if image_id is None:
                continue
            image_id = str(image_id)

            if teams is not None and team not in teams:
                continue
            if run_ids is not None and run_id not in run_ids:
                continue
            if argument_ids is not None and argument_id not in argument_ids:
                continue
            if image_ids is not None and image_id not in image_ids:
                continue

            total_records_kept += 1
            images.add(image_id)

            for aspect in _extract_aspects(rec, normalize_aspect):
                image_aspects.add((image_id, aspect))

    return AnnotationScope(
        images=images,
        image_aspects=image_aspects,
        total_records_scanned=total_records_scanned,
        total_records_kept=total_records_kept,
    )

from pathlib import Path
from typing import Dict

from src.utils.serialization import load_jsonl


def load_canonical_argument_map(path: str) -> Dict[str, dict]:
    canonical_path = Path(path)
    if not canonical_path.exists():
        raise FileNotFoundError(f"Canonical arguments file not found: {canonical_path}")

    rows = load_jsonl(canonical_path)
    out: Dict[str, dict] = {}
    for row in rows:
        argument_id = row.get("argument_id")
        if argument_id:
            out[str(argument_id)] = row
    return out


def resolve_canonical_row(
    item: dict,
    idx: int,
    canonical_map: Dict[str, dict],
    aspects_field: str = "canonical_aspects",
) -> dict:
    argument_id = item.get("argument_id")
    if not argument_id:
        raise ValueError(f"Missing required field 'argument_id' in row index {idx}")

    canonical = canonical_map.get(str(argument_id))
    if not canonical:
        raise ValueError(
            f"argument_id '{argument_id}' not found in canonical arguments file"
        )

    image_id = item.get("image_id")
    if not image_id:
        raise ValueError(
            f"Missing required field 'image_id' in row index {idx} "
            f"(argument_id={argument_id})"
        )

    claim = canonical.get("claim", "")
    aspects = canonical.get(aspects_field, [])
    if not isinstance(aspects, list):
        aspects = []

    return {
        "argument_id": argument_id,
        "image_id": image_id,
        "claim": claim,
        "canonical_aspects": aspects,
    }

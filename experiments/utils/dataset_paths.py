from pathlib import Path
from typing import Literal, Optional, Set

# --------------------------------------------------
# Allowed dataset variants
# --------------------------------------------------

ALLOWED_DATASET_VARIANTS: Set[str] = {
    "canonical",
    "classification",
    "fusion",
}


def resolve_dataset_path(
    dataset_root: Path,
    dataset_name: str,
    *,
    variant: Literal["canonical", "classification", "fusion"] = "canonical",
    filename: Optional[str] = None,
) -> Path:
    """
    Resolve dataset path for different dataset variants.

    Layout:
        data/
          canonical/{group}/{group}.canonical.jsonl
          classification/{group}/{group}.jsonl
          fusion/{group}/{group}.jsonl

    Examples:
        resolve_dataset_path(data, "leaders")
        -> data/canonical/leaders/leaders.canonical.jsonl

        resolve_dataset_path(data, "leaders", variant="classification")
        -> data/classification/leaders/leaders.jsonl

        resolve_dataset_path(data, "leaders", variant="fusion")
        -> data/fusion/leaders/leaders.jsonl

        resolve_dataset_path(data, "leaders", filename="leaders.v2.jsonl")
        -> data/canonical/leaders/leaders.v2.jsonl
    """
    if variant not in ALLOWED_DATASET_VARIANTS:
        raise ValueError(
            f"Unknown dataset variant '{variant}'. "
            f"Allowed variants: {sorted(ALLOWED_DATASET_VARIANTS)}"
        )

    group = dataset_name.split(".", 1)[0]

    # Default filename logic
    if filename is None:
        if variant == "canonical":
            filename = f"{group}.canonical.jsonl"
        elif variant == "classification":
            filename = f"{group}.classification.jsonl"
        else:
            filename = f"{group}.jsonl"

    return dataset_root / variant / group / filename

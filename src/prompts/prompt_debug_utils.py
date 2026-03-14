from pathlib import Path
from typing import Optional

from src.prompts.prompt_registry import get_prompt
from src.prompts.prompts_base import PromptRenderer


def save_prompt_debug_from_fields(
    *,
    template_name: str,
    output_dir: Path,
    fields: dict,
):
    """
    Save prompt template and one rendered example using explicit template+fields.
    Intended for pipeline stages that already know the exact rendered inputs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    template = get_prompt(template_name)
    (output_dir / "template_used.txt").write_text(
        template.template_str, encoding="utf-8"
    )

    rendered = PromptRenderer.render(template, fields or {})
    print(rendered)
    (output_dir / "template_rendered_example.txt").write_text(
        rendered, encoding="utf-8"
    )


def save_prompt_debug(
    *,
    llm_cfg,
    parser,
    output_dir: Path,
    data=None,
    record: Optional[dict] = None,
):
    """
    Save prompt template and one rendered example for debugging.

    Exactly one of `data` (dataset-style) or `record` (JSONL-style)
    must be provided.

    This utility is intentionally side-effect-only (writes files).
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Load prompt template
    # --------------------------------------------------
    template = get_prompt(llm_cfg.template)

    (output_dir / "template_used.txt").write_text(
        template.template_str, encoding="utf-8"
    )

    # --------------------------------------------------
    # Extract fields (dataset OR record)
    # --------------------------------------------------
    if data is not None and record is not None:
        raise ValueError("Provide only one of `data` or `record`")

    if data is not None:
        first_idx = data.test_idx[0]
        fields = parser.extract_fields_from_dataset(data, first_idx)

    elif record is not None:
        try:
            fields = parser.extract_fields_from_record(record)
        except KeyError as e:
            missing = str(e).strip("'\"")
            # Some pipeline stages derive prompt fields later (e.g., via canonical
            # lookups), so the raw sample record may not have parser-required keys.
            # Skip rendered example generation without failing the stage.
            available = sorted(record.keys()) if isinstance(record, dict) else []
            (output_dir / "template_rendered_example.txt").write_text(
                (
                    "[prompt-debug skipped]\n"
                    f"missing_required_key={missing}\n"
                    f"available_keys={available}\n"
                ),
                encoding="utf-8",
            )
            return

    else:
        raise ValueError("Either `data` or `record` must be provided")

    # --------------------------------------------------
    # Prepare fields + render prompt
    # --------------------------------------------------
    fields = parser.prepare_fields(fields)
    rendered = PromptRenderer.render(template, fields)

    # print rendered prompt for immediate debugging
    print(rendered)

    (output_dir / "template_rendered_example.txt").write_text(
        rendered, encoding="utf-8"
    )

# src/prompts/prompt_functions.py

from pathlib import Path
from src.prompts.prompts_base import PromptTemplate


def load_prompt(subfolder: str, filename: str) -> str:
    here = Path(__file__).resolve().parent
    template_path = here / subfolder / filename if subfolder else here / filename

    if not template_path.exists():
        raise FileNotFoundError(f"Missing prompt file: {template_path}")

    return template_path.read_text(encoding="utf-8")


def prompt_from_file(
    *,
    name: str,
    subfolder: str = "",
    filename: str,
    required_fields: list[str],
) -> PromptTemplate:
    """
    Create a PromptTemplate from a file.
    Does NOT register it.
    """

    if not isinstance(required_fields, list) or not all(
        isinstance(f, str) for f in required_fields
    ):
        raise TypeError("required_fields must be a list[str]")

    template_str = load_prompt(
        subfolder=subfolder,
        filename=filename,
    )

    return PromptTemplate(
        name=name,
        template_str=template_str,
        required_fields=required_fields,
    )

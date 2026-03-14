from src.prompts.prompt_registry import register_prompt
from src.prompts.prompt_functions import prompt_from_file


@register_prompt("flat_visualizable_aspects")
def _flat_visualizable_aspects():
    return prompt_from_file(
        name="flat_visualizable_aspects",
        subfolder="aspects",
        filename="flat-aspects.txt",
        required_fields=["argument"],
    )


@register_prompt("hierarchical_visualizable_aspects")
def _hierarchical_visualizable_aspects():
    return prompt_from_file(
        name="hierarchical_visualizable_aspects",
        subfolder="aspects",
        filename="hierarchical-aspects.txt",
        required_fields=["argument", "max_depth"],
    )


@register_prompt("aspect_detection")
def _aspect_detection():
    return prompt_from_file(
        name="aspect_detection",
        subfolder="aspects",
        filename="aspect-detection.txt",
        required_fields=["aspect", "argument"],
    )


@register_prompt("image_description")
def _image_description():
    return prompt_from_file(
        name="image_description",
        subfolder="aspects",
        filename="image-description.txt",
        required_fields=["claim"],
    )


@register_prompt("description_refinement")
def _description_refinement():
    return prompt_from_file(
        name="description_refinement",
        subfolder="aspects",
        filename="description-refinement.txt",
        required_fields=["description", "aspects"],
    )


@register_prompt("aspect_generation_3")
def _aspect_generation_3():
    return prompt_from_file(
        name="aspect_generation_3",
        subfolder="aspects",
        filename="aspect-generation-3.txt",
        required_fields=["topic", "claim"],
    )


@register_prompt("aspect_generation_5")
def _aspect_generation_5():
    return prompt_from_file(
        name="aspect_generation_5",
        subfolder="aspects",
        filename="aspect-generation-5.txt",
        required_fields=["topic", "claim"],
    )


@register_prompt("aspect_generation_5_simple")
def _aspect_generation_5_simple():
    return prompt_from_file(
        name="aspect_generation_5_simple",
        subfolder="aspects",
        filename="aspect5simple.txt",
        required_fields=["claim"],
    )


@register_prompt("aspect_generation_hierarchical")
def _aspect_generation_hierarchical():
    return prompt_from_file(
        name="aspect_generation_hierarchical",
        subfolder="aspects",
        filename="aspect-generation-hierarchical.txt",
        required_fields=["topic", "claim"],
    )


@register_prompt("aspect_generation_ref")
def _aspect_generation_ref():
    return prompt_from_file(
        name="aspect_generation_ref",
        subfolder="aspects",
        filename="aspect-generation-ref.txt",
        required_fields=["topic", "claim"],
    )


@register_prompt("aspect_generation_open")
def _aspect_generation_open():
    return prompt_from_file(
        name="aspect_generation_open",
        subfolder="aspects",
        filename="aspect-generation-open.txt",
        required_fields=["topic", "claim"],
    )


@register_prompt("aspect_generation_open_cmp")
def _aspect_generation_open_cmp():
    return prompt_from_file(
        name="aspect_generation_open_cmp",
        subfolder="aspects",
        filename="aspect-generation-open-cmp.txt",
        required_fields=["topic", "claim"],
    )


@register_prompt("aspect_ranking")
def _aspect_ranking():
    return prompt_from_file(
        name="aspect_ranking",
        subfolder="aspects",
        filename="aspect-ranking.txt",
        required_fields=["claim", "aspects"],
    )

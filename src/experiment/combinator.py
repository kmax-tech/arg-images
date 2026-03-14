from itertools import product
from typing import Sequence
from omegaconf import DictConfig, ListConfig


def get_dimension(
    cfg: DictConfig,
    key: str,
    *,
    default: Sequence[object] | None = None,
) -> Sequence[object]:

    if key not in cfg:
        return default if default is not None else ()

    value = cfg[key]

    # ✅ handle OmegaConf lists + Python sequences
    if isinstance(value, (list, tuple, ListConfig)):
        return tuple(value)

    return (value,)

def generate_combos(exp_cfg: DictConfig):
    """
    Generate experiment combinations from a DictConfig.

    Missing dimensions default to a single None value, meaning
    'no variation on this axis'.
    """

    # Core dimensions (safe even if missing)
    models = get_dimension(exp_cfg, "models", default=(None,))
    data_items = get_dimension(exp_cfg, "data", default=(None,))
    pipelines = get_dimension(exp_cfg, "pipelines", default=(None,))
    llms = get_dimension(exp_cfg, "llms", default=(None,))
    prompt_nbrs = get_dimension(exp_cfg, "prompt_nbrs", default=(None,))

    for model, llm, data, pipeline, prompt_nbr in product(
        models,
        llms,
        data_items,
        pipelines,
        prompt_nbrs,
    ):
        combo_dict: dict[str, object] = {
            "experiment_name": exp_cfg.experiment_name,
            "model": model,
            "llm": llm,
            "data": data,
            "pipeline": pipeline,
        }

        name_parts: list[str] = []

        if model is not None:
            name_parts.append(str(model))
        if llm is not None:
            name_parts.append(str(llm))
        if data is not None:
            name_parts.append(str(data))
        if pipeline is not None:
            name_parts.append(str(pipeline))
        if prompt_nbr is not None:
            combo_dict["prompt_nbr"] = prompt_nbr
            name_parts.append(f"p{prompt_nbr}")

        combo_dict["name"] = "-".join(name_parts) if name_parts else "default"

        yield DictConfig(combo_dict)

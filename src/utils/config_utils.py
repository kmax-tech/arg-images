from typing import List, Type, Any

from omegaconf import OmegaConf
from settings import PROJECT_ROOT

from src.config.config_classes import (
    LLMConfig,
    ModelConfig,
    PipelineConfig,
    PipelineStageConfig,
)


CONFIG_DIR = PROJECT_ROOT / "config"


def load_named_config(name: str, subdir: str, cls: Type[Any]) -> Any:
    """
    Load YAML config from config/<subdir>/<name>.yaml and convert to dataclass 'cls'.
    """
    cfg_path = CONFIG_DIR / subdir / f"{name}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config '{name}' not found at: {cfg_path}")

    yaml_cfg = OmegaConf.load(cfg_path)

    obj = OmegaConf.merge(OmegaConf.structured(cls()), yaml_cfg)
    obj = OmegaConf.to_object(obj)

    if not isinstance(obj, cls):
        raise TypeError(f"Loaded config is not of type {cls.__name__}")

    return obj


def resolve_pipeline_stages(
    cfg: PipelineConfig,
) -> List[PipelineStageConfig]:
    """
    Takes PipelineConfig.stages (list of PipelineStageConfig)
    and returns a NEW list of PipelineStageConfig with all
    model_cfg / llm_cfg resolved.
    """
    resolved = []

    for stage in cfg.stages:
        stg = PipelineStageConfig(
            eval_name=stage.eval_name,
            stage_type=stage.stage_type,
            model=stage.model,
            llm=stage.llm,
            config_override=stage.config_override,
            depends_on=stage.depends_on,
            required_inputs=stage.required_inputs,
        )

        if stg.model is not None:
            stg.model_cfg = load_named_config(
                name=stg.model,
                subdir="model",
                cls=ModelConfig,
            )

        if stg.llm is not None:
            stg.llm_cfg = load_named_config(
                name=stg.llm,
                subdir="llm",
                cls=LLMConfig,
            )

        resolved.append(stg)

    return resolved

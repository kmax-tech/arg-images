from pathlib import Path
from hydra import initialize, compose
from src.config.config_classes import AppConfig, ModelConfig, LLMConfig, PipelineStageConfig  # noqa: F401
from src.main_pipeline import dictcfg_to_appcfg, run_pipeline
from src.utils.config_utils import load_named_config
from src.bootstrap import load_all

import src.config.schema  # noqa: F401

# Register all plugins (models, stages, etc.)
load_all()


# --------------------------------------------------
# USER SETTINGS
# --------------------------------------------------

INPUT_JSONL = Path("data/canonical/arguments_canonical.jsonl")
OUTPUT_ROOT = Path("output/aspect_generation")
ANNOTATION_VERSION = "v1"

NUM_RUNS = 5  # prompt_nbr 1..5

MODELS = [
  "ollama_llama3",
 "openai_gpt5_nano",

]

LLMS = [
    "aspect_generation_5_simple",
    # "aspect_generation_5",
    # "aspect_generation_ref",
    # "aspect_generation_open",
    # "aspect_generation_open_cmp",
    # "aspect_generation_hierarchical",
]


# --------------------------------------------------
# Single run
# --------------------------------------------------

def _run_single(model_name: str, llm_name: str, prompt_nbr: int) -> None:
    """Build config and execute one (model, llm, prompt_nbr) pipeline run."""
    print(
        f"\n🚀 Running aspect generation | "
        f"model={model_name} | llm={llm_name} | prompt_nbr={prompt_nbr}"
    )

    with initialize(config_path="../config", version_base="1.3"):
        cfg_dict = compose(
            config_name="config",
            overrides=[
                f"model={model_name}",
                f"llm={llm_name}",
                "meta.enable_cache=true",
                f"meta.prompt_nbr={prompt_nbr}",
                "meta.max_workers=40",
                "meta.experiment_name=aspect_generation",
                f"meta.run_group=aspect_generation__{model_name}",
            ],
        )

    cfg: AppConfig = dictcfg_to_appcfg(cfg_dict)

    if isinstance(cfg.model, str):
        cfg.model = load_named_config(cfg.model, "model", ModelConfig)
    if isinstance(cfg.llm, str):
        cfg.llm = load_named_config(cfg.llm, "llm", LLMConfig)

    if model_name.startswith("ollama") and cfg.model is not None:
        cfg.model.temperature = 0.3

    cfg.data.mode = "file"
    cfg.data.file_path = str(INPUT_JSONL)

    output_path = OUTPUT_ROOT / model_name / f"{llm_name}_run{prompt_nbr}.jsonl"
    cfg.output_dir = str(output_path.parent)

    assert cfg.llm is not None, "LLM config must be resolved before building pipeline"

    # Single-stage pipeline: prompt instructs the model to output exactly 3 aspects.
    # To additionally run SBERT/LLM ranking as an alternative experiment, uncomment below.
    cfg.pipeline.stages = [
        PipelineStageConfig(
            eval_name="aspect_generation_stage",
            stage_type="llm_enrichment",
        ),
        # PipelineStageConfig(
        #     eval_name="sbert_aspect_ranking",
        #     stage_type="sbert_aspect_ranking",
        #     depends_on=["aspect_generation_stage"],
        #     config_override={
        #         "source_task": cfg.llm.task_name,
        #         "claim_field": "claim",
        #     },
        # ),
        # PipelineStageConfig(
        #     eval_name="llm_aspect_ranking",
        #     stage_type="llm_aspect_ranking",
        #     llm="aspect_ranking",
        #     depends_on=["aspect_generation_stage"],
        #     config_override={
        #         "source_task": cfg.llm.task_name,
        #         "claim_field": "claim",
        #     },
        # ),
    ]

    run_pipeline(cfg)
    print(
        f"✅ Finished | model={model_name} | llm={llm_name} | prompt_nbr={prompt_nbr}\n"
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for model_name in MODELS:
        for llm_name in LLMS:
            for prompt_nbr in range(1, NUM_RUNS + 1):
                _run_single(model_name, llm_name, prompt_nbr)


if __name__ == "__main__":
    main()

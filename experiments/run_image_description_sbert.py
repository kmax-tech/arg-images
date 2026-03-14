import sys
from pathlib import Path
from hydra import initialize, compose

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.main_pipeline import dictcfg_to_appcfg, run_pipeline
from src.bootstrap import load_all
from src.config.config_classes import AppConfig, PipelineStageConfig

import src.config.schema  # noqa: F401


# Register all plugins
load_all()


# --------------------------------------------------
# USER SETTINGS
# --------------------------------------------------
INPUT_JSONL = Path("data/derived/image_annotations_merged.jsonl")
CANONICAL_ARGUMENTS_JSONL = Path("data/canonical/arguments_canonical.jsonl")
OUTPUT_ROOT = Path("output/image_description_sbert")

# Vision model config (config/model/*.yaml), e.g. openai_gpt41_nano or ollama_llava
VISION_MODEL_CONFIG = "ollama_llava"
TEAM = None # "aspect-aware"  # set to None to process all teams
BASE_IMAGE_DIR = "data/runs-submitted"
ASPECTS_FIELD = "canonical_aspects"
MAX_TOKENS = 1000

# Refinement LLM config (text-only, no image needed — can be a cheaper model)
REFINEMENT_MODEL_CONFIG = "openai_gpt41_nano"
REFINEMENT_MAX_TOKENS = 200

# SBERT model config
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    print(
        "[ImageDescription+SBERT] "
        f"vision_model={VISION_MODEL_CONFIG} | "
        f"refinement_model={REFINEMENT_MODEL_CONFIG} | "
        f"team={TEAM} | sbert={SBERT_MODEL_NAME}"
    )

    # 1. Base Config (Hydra defaults)
    with initialize(config_path="../config", version_base="1.3"):
        cfg_dict = compose(
            config_name="config",
            overrides=[
                "meta.experiment_name=image_description_sbert",
                "meta.run_group=image_description_sbert",
            ],
        )

    cfg: AppConfig = dictcfg_to_appcfg(cfg_dict)

    # --------------------------------------------------
    # 2. Data (Unified pipeline)
    # --------------------------------------------------
    cfg.data.mode = "file"
    cfg.data.file_path = str(INPUT_JSONL)

    # Stage-specific model config is used in stage 1 only.
    cfg.model = None
    cfg.llm = None

    # --------------------------------------------------
    # 3. Pipeline Stages
    # --------------------------------------------------
    image_desc_config = {
        "base_image_dir": BASE_IMAGE_DIR,
        "canonical_arguments_path": str(CANONICAL_ARGUMENTS_JSONL),
        "aspects_field": ASPECTS_FIELD,
        "max_tokens": MAX_TOKENS,
    }
    if TEAM:
        image_desc_config["team"] = TEAM

    sbert_original_config = {
        "sbert_model_name": SBERT_MODEL_NAME,
        "description_field": "image_descriptions",
        "target_mode": "aspects",
        "aspects_field": ASPECTS_FIELD,
    }

    # refinement_config = {
    #     "description_field": "image_descriptions",
    #     "output_field": "image_descriptions_refined",
    #     "aspects_field": ASPECTS_FIELD,
    #     "max_tokens": REFINEMENT_MAX_TOKENS,
    # }

    # sbert_refined_config = {
    #     "sbert_model_name": SBERT_MODEL_NAME,
    #     "description_field": "image_descriptions_refined",
    #     "target_mode": "aspects",
    #     "aspects_field": ASPECTS_FIELD,
    # }

    cfg.pipeline.stages = [
        PipelineStageConfig(
            eval_name="image_description",
            stage_type="image_description",
            model=VISION_MODEL_CONFIG,
            llm="image_description",
            config_override=image_desc_config,
        ),
        PipelineStageConfig(
            eval_name="sbert_similarity",
            stage_type="sbert_similarity",
            depends_on=["image_description"],
            config_override=sbert_original_config,
        ),
        # PipelineStageConfig(
        #     eval_name="description_refinement",
        #     stage_type="description_refinement",
        #     model=REFINEMENT_MODEL_CONFIG,
        #     depends_on=["image_description"],
        #     config_override=refinement_config,
        # ),
        # PipelineStageConfig(
        #     eval_name="sbert_similarity_refined",
        #     stage_type="sbert_similarity",
        #     depends_on=["description_refinement"],
        #     config_override=sbert_refined_config,
        # ),
    ]

    # --------------------------------------------------
    # 4. Output
    # --------------------------------------------------
    cfg.output_dir = str(OUTPUT_ROOT)

    # --------------------------------------------------
    # 5. Run
    # --------------------------------------------------
    run_pipeline(cfg)


if __name__ == "__main__":
    main()

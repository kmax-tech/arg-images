"""
Smoke test for image generation: 3 arguments, small image size.
Use this to verify the pipeline end-to-end before running the full 128-argument job.
"""
import sys
from pathlib import Path
from hydra import initialize, compose

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.main_pipeline import dictcfg_to_appcfg, run_pipeline
from src.bootstrap import load_all
from src.config.config_classes import AppConfig, ModelConfig, PipelineStageConfig

import src.config.schema  # noqa: F401


# Register all plugins
load_all()

# USER SETTINGS
# --------------------------------------------------
INPUT_JSONL = Path("data/canonical/arguments_canonical_smoke.jsonl")
OUTPUT_ROOT = Path("output/image_generation_smoke")
MODEL_NAME  = "dall-e-3"   # or dall-e-3, dall-e-2
# Note: gpt-image-1 minimum is 1024x1024; use 256x256 or 512x512 for dall-e-2
IMAGE_SIZE  = "1024x1024"

NUM_IMAGES = 5
METHOD     = "generation"
TAG        = "aspect-based image generation (smoke)"
IMAGE_EXT  = ".jpg"


def main():
    print(f"[ImageGeneration-Smoke] model={MODEL_NAME} | num_images={NUM_IMAGES} | size={IMAGE_SIZE}")
    print(f"[ImageGeneration-Smoke] input={INPUT_JSONL} (3 arguments)")

    with initialize(config_path="../config", version_base="1.3"):
        cfg_dict = compose(
            config_name="config",
            overrides=[
                "meta.experiment_name=image_generation_smoke",
                "meta.run_group=image_generation_smoke",
            ],
        )

    cfg: AppConfig = dictcfg_to_appcfg(cfg_dict)

    cfg.data.mode = "file"
    cfg.data.file_path = str(INPUT_JSONL)

    cfg.model = ModelConfig(
        model_type="image_generation",
        backend="openai_image",
        model_name=MODEL_NAME,
        image_size=IMAGE_SIZE,
        num_images=1,
    )

    cfg.pipeline.stages = [
        PipelineStageConfig(
            eval_name="generate_images",
            stage_type="image_generation",
            config_override={
                "input_field": "claim",
                "num_images":  NUM_IMAGES,
                "method":      METHOD,
                "tag":         TAG,
                "image_ext":   IMAGE_EXT,
            },
        )
    ]

    cfg.output_dir = str(OUTPUT_ROOT)

    run_pipeline(cfg)


if __name__ == "__main__":
    main()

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
INPUT_JSONL = Path("data/canonical/arguments_canonical.jsonl")
OUTPUT_ROOT = Path("output/image_generation")
MODEL_NAME  =  "dall-e-3" # "gpt-image-1-mini"  gpt-image-1.5  "gpt-image-1" or dall-e-3, dall-e-2
IMAGE_SIZE  = "1024x1024"

# Run metadata written into results.jsonl (mirrors submitted-run format)
NUM_IMAGES = 5
METHOD     = "generation"
TAG        = "aspect-based image generation"
IMAGE_EXT  = ".jpg"
MAX_WORKERS = 3

def main():
    print(f"[ImageGeneration] model={MODEL_NAME} | num_images={NUM_IMAGES} | size={IMAGE_SIZE}")
    
    # 1. Base Config
    # We can perform a minimal hydra compose or build AppConfig manually since we are overriding most things
    # But using compose ensures defaults are set
    with initialize(config_path="../config", version_base="1.3"):
        cfg_dict = compose(
            config_name="config",
            overrides=[
                "meta.experiment_name=image_generation",
                "meta.run_group=image_generation",
            ],
        )
    
    cfg: AppConfig = dictcfg_to_appcfg(cfg_dict)

    # 2. Configure Data (Unified Pipeline)
    cfg.data.mode = "file"
    cfg.data.file_path = str(INPUT_JSONL)
    # The default input field for ImageGenerationStage is "claim", but can be overridden in stage config
    
    # 3. Configure Model (Global Image Model)
    # We are setting up an ImageGenerationModel wrapping OpenAIImageBackend
    cfg.model = ModelConfig(
        model_type="image_generation", 
        backend="openai_image",
        model_name=MODEL_NAME,
        image_size=IMAGE_SIZE,
        num_images=1
    )
    
    # 4. Configure Pipeline Stage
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
                "max_workers": MAX_WORKERS,
            },
        )
    ]
    
    cfg.output_dir = str(OUTPUT_ROOT)

    # 5. Run
    run_pipeline(cfg)

if __name__ == "__main__":
    main()

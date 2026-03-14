from pathlib import Path
import sys

# Allow direct execution from repository root/subfolders.
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.utils.config_walker import scan_dirs_for_configs
from experiments.utils.filters.filter_runs import filter_runs_for_spec


# ======================================================
# CONFIG (edit variables)
# ======================================================
RUN_DIRS = ["output/aspect_generation"]
EXPERIMENT_NAME = "aspect_generation"
MODEL_NAME = None                     # exact match on model.model_name
MODEL_NAME_CONTAINS = "gpt-5-nano"    # substring match on model.model_name
RUN_GROUP_CONTAINS = None             # substring match on meta.run_group
DATASET_NAME = None              # str | list[str] | None
PROMPT_NBR = None                # int | list[int] | None


def main():
    runs = scan_dirs_for_configs(dirs=RUN_DIRS)

    filtered = filter_runs_for_spec(
        runs,
        experiment_names=EXPERIMENT_NAME,
        model_name=MODEL_NAME,
        model_name_contains=MODEL_NAME_CONTAINS,
        run_group_contains=RUN_GROUP_CONTAINS,
        dataset_name=DATASET_NAME,
        prompt_nbr=PROMPT_NBR,
    )

    filtered = sorted(filtered, key=lambda r: str(r["run_dir"]))

    print(f"Total successful runs scanned: {len(runs)}")
    print(f"Matching runs: {len(filtered)}")

    for idx, r in enumerate(filtered, start=1):
        cfg = r["config"]
        meta = cfg.get("meta", {})
        model = cfg.get("model", {})
        data = cfg.get("data", {})
        llm = cfg.get("llm", {})

        print(f"\n[{idx}] {r['run_dir']}")
        print(f"  model: {model.get('model_name')}")
        print(f"  experiment: {meta.get('experiment_name')}")
        print(f"  run_group: {meta.get('run_group')}")
        print(f"  prompt_nbr: {meta.get('prompt_nbr')}")
        print(f"  dataset: {data.get('data_name')}")
        print(f"  llm_task: {llm.get('task_name')}")
        print(f"  config: {Path(r['config_path'])}")


if __name__ == "__main__":
    main()

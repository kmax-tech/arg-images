from typing import Any, Tuple
from src.prompts.prompt_debug_utils import save_prompt_debug_from_fields

class PipelineStageRunner:
    """
    Responsible for running a single pipeline stage.
    """

    def __init__(self, cfg, exp):
        self.cfg = cfg
        self.exp = exp

    # ------------------------------------------------------------------
    def execute_stage(
        self,
        stage_name,
        stage_cfg,
        stage_fn,
        current_artifacts,
        model,
        llm_cfg,
        data,
    ):
        print(f"\n▶ Stage: {stage_name}")

        stage_dir = self.exp.exp_dir / "artifacts" / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)
        done_file = stage_dir / "_completed"

        # RESUME
        if done_file.exists():
            print(f"⏩ Skipping '{stage_name}' (already completed)")
            saved_artifacts = self.exp.load_stage_artifacts(stage_name)
            # TODO: If skipping, we might need to recover the 'data' if subsequent stages depend on it.
            # This is tricky without persisting the full dataset at every stage.
            # For now, we assume resumption relies on disk artifacts or that 'data' strictly grows/modifies in memory
            # and might need reload. 
            # If the user wants robust resumption of data transformation, we should save intermediate datasets.
            return {}, saved_artifacts, None

        # Validate required inputs
        required = getattr(stage_cfg, "required_inputs", []) or []
        for key in required:
            if key not in current_artifacts:
                raise ValueError(
                    f"Stage '{stage_name}' missing required input: '{key}'"
                )

        # Inject stage_dir into artifacts temporarily so stages can use it
        current_artifacts["_stage_dir"] = stage_dir

        from src.stages.base import PipelineStage
        import inspect

        if inspect.isclass(stage_fn) and issubclass(stage_fn, PipelineStage):
            # Instantiate and run
            stage_instance = stage_fn()
            result: Tuple[dict, dict, Any] = stage_instance.run(
                model=model,
                data=data,
                cfg=self.cfg,
                artifacts=current_artifacts,
                stage_cfg=stage_cfg
            )
        else:
            raise TypeError(
                f"Stage '{stage_name}' (impl: {stage_fn}) is not a valid PipelineStage class. "
                "Functional stages are no longer supported."
            )
        
        # Normalize result
        if isinstance(result, tuple):
            if len(result) == 2:
                new_metrics, stage_artifacts = result
                new_data = None
            elif len(result) == 3:
                new_metrics, stage_artifacts, new_data = result
            else:
                 raise ValueError(f"Stage '{stage_name}' returned tuple of length {len(result)}, expected 2 or 3.")
        else:
             raise ValueError(f"Stage '{stage_name}' must return a tuple (metrics, artifacts, [data]).")

        # Optional prompt-debug payload provided by stage.
        # Internal key: do not persist it as stage artifact.
        prompt_debug = None
        if isinstance(stage_artifacts, dict):
            prompt_debug = stage_artifacts.pop("__prompt_debug", None)

        if prompt_debug:
            try:
                save_prompt_debug_from_fields(
                    template_name=prompt_debug["template_name"],
                    fields=prompt_debug["fields"],
                    output_dir=stage_dir,
                )
            except Exception as e:
                print(f"⚠️ Could not save prompt debug: {e}")

        # Save through ExperimentManager
        self.exp.save_stage_outputs(stage_name, new_metrics, stage_artifacts)

        done_file.write_text("done")
        return new_metrics, stage_artifacts, new_data

from src.pipeline.registry import register_stage
from src.utils.llm_batching import run_llm_batched


# ============================================================
# BAYESIAN PROBABILITY GENERATION
# ============================================================


from src.stages.base import PipelineStage
from src.stages.llm import LLMStage

# ============================================================
# BAYESIAN PROBABILITY GENERATION
# ============================================================

@register_stage("bayes_generate")
class BayesGenerateStage(LLMStage):
    """
    Generates Bayesian probabilities using LLM.
    """
    def run(self, model, data, cfg, artifacts, stage_cfg=None):
        print("\n--- Stage 1: Bayesian Probability Generation ---")

        if artifacts is None:
            artifacts = {}

        batch_size = getattr(cfg.llm, "batch_size", 300)
        
        # run_llm_batched usage looks standard here.
        prob_list = run_llm_batched(model, data, batch_size)

        # Legacy pipeline data support
        pipeline_data = artifacts.get("pipeline_data")
        if pipeline_data:
            pipeline_data.add_output(
                stage_name="bayes_generate",
                field="raw_probs",
                values=prob_list,
            )

        new_artifacts = {
            "bayes_generate.raw_probs": prob_list
        }

        new_metrics = {
            "count": len(prob_list),
        }

        # Note: Functional stage didn't return data, but PipelineStage.run expects (metrics, artifacts, data)
        # We return unmodified data
        return new_metrics, new_artifacts, data


# ============================================================
# BAYESIAN COMPUTATION (SAFE)
# ============================================================

@register_stage("bayes_compute")
class BayesComputeStage(PipelineStage):
    """
    Computes Bayesian updates and classifications.
    """
    def run(self, model, data, cfg, artifacts, stage_cfg=None):
        print("\n--- Stage 2: Bayesian Computation ---")

        if artifacts is None:
            raise ValueError(
                "Pipeline stage bayes_compute requires artifacts from previous stage"
            )

        required_key = "bayes_generate.raw_probs"
        if required_key not in artifacts:
            raise ValueError(
                f"bayes_compute requires '{required_key}' produced by bayes_generate"
            )

        prob_list = artifacts[required_key]
        results = []

        def _safe_float(x):
            try:
                return float(x)
            except (TypeError, ValueError):
                return None

        for idx, item in enumerate(prob_list):
            sample_id = item.get("id", None)
            prob_dict = item.get("prediction", {})

            P_C = _safe_float(prob_dict.get("P_C"))
            P_E_given_C = _safe_float(prob_dict.get("P_E_given_C"))
            P_E_given_not_C = _safe_float(prob_dict.get("P_E_given_not_C"))

            # 🚨 Invalid probability case
            if P_C is None or P_E_given_C is None or P_E_given_not_C is None:
                print(
                    f"[WARN][bayes_compute] Sample {sample_id} has invalid probabilities: "
                    f"{prob_dict}"
                )

                results.append(
                    {
                        "id": sample_id,
                        "prob_C": P_C,
                        "prob_E_given_C": P_E_given_C,
                        "prob_E_given_not_C": P_E_given_not_C,
                        "prob_C_given_E": None,
                        "delta": None,
                        "classification": None,
                        "status": "not_processed",
                        "reason": "invalid_probability_values",
                    }
                )
                continue

            # ✅ Bayesian update
            numerator = P_E_given_C * P_C
            denominator = numerator + P_E_given_not_C * (1 - P_C)
            P_C_given_E = numerator / denominator if denominator else 0.0

            delta = P_C_given_E - P_C

            if delta < 0.10:
                cls = "fallacious"
            elif delta < 0.25:
                cls = "weak argument"
            else:
                cls = "strong argument"

            results.append(
                {
                    "id": sample_id,
                    "prob_C": P_C,
                    "prob_E_given_C": P_E_given_C,
                    "prob_E_given_not_C": P_E_given_not_C,
                    "prob_C_given_E": P_C_given_E,
                    "delta": delta,
                    "classification": cls,
                    "status": "processed",
                }
            )

        pipeline_data = artifacts.get("pipeline_data")
        if pipeline_data:
            pipeline_data.add_output(
                stage_name="bayes_compute",
                field="bayes_results",
                values=results,
            )

        new_metrics = {
            "count_total": len(results),
            "count_processed": sum(r["status"] == "processed" for r in results),
            "count_skipped": sum(r["status"] != "processed" for r in results),
        }

        new_artifacts = {
            "bayes_compute.bayes_results": results
        }

        return new_metrics, new_artifacts, data


import re
from src.pipeline.registry import register_stage
from src.utils.stage_utils import require_artifacts
from src.stages.base import PipelineStage
from src.stages.llm import LLMStage


# ============================================================
# GLOBALS
# ============================================================

TOKEN_PATTERN = re.compile(r"\w+")
EMB_MODEL = None


# ============================================================
# UTILITIES
# ============================================================


def tokenize(text):
    return set(TOKEN_PATTERN.findall(text.lower()))


def span_overlap(a, b):
    ta = tokenize(a)
    tb = tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    global EMB_MODEL
    if EMB_MODEL is None:
        EMB_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return EMB_MODEL


# ============================================================
# HUNGARIAN MATCHING
# ============================================================


def hungarian_by_embedding(gold_texts, pred_texts):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    emb_model = get_embedding_model()

    gold_emb = emb_model.encode(gold_texts, convert_to_tensor=False)
    pred_emb = emb_model.encode(pred_texts, convert_to_tensor=False)

    sim = np.dot(gold_emb, np.transpose(pred_emb))
    cost = 1 - sim

    rows, cols = linear_sum_assignment(cost)
    return list(zip(rows, cols))


# ============================================================
# ROLE METRICS
# ============================================================


def compute_role_metrics(y_true, y_pred):
    from sklearn.metrics import (
        classification_report,
        precision_recall_fscore_support,
        accuracy_score,
    )

    unique = sorted(set(y_true))
    label2id = {lbl: i for i, lbl in enumerate(unique)}

    y_true_enc = [label2id[x] for x in y_true]
    y_pred_enc = [label2id[x] for x in y_pred]

    micro_p, micro_r, micro_f, _ = precision_recall_fscore_support(
        y_true_enc, y_pred_enc, average="micro", zero_division=0
    )
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y_true_enc, y_pred_enc, average="macro", zero_division=0
    )
    acc = accuracy_score(y_true_enc, y_pred_enc)

    print("\n--- ROLE CLASSIFICATION REPORT ---")
    print(classification_report(y_true_enc, y_pred_enc, target_names=unique, digits=3))

    return {
        "role_accuracy": acc,
        "role_micro_precision": micro_p,
        "role_micro_recall": micro_r,
        "role_micro_f1": micro_f,
        "role_macro_precision": macro_p,
        "role_macro_recall": macro_r,
        "role_macro_f1": macro_f,
    }


# ============================================================
# SPAN METRICS (BASE)
# ============================================================


def compute_span_metrics(
    gold_segments, pred_segments, matches, y_true_roles, y_pred_roles
):
    import numpy as np

    overlaps = []
    overlaps_correct = []
    overlaps_incorrect = []

    for (gi, pi), true_r, pred_r in zip(matches, y_true_roles, y_pred_roles):
        ov = span_overlap(gold_segments[gi]["text"], pred_segments[pi]["text"])
        overlaps.append(ov)

        if true_r == pred_r:
            overlaps_correct.append(ov)
        else:
            overlaps_incorrect.append(ov)

    return {
        "avg_span_overlap_all": float(np.mean(overlaps)) if overlaps else 0.0,
        "avg_span_overlap_correct_roles": (
            float(np.mean(overlaps_correct)) if overlaps_correct else 0.0
        ),
        "avg_span_overlap_incorrect_roles": (
            float(np.mean(overlaps_incorrect)) if overlaps_incorrect else 0.0
        ),
    }


# ============================================================
# EXPERIMENT 1: PREMISE–CLAIM OVERLAP
# ============================================================


def compute_premise_claim_overlap(gold_segments, pred_segments, matches):
    import numpy as np

    claim_as_premise = []
    premise_as_claim = []

    for gi, pi in matches:
        gold_role = gold_segments[gi]["role"]
        pred_role = pred_segments[pi]["role"]

        ov = span_overlap(
            gold_segments[gi]["text"],
            pred_segments[pi]["text"],
        )

        if gold_role == "claim" and pred_role == "premise":
            claim_as_premise.append(ov)

        if gold_role == "premise" and pred_role == "claim":
            premise_as_claim.append(ov)

    return {
        "claim_as_premise_overlap": (
            float(np.mean(claim_as_premise)) if claim_as_premise else 0.0
        ),
        "premise_as_claim_overlap": (
            float(np.mean(premise_as_claim)) if premise_as_claim else 0.0
        ),
        "num_claim_as_premise": len(claim_as_premise),
        "num_premise_as_claim": len(premise_as_claim),
    }


# ============================================================
# EXPERIMENT 2: TOKEN OVERLAP @ THRESHOLD
# ============================================================


def compute_span_overlap_thresholds(
    gold_segments,
    pred_segments,
    matches,
    thresholds=(0.3, 0.5, 0.7),
):
    results = {}

    for tau in thresholds:
        correct = 0
        for gi, pi in matches:
            ov = span_overlap(
                gold_segments[gi]["text"],
                pred_segments[pi]["text"],
            )
            if ov >= tau:
                correct += 1

        total = len(matches)
        results[f"span_recall@{tau}"] = correct / total if total > 0 else 0.0
        results[f"span_correct@{tau}"] = correct

    results["span_total"] = len(matches)
    return results


# ============================================================
# PREDICTION NORMALIZATION
# ============================================================


def convert_pred_to_segments(pred):
    segs = [{"role": "claim", "text": pred["claim"]}]
    for p in pred.get("premises", []):
        segs.append({"role": "premise", "text": p})
    return segs


# ============================================================
# STAGE 1: GENERATION
# ============================================================

@register_stage("hungarian_generate")
class HungarianGenerateStage(LLMStage):
    """
    Generates predictions using LLM for Hungarian matching.
    """
    def run(self, model, data, cfg, artifacts, stage_cfg=None):
        print("\n--- Stage 1: Hungarian Generation ---")

        if artifacts is None:
            artifacts = {}

        # Use base LLMStage defaults or simple overrides? 
        # The functional version called `model.predict_dataset(data)` directly.
        # LLMStage.run calls `self.run_llm_batched`... 
        # But `model.predict_dataset` might be a wrapper around that or custom logic.
        # Let's inspect `model.predict_dataset` if we can. 
        # Assume `model.predict_dataset` is the intended entry point for this specific model type.
        
        # If we inherit from LLMStage, we might want to override `run` to keep custom behavior
        # OR migrate to `run_llm_batched` if compatible.
        # The usage `pred_list = model.predict_dataset(data)` suggests the model encapsulates the loop.
        
        pred_list = model.predict_dataset(data)

        outputs = []
        # Support both object and list data
        test_idx = data.test_idx if hasattr(data, "test_idx") else [x["id"] for x in data]
        
        for idx, pred in zip(test_idx, pred_list):
            outputs.append(
                {
                    "arg_idx": idx,
                    "llm_output": pred,
                }
            )

        pipeline_data = artifacts.get("pipeline_data")
        if pipeline_data:
            pipeline_data.add_output(
                stage_name="hungarian_generate",
                field="predictions",
                values=outputs,
            )

        return {"count": len(outputs)}, {"hungarian_generate.predictions": outputs}, data


# ============================================================
# STAGE 2: MATCHING + METRICS
# ============================================================

@register_stage("hungarian_compute")
class HungarianComputeStage(PipelineStage):
    """
    Computes Hungarian matching metrics from predictions.
    """
    def run(self, model, data, cfg, artifacts, stage_cfg=None):
        import numpy as np

        print("\n--- Stage 2: Hungarian Matching & Metrics ---")

        artifacts = require_artifacts(
            artifacts,
            required_keys=["hungarian_generate.predictions"],
            stage_name="hungarian_compute",
        )

        pred_items = artifacts["hungarian_generate.predictions"]
        
        # Access components. If data is list, this might fail unless data has attribute 'components'
        # The legacy code assumed data.components
        gold_components_list = data.components 

        all_true_roles = []
        all_pred_roles = []
        span_metrics_list = []
        pc_overlap_list = []
        threshold_metrics_list = []

        artifacts_out = {"hungarian": []}

        for item in pred_items:
            gold_idx = item["arg_idx"]
            pred_struct = item["llm_output"]["prediction"]

            gold_segments = [
                {"role": c["type"], "text": c["text"]}
                for c in gold_components_list[gold_idx]
            ]
            pred_segments = convert_pred_to_segments(pred_struct)

            matches = hungarian_by_embedding(
                [g["text"] for g in gold_segments],
                [p["text"] for p in pred_segments],
            )

            y_true = [gold_segments[i]["role"] for i, _ in matches]
            y_pred = [pred_segments[j]["role"] for _, j in matches]

            all_true_roles.extend(y_true)
            all_pred_roles.extend(y_pred)

            span_m = compute_span_metrics(
                gold_segments, pred_segments, matches, y_true, y_pred
            )
            pc_overlap = compute_premise_claim_overlap(
                gold_segments, pred_segments, matches
            )
            thresh_m = compute_span_overlap_thresholds(
                gold_segments, pred_segments, matches
            )

            span_metrics_list.append(span_m)
            pc_overlap_list.append(pc_overlap)
            threshold_metrics_list.append(thresh_m)

            artifacts_out["hungarian"].append(
                {
                    "arg_idx": gold_idx,
                    "gold": gold_segments,
                    "pred": pred_segments,
                    "matches": matches,
                    "span_metrics": span_m,
                    "premise_claim_overlap": pc_overlap,
                    "span_overlap_thresholds": thresh_m,
                }
            )

        role_metrics = compute_role_metrics(all_true_roles, all_pred_roles)

        final_metrics = {
            **role_metrics,
            "span_avg_all": float(
                np.mean([m["avg_span_overlap_all"] for m in span_metrics_list])
            ),
            "span_avg_correct_roles": float(
                np.mean([m["avg_span_overlap_correct_roles"] for m in span_metrics_list])
            ),
            "span_avg_incorrect_roles": float(
                np.mean([m["avg_span_overlap_incorrect_roles"] for m in span_metrics_list])
            ),
            "claim_as_premise_overlap": (
                float(
                    np.mean(
                        [
                            m["claim_as_premise_overlap"]
                            for m in pc_overlap_list
                            if m["num_claim_as_premise"] > 0
                        ]
                    )
                )
                if pc_overlap_list
                else 0.0
            ),
            "premise_as_claim_overlap": (
                float(
                    np.mean(
                        [
                            m["premise_as_claim_overlap"]
                            for m in pc_overlap_list
                            if m["num_premise_as_claim"] > 0
                        ]
                    )
                )
                if pc_overlap_list
                else 0.0
            ),
        }

        for tau in (0.3, 0.5, 0.7):
            final_metrics[f"span_recall@{tau}"] = float(
                np.mean([m[f"span_recall@{tau}"] for m in threshold_metrics_list])
            )

        pipeline_data = artifacts.get("pipeline_data")
        if pipeline_data:
            pipeline_data.add_output(
                stage_name="hungarian_compute",
                field="results",
                values=artifacts_out["hungarian"],
            )

        return final_metrics, artifacts_out, data


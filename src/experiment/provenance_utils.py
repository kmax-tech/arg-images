# src/experiment/provenance_utils.py

def llm_provenance(model, llm_cfg, meta_cfg) -> dict:
    """
    Extracts provenance information for an LLM run.
    """
    return {
        "run_id": getattr(meta_cfg, "run_id", "unknown"),
        "backend": getattr(model.backend, "name", "unknown") if hasattr(model, "backend") else "unknown",
        "model": {
            "type": getattr(model.model_cfg, "model_type", "unknown") if hasattr(model, "model_cfg") else "unknown",
            "name": getattr(model.model_cfg, "model_name", "unknown") if hasattr(model, "model_cfg") else "unknown",
            "temperature": getattr(model.model_cfg, "temperature", None) if hasattr(model, "model_cfg") else None,
        },
        "prompt": {
            "template": getattr(llm_cfg, "template", "unknown"),
            "template_version": getattr(model.template, "version", "unknown") if hasattr(model, "template") else "unknown",
            "prompt_nbr": getattr(meta_cfg, "prompt_nbr", 1),
        },
        "parser": {
            "name": getattr(llm_cfg, "parser", "unknown"),
            "cache_id": getattr(model.parser, "cache_id", "unknown") if hasattr(model, "parser") else "unknown",
        },
    }

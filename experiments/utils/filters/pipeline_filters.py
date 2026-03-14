def filter_by_first_eval_stage(
    runs: list[dict],
    *,
    eval_name: str,
) -> list[dict]:
    """
    Keep only runs whose first eval_pipeline stage matches eval_name.
    """
    filtered = []

    for r in runs:
        stages = r.get("eval_stages", [])
        if not stages:
            continue

        if stages[0].get("eval_name") == eval_name:
            filtered.append(r)

    return filtered




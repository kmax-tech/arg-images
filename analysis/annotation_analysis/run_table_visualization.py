"""
Annotation agreement table: Cohen's kappa per topic × team,
plus merged-label distribution (mean-then-round).
"""
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
from analysis.annotation_analysis.run_analysis import extract_annotations


# ── helpers ──────────────────────────────────────────────────────────

def _round_to_int_label(x):
    """Round float score (0.0/0.5/1.0) to integer label (0/1/2)."""
    return round(float(x) * 2)


def _cohen_kappa_for_group(group):
    """Compute Cohen's kappa for a group with exactly 2 annotators."""
    pivot = group.pivot_table(
        index=["image", "aspect"],
        columns="annotator",
        values="value_ord",
    )
    pivot = pivot.dropna()
    if len(pivot) < 2 or pivot.shape[1] < 2:
        return np.nan, len(pivot)

    a, b = pivot.iloc[:, 0], pivot.iloc[:, 1]
    labels_a = a.map(lambda x: f"{x:.6g}")
    labels_b = b.map(lambda x: f"{x:.6g}")
    try:
        kappa = cohen_kappa_score(labels_a, labels_b)
    except ValueError:
        kappa = np.nan
    return kappa, len(pivot)


def _merged_label_distribution(group):
    """
    Merge two annotators' scores per (image, aspect) via mean-then-round.
    Return counts per merged label.
    """
    pivot = group.pivot_table(
        index=["image", "aspect"],
        columns="annotator",
        values="value_ord",
    )
    pivot = pivot.dropna()
    if pivot.empty:
        return Counter()

    means = pivot.mean(axis=1)
    merged = means.map(_round_to_int_label)
    return Counter(merged)


def _disagreement_patterns(group):
    """
    Count how often each (score_a, score_b) pair occurs where a != b.
    Returns Counter keyed by canonical tuple (min, max).
    """
    pivot = group.pivot_table(
        index=["image", "aspect"],
        columns="annotator",
        values="value_ord",
    )
    pivot = pivot.dropna()
    if pivot.empty or pivot.shape[1] < 2:
        return Counter(), 0

    a, b = pivot.iloc[:, 0], pivot.iloc[:, 1]
    patterns: Counter[tuple[int, int]] = Counter()
    n_disagree = 0
    for va, vb in zip(a, b):
        la, lb = _round_to_int_label(va), _round_to_int_label(vb)
        if la != lb:
            key = (min(la, lb), max(la, lb))
            patterns[key] += 1
            n_disagree += 1
    return patterns, n_disagree


def _load_raw_records(jsonl_path):
    """Load raw JSONL records from one or more paths."""
    paths = [jsonl_path] if isinstance(jsonl_path, (str, Path)) else list(jsonl_path)
    records = []
    for p in paths:
        for line in Path(p).open():
            records.append(json.loads(line))
    return records


def _per_annotator_image_scores(records):
    """
    For each record, compute per-annotator image score using benevolent method:
    1) Transform each aspect score to 0-2 scale
    2) Ceil each aspect score
    3) Average ceiled aspect scores
    4) Ceil final score → integer in {0, 1, 2}
    Mirrors _score_image_benevolent but per annotator (not cross-annotator).
    """
    rows = []
    for r in records:
        team = r["team"]
        img = r["image_id"]
        anns = r.get("annotations", {})
        annotators = list(anns.keys())
        if len(annotators) < 2:
            continue
        scores = {}
        for ann_id in annotators:
            vals = [math.ceil(float(a["score"]) * 2.0)
                    for a in anns[ann_id] if a.get("score") is not None]
            if vals:
                scores[ann_id] = math.ceil(sum(vals) / len(vals))
        if len(scores) >= 2:
            a1, a2 = annotators[0], annotators[1]
            rows.append({
                "team": team,
                "image": img,
                "a1": scores[a1],
                "a2": scores[a2],
            })
    return rows


# ── main ─────────────────────────────────────────────────────────────

def build_agreement_table(jsonl_path):
    df = extract_annotations(jsonl_path)

    # Enrich with topic and team from the raw data
    raw_records = []
    paths = [jsonl_path] if isinstance(jsonl_path, (str, Path)) else list(jsonl_path)
    for p in paths:
        for line in Path(p).open():
            r = json.loads(line)
            raw_records.append(r)

    # Build lookup: image_id -> (team, topic)
    img_meta = {}
    for r in raw_records:
        img_id = r["image_id"]
        team = r["team"]
        topic = r["argument_id"].split("-")[0]
        img_meta[img_id] = (team, topic)

    # Map image -> (team, topic) in df
    df["team"] = df["image"].map(lambda x: img_meta.get(x, (None, None))[0])
    df["topic"] = df["image"].map(lambda x: img_meta.get(x, (None, None))[1])

    teams = sorted(df["team"].dropna().unique())
    topics = sorted(df["topic"].dropna().unique(), key=lambda x: int(x))

    rows = []
    for topic in topics:
        row = {"topic": topic}

        topic_df = df[df["topic"] == topic]

        # Overall kappa for this topic (across all teams)
        kappa_all, n_all = _cohen_kappa_for_group(topic_df)
        row["kappa_all"] = kappa_all
        row["n_all"] = n_all

        # Per-team kappa
        for team in teams:
            subset = topic_df[topic_df["team"] == team]
            kappa, n = _cohen_kappa_for_group(subset)
            row[f"kappa_{team}"] = kappa
            row[f"n_{team}"] = n

        # Merged label distribution (across all teams for this topic)
        dist = _merged_label_distribution(topic_df)
        total = sum(dist.values())
        for label in [0, 1, 2]:
            cnt = dist.get(label, 0)
            row[f"label_{label}"] = cnt
            row[f"pct_{label}"] = (cnt / total * 100) if total else 0.0
        row["n_merged"] = total

        # Disagreement patterns
        patterns, n_dis = _disagreement_patterns(topic_df)
        for pair in [(0, 1), (1, 2), (0, 2)]:
            row[f"dis_{pair}"] = patterns.get(pair, 0)
        row["n_disagree"] = n_dis

        rows.append(row)

    table = pd.DataFrame(rows)

    # ── totals / averages row ────────────────────────────────────────
    totals: dict[str, object] = {"topic": "ALL"}
    for col in table.columns:
        if col.startswith("kappa_"):
            totals[col] = table[col].mean()
        elif col.startswith("n_") or col.startswith("label_") or col.startswith("dis_") or col == "n_disagree":
            totals[col] = table[col].sum()
    totals["n_merged"] = table["n_merged"].sum()
    # Recompute percentages for ALL row from summed counts
    n_all_merged = totals["n_merged"]
    for label in [0, 1, 2]:
        cnt = totals[f"label_{label}"]
        totals[f"pct_{label}"] = (cnt / n_all_merged * 100) if n_all_merged else 0.0
    table = pd.concat([table, pd.DataFrame([totals])], ignore_index=True)

    return table, teams


def build_system_table(jsonl_path):
    """Rows = systems (teams), columns = kappa + merged label distribution."""
    df = extract_annotations(jsonl_path)

    # Enrich with team from raw data
    raw_records = []
    paths = [jsonl_path] if isinstance(jsonl_path, (str, Path)) else list(jsonl_path)
    for p in paths:
        for line in Path(p).open():
            raw_records.append(json.loads(line))

    img_meta = {}
    for r in raw_records:
        img_meta[r["image_id"]] = r["team"]

    df["team"] = df["image"].map(lambda x: img_meta.get(x))
    teams = sorted(df["team"].dropna().unique())

    rows = []
    for team in teams:
        subset = df[df["team"] == team]
        kappa, n = _cohen_kappa_for_group(subset)
        dist = _merged_label_distribution(subset)
        total = sum(dist.values())
        row: dict[str, object] = {
            "system": team,
            "kappa": kappa,
            "n": n,
        }
        for label in [0, 1, 2]:
            cnt = dist.get(label, 0)
            row[f"label_{label}"] = cnt
            row[f"pct_{label}"] = (cnt / total * 100) if total else 0.0
        row["total"] = total

        patterns, n_dis = _disagreement_patterns(subset)
        for pair in [(0, 1), (1, 2), (0, 2)]:
            row[f"dis_{pair}"] = patterns.get(pair, 0)
        row["n_disagree"] = n_dis
        rows.append(row)

    table = pd.DataFrame(rows)

    # Totals row
    totals: dict[str, str | int | float] = {"system": "ALL"}
    totals["kappa"] = table["kappa"].mean()
    sum_cols = ["n", "label_0", "label_1", "label_2", "total",
                "dis_(0, 1)", "dis_(1, 2)", "dis_(0, 2)", "n_disagree"]
    for col in sum_cols:
        totals[col] = table[col].sum()
    for label in [0, 1, 2]:
        totals[f"pct_{label}"] = (float(totals[f"label_{label}"]) / float(totals["total"]) * 100) if totals["total"] else 0.0
    table = pd.concat([table, pd.DataFrame([totals])], ignore_index=True)

    return table


def format_system_table(table):
    rename = {
        "system": "System",
        "kappa": "κ",
        "n": "n",
        "label_0": "#0",
        "pct_0": "%0",
        "label_1": "#1",
        "pct_1": "%1",
        "label_2": "#2",
        "pct_2": "%2",
        "total": "total",
        "dis_(0, 1)": "dis 0↔1",
        "dis_(1, 2)": "dis 1↔2",
        "dis_(0, 2)": "dis 0↔2",
        "n_disagree": "n_dis",
    }
    display = table.rename(columns=rename)

    col_order = ["System", "κ", "n",
                 "#0", "%0", "#1", "%1", "#2", "%2", "total",
                 "dis 0↔1", "dis 1↔2", "dis 0↔2", "n_dis"]
    display = display[[c for c in col_order if c in display.columns]]

    display["κ"] = display["κ"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—").astype(str)
    for c in ["n", "#0", "#1", "#2", "total", "dis 0↔1", "dis 1↔2", "dis 0↔2", "n_dis"]:
        if c in display.columns:
            display[c] = display[c].map(lambda x: str(int(x)) if pd.notna(x) else "—")
    for c in ["%0", "%1", "%2"]:
        if c in display.columns:
            display[c] = display[c].map(lambda x: f"{x:.1f}" if pd.notna(x) else "—")
    return display


def build_image_table(jsonl_path):
    """
    Image-level agreement table.
    Per annotator: mean of aspect scores (0-1 → 0-2 scale), rounded to int {0,1,2}.
    Then Cohen's kappa between annotators at image level, per system.
    """
    raw_records = _load_raw_records(jsonl_path)
    img_rows = _per_annotator_image_scores(raw_records)
    df = pd.DataFrame(img_rows)

    teams = sorted(df["team"].unique())
    labels = [0, 1, 2]

    rows = []
    for team in teams:
        sub = df[df["team"] == team]
        la, lb = sub["a1"].astype(str), sub["a2"].astype(str)
        kappa_uw = cohen_kappa_score(la, lb)
        kappa_lw = cohen_kappa_score(la, lb, weights="linear")
        kappa_qw = cohen_kappa_score(la, lb, weights="quadratic")

        # Label distribution (mean of both annotators, rounded)
        merged = ((sub["a1"] + sub["a2"]) / 2).round().astype(int)
        dist = Counter(merged)
        total = len(merged)

        # Disagreement patterns on integer scale
        patterns: Counter[tuple[int, int]] = Counter()
        n_dis = 0
        for va, vb in zip(sub["a1"], sub["a2"]):
            if va != vb:
                key = (min(va, vb), max(va, vb))
                patterns[key] += 1
                n_dis += 1

        row: dict[str, object] = {
            "system": team,
            "κ": kappa_uw,
            "κ_lin": kappa_lw,
            "κ_quad": kappa_qw,
            "n": total,
        }
        for lbl in labels:
            cnt = dist.get(lbl, 0)
            row[f"#{lbl}"] = cnt
            row[f"%{lbl}"] = (cnt / total * 100) if total else 0.0
        for pair in [(0, 1), (1, 2), (0, 2)]:
            row[f"dis {pair[0]}↔{pair[1]}"] = patterns.get(pair, 0)
        row["n_dis"] = n_dis
        rows.append(row)

    table = pd.DataFrame(rows)

    # ALL row
    all_la = df["a1"].astype(str)
    all_lb = df["a2"].astype(str)
    totals: dict[str, object] = {
        "system": "ALL",
        "κ": cohen_kappa_score(all_la, all_lb),
        "κ_lin": cohen_kappa_score(all_la, all_lb, weights="linear"),
        "κ_quad": cohen_kappa_score(all_la, all_lb, weights="quadratic"),
        "n": len(df),
    }
    all_merged = ((df["a1"] + df["a2"]) / 2).round().astype(int)
    all_dist = Counter(all_merged)
    for lbl in labels:
        cnt = all_dist.get(lbl, 0)
        totals[f"#{lbl}"] = cnt
        totals[f"%{lbl}"] = (cnt / len(df) * 100) if len(df) else 0.0
    for pair in [(0, 1), (1, 2), (0, 2)]:
        totals[f"dis {pair[0]}↔{pair[1]}"] = sum(r.get(f"dis {pair[0]}↔{pair[1]}", 0) for r in rows)
    totals["n_dis"] = sum(r.get("n_dis", 0) for r in rows)
    table = pd.concat([table, pd.DataFrame([totals])], ignore_index=True)

    return table


def format_image_table(table):
    display = table.copy()
    for c in ["κ", "κ_lin", "κ_quad"]:
        display[c] = display[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—").astype(str)
    for c in ["n", "#0", "#1", "#2", "dis 0↔1", "dis 1↔2", "dis 0↔2", "n_dis"]:
        if c in display.columns:
            display[c] = display[c].map(lambda x: str(int(x)) if pd.notna(x) else "—")
    for c in ["%0", "%1", "%2"]:
        if c in display.columns:
            display[c] = display[c].map(lambda x: f"{x:.1f}" if pd.notna(x) else "—")
    return display


def format_table(table, teams):
    """Pretty-print the table."""
    rename = {
        "topic": "Topic",
        "kappa_all": "κ (all)",
        "n_all": "n",
    }
    for t in teams:
        short = t.replace("imagebaseline", "ib")
        rename[f"kappa_{t}"] = f"κ ({short})"
        rename[f"n_{t}"] = f"n ({short})"

    rename["label_0"] = "#0"
    rename["pct_0"] = "%0"
    rename["label_1"] = "#1"
    rename["pct_1"] = "%1"
    rename["label_2"] = "#2"
    rename["pct_2"] = "%2"
    rename["n_merged"] = "total"
    rename["dis_(0, 1)"] = "dis 0↔1"
    rename["dis_(1, 2)"] = "dis 1↔2"
    rename["dis_(0, 2)"] = "dis 0↔2"
    rename["n_disagree"] = "n_dis"

    display = table.rename(columns=rename)

    # Format kappa columns
    kappa_cols = [c for c in display.columns if c.startswith("κ")]
    for c in kappa_cols:
        display[c] = display[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "—").astype(str)

    # Format int columns
    int_cols = [c for c in display.columns
                if c.startswith("n") or c.startswith("#") or c == "total"
                or c.startswith("dis ")]
    for c in int_cols:
        display[c] = display[c].map(lambda x: str(int(x)) if pd.notna(x) else "—")

    # Format percentage columns
    pct_cols = [c for c in display.columns if c.startswith("%")]
    for c in pct_cols:
        display[c] = display[c].map(lambda x: f"{x:.1f}" if pd.notna(x) else "—")

    return display


if __name__ == "__main__":
    from analysis.annotation_analysis import config as cfg

    input_paths = cfg.DATASETS[cfg.DATASET_KEY]

    table, teams = build_agreement_table(input_paths)
    display = format_table(table, teams)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 20)

    print("\n" + "=" * 120)
    print("TOPIC AGREEMENT TABLE")
    print("=" * 120)
    print(display.to_string(index=False))
    print("=" * 120)

    # System table
    sys_table = build_system_table(input_paths)
    sys_display = format_system_table(sys_table)

    print("\n" + "=" * 80)
    print("SYSTEM AGREEMENT TABLE")
    print("=" * 80)
    print(sys_display.to_string(index=False))
    print("=" * 80)

    # Image-level table
    img_table = build_image_table(input_paths)
    img_display = format_image_table(img_table)

    print("\n" + "=" * 120)
    print("IMAGE-LEVEL AGREEMENT TABLE (per-annotator mean of aspects, 0-2 scale, rounded)")
    print("=" * 120)
    print(img_display.to_string(index=False))
    print("=" * 120)

    # Save
    if cfg.SAVE_RESULTS:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        out = cfg.OUTPUT_DIR / "agreement_table_topics.csv"
        table.to_csv(out, index=False)
        print(f"\nSaved: {out}")

        out2 = cfg.OUTPUT_DIR / "agreement_table_systems.csv"
        sys_table.to_csv(out2, index=False)
        print(f"Saved: {out2}")

        out3 = cfg.OUTPUT_DIR / "agreement_table_images.csv"
        img_table.to_csv(out3, index=False)
        print(f"Saved: {out3}")

import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
from itertools import combinations
from sklearn.metrics import cohen_kappa_score
from data.concreteness.load_concreteness import load_concreteness_lexicon, get_concreteness_phrase
from data.imaginability.load_imaginability import load_imageability_lexicon, get_imageability_phrase


# =============================
# DATASET ADAPTER
# =============================

def adapt_score_format(data):
    """
    Canonical format: image_id + multiple annotators + numeric scores in [0, 1].
    Merge scripts are responsible for normalizing raw scores before this point.
    """
    records = []

    image = data.get("image_id")
    argument_id = data.get("argument_id")
    annotations = data.get("annotations", {})

    for annotator, aspects in annotations.items():
        for a in aspects:
            aspect = a.get("aspect", "").lower()
            score = a.get("score")

            if score is None:
                continue

            records.append({
                "image": image,
                "argument_id": argument_id,
                "aspect": aspect,
                "annotator": annotator,
                "value_ord": float(score),
                "value_float": float(score)
            })

    return records


# =============================
# Extract with adapter
# =============================

def _iter_records(path):
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = f.read().strip()

    if not raw:
        return []

    first_char = raw[0]

    if first_char == "[":
        payload = json.loads(raw)
        if isinstance(payload, list):
            return payload
        return [payload]

    if first_char == "{":
        # Could be JSONL (many lines) or single JSON object.
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if len(lines) > 1:
            return [json.loads(ln) for ln in lines]
        return [json.loads(raw)]

    raise ValueError(f"Unsupported JSON content in {path}")


def extract_annotations(input_paths):
    if isinstance(input_paths, (str, Path)):
        paths = [str(input_paths)]
    else:
        paths = [str(p) for p in input_paths]

    records = []

    for path in paths:
        for data in _iter_records(path):
            records.extend(adapt_score_format(data))

    return pd.DataFrame(records)


# =============================
# Ambiguity (multi-annotator)
# =============================

def compute_pairwise_ambiguity(df):
    pivot = df.pivot_table(
        index=["image", "aspect"],
        columns="annotator",
        values="value_float"
    )

    rows = []

    for idx, row in pivot.iterrows():
        values = row.dropna().values

        if len(values) < 2:
            continue

        diffs = [
            abs(a - b)
            for a, b in combinations(values, 2)
        ]

        rows.append({
            "image": idx[0],
            "aspect": idx[1],
            "ambiguity": np.mean(diffs)
        })

    return pd.DataFrame(rows)


# =============================
# Krippendorff alpha
# =============================

def krippendorff_alpha_ordinal(values_matrix):
    values_matrix = np.array(values_matrix)

    # Remove items with no ratings
    valid_mask = ~np.all(np.isnan(values_matrix), axis=0)
    values_matrix = values_matrix[:, valid_mask]

    if values_matrix.shape[1] < 2:
        return np.nan

    def delta(a, b):
        return (a - b) ** 2

    # Observed disagreement
    Do = 0
    n_Do = 0

    for i in range(values_matrix.shape[1]):
        item = values_matrix[:, i]
        item = item[~np.isnan(item)]

        for m in range(len(item)):
            for n in range(m + 1, len(item)):
                Do += delta(item[m], item[n])
                n_Do += 1

    if n_Do == 0:
        return np.nan

    Do /= n_Do

    # Expected disagreement (pairwise over all values)
    all_values = values_matrix[~np.isnan(values_matrix)]

    De = 0
    n_De = 0

    for i in range(len(all_values)):
        for j in range(i + 1, len(all_values)):
            De += delta(all_values[i], all_values[j])
            n_De += 1

    if n_De == 0:
        return np.nan

    De /= n_De

    if De == 0:
        return 1.0

    return 1 - (Do / De)



def compute_alpha_per_aspect(df):
    results = []

    for aspect, group in df.groupby("aspect"):
        pivot = group.pivot_table(
            index="image",
            columns="annotator",
            values="value_ord"
        )

        matrix = pivot.values.T
        alpha = krippendorff_alpha_ordinal(matrix)

        results.append({
            "aspect": aspect,
            "kripp_alpha": alpha,
            "n_items": pivot.shape[0]
        })

    return pd.DataFrame(results)

# =============================
# Global Krippendorff alpha
# =============================

def compute_global_alpha(df):
    """
    Computes Krippendorff's alpha across all image-aspect items.
    This is the main reliability measure (much more stable).
    """

    pivot = df.pivot_table(
        index=["image", "aspect"],
        columns="annotator",
        values="value_ord"
    )

    matrix = pivot.values.T
    alpha = krippendorff_alpha_ordinal(matrix)

    return alpha, pivot.shape[0]


def compute_pairwise_cohen_kappa(df):
    """
    Compute mean pairwise Cohen's kappa across annotator pairs on overlapping items.
    """
    pivot = df.pivot_table(
        index=["image", "aspect"],
        columns="annotator",
        values="value_ord"
    )

    annotators = list(pivot.columns)
    rows = []

    for a, b in combinations(annotators, 2):
        pair = pivot[[a, b]].dropna()
        if len(pair) < 2:
            continue

        labels_a = pair[a].map(lambda x: f"{x:.6g}")
        labels_b = pair[b].map(lambda x: f"{x:.6g}")
        all_labels = sorted(set(labels_a) | set(labels_b))
        if len(all_labels) == 1:
            kappa = 1.0
        else:
            kappa = cohen_kappa_score(labels_a, labels_b, labels=all_labels)
        rows.append({
            "annotator_a": a,
            "annotator_b": b,
            "kappa": float(kappa),
            "n_items": int(len(pair))
        })

    if not rows:
        return np.nan, pd.DataFrame(columns=["annotator_a", "annotator_b", "kappa", "n_items"])

    pairwise_df = pd.DataFrame(rows)
    return pairwise_df["kappa"].mean(), pairwise_df


def compute_kappa_per_aspect(df):
    """
    Compute mean pairwise Cohen's kappa per aspect across annotator pairs.
    Returns a DataFrame with columns: aspect, kappa, n_items.
    Low kappa = high disagreement.
    """
    pivot = df.pivot_table(
        index=["image", "aspect"],
        columns="annotator",
        values="value_ord"
    ).reset_index()

    annotators = [c for c in pivot.columns if c not in ("image", "aspect")]
    rows = []

    for aspect, group in pivot.groupby("aspect"):
        kappas = []
        n_items = None

        for a, b in combinations(annotators, 2):
            pair = group[[a, b]].dropna()
            if len(pair) < 2:
                continue

            labels_a = pair[a].map(lambda x: f"{x:.6g}")
            labels_b = pair[b].map(lambda x: f"{x:.6g}")

            # If both annotators used exactly the same single label, kappa = 1.0
            all_labels = sorted(set(labels_a) | set(labels_b))
            if len(all_labels) == 1:
                kappas.append(1.0)
                n_items = len(pair)
                continue

            try:
                kappa = cohen_kappa_score(labels_a, labels_b, labels=all_labels)
                kappas.append(kappa)
                n_items = len(pair)
            except ValueError:
                continue

        if kappas:
            rows.append({
                "aspect": aspect,
                "kappa": float(np.mean(kappas)),
                "n_items": n_items,
            })

    return pd.DataFrame(rows).sort_values("kappa")


def run_pruning_experiment(ann_df, aspect_concreteness, fractions):
    """
    Remove least concrete aspects by fraction and recompute reliability metrics.
    """
    available = aspect_concreteness["aspect"].tolist()
    results = []

    for frac in fractions:
        if frac <= 0 or frac >= 1:
            continue

        n_remove = int(np.floor(len(available) * frac))
        if n_remove < 1:
            continue

        to_remove = set(aspect_concreteness["aspect"].head(n_remove))
        subset = ann_df[~ann_df["aspect"].isin(to_remove)]

        if subset.empty:
            continue

        alpha, n_items = compute_global_alpha(subset)
        mean_kappa, _ = compute_pairwise_cohen_kappa(subset)

        results.append({
            "removed_fraction": frac,
            "removed_aspects": n_remove,
            "remaining_annotations": len(subset),
            "global_alpha": alpha,
            "mean_pairwise_kappa": mean_kappa,
            "n_items": n_items
        })

    return pd.DataFrame(results)


# =============================
# Main analysis
# =============================

def run_analysis(
    jsonl_path,
    concreteness_csv,
    imageability_csv=None,
    show_plots=True,
    prune_fractions=(0.1, 0.2, 0.3, 0.4),
    arg_ids_to_exclude: set[str] | frozenset[str] = frozenset(),
):

    print("Loading data...")

    lexicon = load_concreteness_lexicon(concreteness_csv)
    imag_lexicon = load_imageability_lexicon(str(imageability_csv)) if imageability_csv else {}
    ann_df = extract_annotations(jsonl_path)

    if arg_ids_to_exclude and "argument_id" in ann_df.columns:
        before = len(ann_df)
        ann_df = ann_df[~ann_df["argument_id"].isin(arg_ids_to_exclude)]
        print(f"Excluded {before - len(ann_df)} annotations for argument IDs: {arg_ids_to_exclude}")

    print(f"Loaded {len(ann_df)} annotations")

    # =============================
    # GLOBAL RELIABILITY (important)
    # =============================
    global_alpha, n_items_total = compute_global_alpha(ann_df)
    mean_kappa, pairwise_kappa_df = compute_pairwise_cohen_kappa(ann_df)

    print("\nGLOBAL Krippendorff alpha:")
    print("Alpha =", round(global_alpha, 3))
    print("Items =", n_items_total)
    print("\nGLOBAL Cohen's kappa (mean pairwise):")
    print("Kappa =", round(mean_kappa, 3) if not np.isnan(mean_kappa) else mean_kappa)
    if not pairwise_kappa_df.empty:
        print("Pairwise kappa summary:")
        print(pairwise_kappa_df["kappa"].describe())

    if global_alpha >= 0.8:
        print("Interpretation: Good agreement")
    elif global_alpha >= 0.67:
        print("Interpretation: Acceptable agreement")
    elif global_alpha >= 0.4:
        print("Interpretation: Weak agreement")
    else:
        print("Interpretation: Low / near chance agreement")

    # =============================
    # Ambiguity
    # =============================
    amb_df = compute_pairwise_ambiguity(ann_df)

    amb_aspect = (
        amb_df.groupby("aspect")
        .agg(mean_ambiguity=("ambiguity", "mean"),
             n=("ambiguity", "count"))
        .reset_index()
    )

    # =============================
    # Alpha per aspect (diagnostic)
    # =============================
    alpha_df = compute_alpha_per_aspect(ann_df)

    # =============================
    # Cohen's kappa per aspect
    # =============================
    kappa_per_aspect_df = compute_kappa_per_aspect(ann_df)

    print("\nPer-aspect Cohen's kappa summary:")
    print(kappa_per_aspect_df["kappa"].describe())

    print("\nTop 10 aspects with HIGHEST DISAGREEMENT (lowest kappa):")
    print(kappa_per_aspect_df.head(10).to_string(index=False))

    print("\nTop 10 aspects with HIGHEST AGREEMENT (highest kappa):")
    print(kappa_per_aspect_df.tail(10).sort_values("kappa", ascending=False).to_string(index=False))

    df = amb_aspect.merge(alpha_df, on="aspect")
    df = df.merge(kappa_per_aspect_df[["aspect", "kappa"]], on="aspect", how="left")

    # =============================
    # Concreteness
    # =============================
    df["concreteness"] = df["aspect"].apply(
        lambda a: get_concreteness_phrase(a, lexicon)
    )

    # =============================
    # Imageability
    # =============================
    if imag_lexicon:
        df["imageability"] = df["aspect"].apply(
            lambda a: get_imageability_phrase(a, imag_lexicon)
        )
    else:
        df["imageability"] = np.nan

    df_clean = df.dropna(subset=["concreteness"])

    # =============================
    # Alpha summary (per aspect)
    # =============================
    print("\nPer-aspect alpha summary (diagnostic):")
    print(df_clean["kripp_alpha"].describe())
    print("Mean per-aspect alpha:", df_clean["kripp_alpha"].mean())

    # =============================
    # Concreteness distribution
    # =============================
    print("\nConcreteness distribution:")
    print(df_clean["concreteness"].describe())
    print("Range:",
          df_clean["concreteness"].min(),
          "to",
          df_clean["concreteness"].max())
    print("Std:", df_clean["concreteness"].std())

    if df_clean["concreteness"].std() < 0.3:
        print("WARNING: Restricted concreteness range")

    # Histogram
    if show_plots:
        plt.figure(figsize=(6,4))
        plt.hist(df_clean["concreteness"], bins=10)
        plt.xlabel("Concreteness")
        plt.ylabel("Number of aspects")
        plt.title("Concreteness Distribution")
        plt.show()

    # =============================
    # Imageability distribution
    # =============================
    df_imag = df_clean.dropna(subset=["imageability"])

    if not df_imag.empty:
        print("\nImageability distribution:")
        print(df_imag["imageability"].describe())
        print("Range:",
              df_imag["imageability"].min(),
              "to",
              df_imag["imageability"].max())
        print("Std:", df_imag["imageability"].std())

        if df_imag["imageability"].std() < 0.3:
            print("WARNING: Restricted imageability range")

        if show_plots:
            plt.figure(figsize=(6,4))
            plt.hist(df_imag["imageability"], bins=10)
            plt.xlabel("Imageability")
            plt.ylabel("Number of aspects")
            plt.title("Imageability Distribution")
            plt.show()
    else:
        print("\nImageability: no scores available (check lexicon path).")

    # =============================
    # Correlations
    # =============================
    spearman_amb, p1 = spearmanr(
        df_clean["concreteness"],
        df_clean["mean_ambiguity"]
    )

    spearman_alpha, p2 = spearmanr(
        df_clean["concreteness"],
        df_clean["kripp_alpha"]
    )

    pearson_amb, _ = pearsonr(
        df_clean["concreteness"],
        df_clean["mean_ambiguity"]
    )

    print("\nCorrelation results:")
    print("Spearman (conc vs ambiguity):", spearman_amb, "p =", p1)
    print("Spearman (conc vs alpha):", spearman_alpha, "p =", p2)
    print("Pearson (conc vs ambiguity):", pearson_amb)

    if not df_imag.empty:
        imag_spearman_amb, imag_p1 = spearmanr(
            df_imag["imageability"],
            df_imag["mean_ambiguity"]
        )
        imag_spearman_alpha, imag_p2 = spearmanr(
            df_imag["imageability"],
            df_imag["kripp_alpha"]
        )
        imag_pearson_amb, _ = pearsonr(
            df_imag["imageability"],
            df_imag["mean_ambiguity"]
        )
        print("Spearman (imag vs ambiguity):", imag_spearman_amb, "p =", imag_p1)
        print("Spearman (imag vs alpha):", imag_spearman_alpha, "p =", imag_p2)
        print("Pearson (imag vs ambiguity):", imag_pearson_amb)

    # Scatter
    if show_plots:
        plt.figure(figsize=(6,4))
        plt.scatter(df_clean["concreteness"], df_clean["mean_ambiguity"], alpha=0.6)
        plt.xlabel("Concreteness")
        plt.ylabel("Mean Ambiguity")
        plt.title("Concreteness vs Ambiguity")
        plt.show()

        if not df_imag.empty:
            plt.figure(figsize=(6,4))
            plt.scatter(df_imag["imageability"], df_imag["mean_ambiguity"], alpha=0.6)
            plt.xlabel("Imageability")
            plt.ylabel("Mean Ambiguity")
            plt.title("Imageability vs Ambiguity")
            plt.show()

    # Sorted aspects
    print("\nAspects by concreteness:")
    aspect_concreteness = df_clean[["aspect", "concreteness"]].sort_values("concreteness")
    print(aspect_concreteness)

    if not df_imag.empty:
        print("\nAspects by imageability:")
        aspect_imageability = df_imag[["aspect", "imageability"]].sort_values("imageability")
        print(aspect_imageability)

    # =============================
    # Concreteness pruning experiment
    # =============================
    if prune_fractions:
        prune_df = run_pruning_experiment(
            ann_df=ann_df,
            aspect_concreteness=aspect_concreteness,
            fractions=prune_fractions,
        )

        if not prune_df.empty:
            print("\nPruning experiment (remove least concrete aspects):")
            print(prune_df)
        else:
            print("\nPruning experiment: no valid pruning steps produced.")

    return df_clean

# =============================
# Run
# =============================

if __name__ == "__main__":
    from analysis.annotation_analysis import config as cfg

    input_paths = cfg.DATASETS[cfg.DATASET_KEY]

    missing = [p for p in input_paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing input file(s): {missing}")

    results = run_analysis(
        jsonl_path=input_paths if len(input_paths) > 1 else input_paths[0],
        concreteness_csv=str(cfg.CONCRETENESS_CSV),
        imageability_csv=cfg.IMAGEABILITY_CSV,
        show_plots=cfg.SHOW_PLOTS,
        prune_fractions=cfg.PRUNE_FRACTIONS,
        arg_ids_to_exclude=cfg.ARG_IDS_TO_EXCLUDE,
    )

    print("\nMost ambiguous aspects:")
    print(results.sort_values("mean_ambiguity", ascending=False).head(10))

    if cfg.SAVE_RESULTS and cfg.OUTPUT_CSV:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        results.to_csv(cfg.OUTPUT_CSV, index=False)
        print(f"\nSaved: {cfg.OUTPUT_CSV}")

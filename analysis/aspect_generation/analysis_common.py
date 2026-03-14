import re
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from sentence_transformers import SentenceTransformer

from src.utils.embedding_cache import SBERTEmbeddingCache

TOKEN_PATTERN = re.compile(r"\w+")

# Module-level cache instance, shared across all callers.
_embedding_cache: SBERTEmbeddingCache | None = None


def get_embedding_cache(cache_dir: str | Path = "data/cache/embeddings/sbert") -> SBERTEmbeddingCache:
    global _embedding_cache
    if _embedding_cache is None:
        _embedding_cache = SBERTEmbeddingCache(cache_dir)
    return _embedding_cache


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall((text or "").lower())


def normalize_text(text: str) -> str:
    return " ".join(tokenize(text))


def find_predictions_file(run_dir: Path) -> Path:
    stage_dir = run_dir / "artifacts" / "aspect_generation_stage"
    files = sorted(stage_dir.glob("*_predictions.json"))
    if not files:
        raise FileNotFoundError(stage_dir)
    return files[0]

def map_predictions(predictions: list[dict], canonical_rows: list[dict],
                    arg_ids_to_exclude: frozenset[str] | set[str] = frozenset()) -> list[dict]:
    import warnings
    by_id = {r["argument_id"]: r for r in canonical_rows}
    mapped: list[dict] = []
    predicted_ids: set[str] = set()

    for pred in predictions:
        arg_id = pred.get("id")
        if arg_id is None:
            warnings.warn("Prediction record missing 'id' field, falling back to 'argument_id'")
            arg_id = pred.get("argument_id")
        if arg_id in arg_ids_to_exclude:
            continue
        row = by_id.get(arg_id)
        if not row:
            continue

        predicted_ids.add(arg_id)

        aspects: list[str] = []
        tree = None
        if isinstance(pred.get("prediction"), dict):
            aspects = pred["prediction"].get("aspects", [])
            tree = pred["prediction"].get("tree")

        mapped.append(
            {
                "argument_id": arg_id,
                "topic": row.get("topic"),
                "claim": row.get("claim"),
                "canonical": row.get("canonical_aspects", []),
                "predicted": aspects,
                "tree": tree,
            }
        )

    # Report canonical arguments that have no prediction entry
    expected_ids = {r["argument_id"] for r in canonical_rows} - set(arg_ids_to_exclude)
    missing = sorted(expected_ids - predicted_ids)
    if missing:
        warnings.warn(
            f"map_predictions: {len(missing)} canonical argument(s) have no prediction — "
            f"they will be excluded from evaluation: {missing}"
        )

    return mapped


def extract_leaf_aspects(tree) -> list[str]:
    """Extract leaf-node aspect strings from a hierarchical tree."""
    leaves: list[str] = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            children = extract_leaf_aspects(v)
            if children:
                leaves.extend(children)
            else:
                leaves.append(k)
    elif isinstance(tree, list):
        for item in tree:
            if isinstance(item, str):
                leaves.append(item)
            else:
                leaves.extend(extract_leaf_aspects(item))
    return leaves


def extract_all_aspects(tree) -> list[str]:
    """Extract all node labels (internal + leaf) from a hierarchical tree."""
    nodes: list[str] = []
    if isinstance(tree, dict):
        for k, v in tree.items():
            nodes.append(k)
            nodes.extend(extract_all_aspects(v))
    elif isinstance(tree, list):
        for item in tree:
            if isinstance(item, str):
                nodes.append(item)
            else:
                nodes.extend(extract_all_aspects(item))
    return nodes


def extract_tree_aspects(tree, *, leaves_only: bool = True) -> list[str]:
    """Extract aspects from a hierarchical tree.

    Args:
        leaves_only: If True return only leaf nodes, otherwise all nodes.
    """
    if leaves_only:
        return extract_leaf_aspects(tree)
    return extract_all_aspects(tree)


def encode_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    if not texts:
        dim = model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError("SentenceTransformer returned no embedding dimension")
        return np.zeros((0, dim))
    normalized = [normalize_text(t) for t in texts]
    cache = get_embedding_cache()
    return cache.encode(model, normalized, normalize=True)


def similarity_matrix(model: SentenceTransformer, a: list[str], b: list[str]) -> np.ndarray:
    A = encode_texts(model, a)
    B = encode_texts(model, b)
    if A.size == 0 or B.size == 0:
        return np.zeros((len(a), len(b)))
    return A @ B.T


def select_topk_by_claim(
    model: SentenceTransformer, claim: str, aspects: list[str], k: int
) -> list[str]:
    if not aspects:
        return []
    claim_vec = encode_texts(model, [claim])[0]
    asp_vec = encode_texts(model, aspects)
    sims = asp_vec @ claim_vec
    idx = np.argsort(-sims)[:k]
    return [aspects[i] for i in idx]


def recall_hungarian(
    sim: np.ndarray,
    thresholds: list[float],
) -> dict[float, float]:
    """Recall using Hungarian (1-to-1) assignment between canonical and predicted.

    sim: (n_canon, n_pred) cosine similarity matrix.
    Each canonical aspect is assigned its best available predicted aspect
    without reuse. Unmatched canonical aspects (if n_pred < n_canon) score 0.
    """
    n_canon, n_pred = sim.shape
    if n_canon == 0 or n_pred == 0:
        return {t: 0.0 for t in thresholds}

    # linear_sum_assignment minimises cost → negate similarities
    row_idx, col_idx = linear_sum_assignment(-sim)
    matched_sims = sim[row_idx, col_idx]  # one score per matched canonical

    # canonical aspects with no assignment (n_pred < n_canon) score 0
    scores = np.zeros(n_canon)
    scores[row_idx] = matched_sims

    return {t: float(np.mean(scores >= t)) for t in thresholds}


def oracle_topk(sim_matrix_values: np.ndarray, aspects: list[str], k: int) -> list[str]:
    if sim_matrix_values.size == 0:
        return []
    best = sim_matrix_values.max(axis=0)
    idx = np.argsort(-best)[:k]
    return [aspects[i] for i in idx]

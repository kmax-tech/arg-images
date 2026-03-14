"""Persistent disk caches for SBERT and CLIP embeddings.

Both caches use the same sharded-npz architecture:

    <cache_dir>/<model_name>/<shard>.npz

Sharding is by MD5 hash prefix of the cache key. All operations are
thread-safe (per-model lock) and use deferred writes — call ``flush()``
to persist new embeddings to disk.

Usage (SBERT)::

    from src.utils.embedding_cache import SBERTEmbeddingCache
    cache = SBERTEmbeddingCache()
    vecs = cache.encode(model, ["hello", "world"])
    cache.flush()

Usage (CLIP)::

    from src.utils.embedding_cache import CLIPEmbeddingCache
    cache = CLIPEmbeddingCache()
    vec = cache.encode_image(clip_model, preprocess, img_path, device)
    vec = cache.encode_text(clip_model, "a photo", device)
    cache.flush()
"""

import hashlib
import threading
from pathlib import Path

import numpy as np


# ── Shared helpers ─────────────────────────────────────────────────────

def _shard_id(key: str) -> str:
    return hashlib.md5(key.encode()).hexdigest()[:2]


def _safe_fs_name(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_")


class _BaseEmbeddingCache:
    """Shared sharded-npz machinery for both SBERT and CLIP caches."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # namespace -> {key -> vector}
        self._mem: dict[str, dict[str, np.ndarray]] = {}
        self._lock = threading.Lock()
        self._dirty: set[tuple[str, str]] = set()  # (namespace, shard_id)

    def flush(self) -> int:
        """Write all dirty shards to disk. Returns number of shards written."""
        with self._lock:
            dirty = list(self._dirty)
            self._dirty.clear()
        for ns, sid in dirty:
            self._write_shard(ns, sid)
        return len(dirty)

    def stats(self) -> dict[str, int]:
        """Return number of cached entries per namespace."""
        with self._lock:
            return {ns: len(entries) for ns, entries in self._mem.items()}

    # ── Internal ───────────────────────────────────────────────────

    def _get_mem(self, namespace: str) -> dict[str, np.ndarray]:
        with self._lock:
            if namespace not in self._mem:
                self._mem[namespace] = {}
                self._load_all_shards(namespace)
            return self._mem[namespace]

    def _put(self, namespace: str, key: str, vec: np.ndarray) -> None:
        """Insert a single entry (caller must NOT hold self._lock)."""
        mem = self._get_mem(namespace)
        with self._lock:
            mem[key] = vec
            self._dirty.add((namespace, _shard_id(key)))

    def _put_batch(self, namespace: str, keys: list[str], vecs: np.ndarray) -> None:
        mem = self._get_mem(namespace)
        with self._lock:
            for key, vec in zip(keys, vecs):
                mem[key] = vec
                self._dirty.add((namespace, _shard_id(key)))

    def _get(self, namespace: str, key: str) -> np.ndarray | None:
        mem = self._get_mem(namespace)
        return mem.get(key)

    def _load_all_shards(self, namespace: str) -> None:
        ns_dir = self.cache_dir / namespace
        if not ns_dir.exists():
            return
        mem = self._mem[namespace]
        for shard_path in ns_dir.glob("*.npz"):
            data = np.load(shard_path, allow_pickle=False)
            for key in data.files:
                if key not in mem:
                    mem[key] = data[key]

    def _write_shard(self, namespace: str, shard_id: str) -> None:
        ns_dir = self.cache_dir / namespace
        ns_dir.mkdir(parents=True, exist_ok=True)
        shard_path = ns_dir / f"{shard_id}.npz"

        existing: dict[str, np.ndarray] = {}
        if shard_path.exists():
            data = np.load(shard_path, allow_pickle=False)
            existing = {k: data[k] for k in data.files}

        mem = self._mem.get(namespace, {})
        for key, vec in mem.items():
            if _shard_id(key) == shard_id:
                existing[key] = vec

        if existing:
            np.savez_compressed(shard_path, **existing)


# ── SBERT cache ────────────────────────────────────────────────────────

class SBERTEmbeddingCache(_BaseEmbeddingCache):
    """Persistent cache for sentence-transformer text embeddings.

    Layout: ``<cache_dir>/<model_name>/<shard>.npz``
    """

    def __init__(self, cache_dir: str | Path = "data/cache/embeddings/sbert"):
        super().__init__(cache_dir)

    def encode(
        self,
        model,  # SentenceTransformer (not imported at module level)
        texts: list[str],
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        """Encode texts, returning cached embeddings where available."""
        if not texts:
            return np.zeros((0, model.get_sentence_embedding_dimension()))

        ns = _safe_fs_name(
            getattr(model, "model_name_or_path", None) or type(model).__name__
        )
        mem = self._get_mem(ns)

        cached: dict[int, np.ndarray] = {}
        uncached: list[tuple[int, str]] = []

        for i, text in enumerate(texts):
            vec = mem.get(text)
            if vec is not None:
                cached[i] = vec
            else:
                uncached.append((i, text))

        if uncached:
            batch_texts = [t for _, t in uncached]
            batch_vecs = model.encode(batch_texts, convert_to_numpy=True)
            if normalize:
                norms = np.linalg.norm(batch_vecs, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                batch_vecs = batch_vecs / norms

            keys = []
            for (idx, text), vec in zip(uncached, batch_vecs):
                cached[idx] = vec
                keys.append(text)
            self._put_batch(ns, keys, batch_vecs)

        dim = next(iter(cached.values())).shape[0]
        out = np.empty((len(texts), dim), dtype=np.float32)
        for i in range(len(texts)):
            out[i] = cached[i]
        return out


# ── CLIP cache ─────────────────────────────────────────────────────────

class CLIPEmbeddingCache(_BaseEmbeddingCache):
    """Persistent cache for CLIP image and text embeddings.

    Layout::

        <cache_dir>/<model_name>__image/<shard>.npz   (keyed by absolute image path)
        <cache_dir>/<model_name>__text/<shard>.npz     (keyed by text string)
    """

    def __init__(self, cache_dir: str | Path = "data/cache/embeddings/clip"):
        super().__init__(cache_dir)

    def encode_image(
        self,
        clip_model,
        preprocess,
        image_path: Path,
        device: str,
        *,
        model_name: str = "ViT-B/32",
    ) -> np.ndarray:
        """Encode a single image, returning a cached vector if available."""
        import torch

        ns = _safe_fs_name(model_name) + "__image"
        key = str(image_path.resolve())

        cached = self._get(ns, key)
        if cached is not None:
            return cached

        from src.utils.image_utils import load_image_as_pil

        pil_img = load_image_as_pil(image_path)
        preprocessed = preprocess(pil_img)
        if not isinstance(preprocessed, torch.Tensor):
            preprocessed = torch.tensor(preprocessed)
        img_tensor = preprocessed.unsqueeze(0).to(device)

        with torch.no_grad():
            emb = clip_model.encode_image(img_tensor)
            emb /= emb.norm(dim=-1, keepdim=True)

        vec = emb.cpu().numpy()[0]
        self._put(ns, key, vec)
        return vec

    def encode_text(
        self,
        clip_model,
        text: str,
        device: str,
        *,
        model_name: str = "ViT-B/32",
    ) -> np.ndarray:
        """Encode a single text string, returning a cached vector if available."""
        import torch
        import clip

        ns = _safe_fs_name(model_name) + "__text"

        cached = self._get(ns, text)
        if cached is not None:
            return cached

        tokens = clip.tokenize([text]).to(device)
        with torch.no_grad():
            emb = clip_model.encode_text(tokens)
            emb /= emb.norm(dim=-1, keepdim=True)

        vec = emb.cpu().numpy()[0]
        self._put(ns, text, vec)
        return vec

    def encode_texts_batch(
        self,
        clip_model,
        texts: list[str],
        device: str,
        *,
        model_name: str = "ViT-B/32",
    ) -> np.ndarray:
        """Encode multiple text strings with batched cache lookup."""
        import torch
        import clip

        if not texts:
            return np.zeros((0, 512))

        ns = _safe_fs_name(model_name) + "__text"
        mem = self._get_mem(ns)

        cached: dict[int, np.ndarray] = {}
        uncached: list[tuple[int, str]] = []

        for i, text in enumerate(texts):
            vec = mem.get(text)
            if vec is not None:
                cached[i] = vec
            else:
                uncached.append((i, text))

        if uncached:
            batch_texts = [t for _, t in uncached]
            tokens = clip.tokenize(batch_texts).to(device)
            with torch.no_grad():
                embs = clip_model.encode_text(tokens)
                embs /= embs.norm(dim=-1, keepdim=True)
            batch_vecs = embs.cpu().numpy()

            keys = []
            for (idx, text), vec in zip(uncached, batch_vecs):
                cached[idx] = vec
                keys.append(text)
            self._put_batch(ns, keys, batch_vecs)

        dim = next(iter(cached.values())).shape[0]
        out = np.empty((len(texts), dim), dtype=np.float32)
        for i in range(len(texts)):
            out[i] = cached[i]
        return out


# ── Legacy alias ───────────────────────────────────────────────────────
# analysis_common.py uses EmbeddingCache; keep it working.
EmbeddingCache = SBERTEmbeddingCache

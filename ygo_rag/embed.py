"""Embedders. All return L2-normalized float32 vectors, so inner product = cosine.

* SentenceTransformerEmbedder: the real one (default BAAI/bge-small-en-v1.5,
  384 dimensions, runs fine on a CPU).
* HashingEmbedder: a tiny bag-of-words stand-in with no model download, used by
  tests and CI. Fine for plumbing, useless for quality.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from ygo_rag import config

# bge models retrieve better when short queries carry this instruction.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = model_name or config.EMBED_MODEL
        self.model = SentenceTransformer(self.name)

    def encode(self, texts: list[str], is_query: bool = False, batch_size: int = 64) -> np.ndarray:
        if is_query and "bge" in self.name.lower():
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        vecs = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 500)
        return np.asarray(vecs, dtype="float32")


class HashingEmbedder:
    name = "hashing-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str], is_query: bool = False, batch_size: int = 0) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            words = re.findall(r"[a-z0-9]+", t.lower())
            for tok in words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def get_embedder(name: str | None = None):
    name = name or config.EMBED_MODEL
    return HashingEmbedder() if name.startswith("hashing") else SentenceTransformerEmbedder(name)

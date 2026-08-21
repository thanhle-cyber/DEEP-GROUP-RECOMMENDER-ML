"""Frozen text encoders used by the Hybrid NCF feature pipeline."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np


class SentenceTextEncoder:
    """Lazy wrapper around a pretrained multilingual Sentence Transformer."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str | None = None,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional heavyweight dependency
            raise RuntimeError(
                "Install the NLP extra with `pip install sentence-transformers` "
                "before building production text embeddings."
            ) from exc
        self.model_name = str(model_name)
        self.model = SentenceTransformer(self.model_name, device=device)
        dimension_getter = getattr(self.model, "get_embedding_dimension", None)
        if dimension_getter is None:  # sentence-transformers < 6
            dimension_getter = self.model.get_sentence_embedding_dimension
        self.dimension = int(dimension_getter())

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                [str(text or "") for text in texts],
                batch_size=int(batch_size),
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )


class HashingTextEncoder:
    """Deterministic dependency-free encoder for tests and offline demos.

    This is deliberately not presented as an NLP model and must not be used for
    the final text-ablation result. It keeps API/test flows available when the
    pretrained encoder artifact has not been downloaded yet.
    """

    model_name = "hashing-test-fallback"

    def __init__(self, dimension: int = 64):
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = int(dimension)

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        del batch_size
        output = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = str(text or "").lower().split()
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
                index = int.from_bytes(digest[:8], "little") % self.dimension
                sign = 1.0 if digest[8] & 1 else -1.0
                output[row, index] += sign
            norm = np.linalg.norm(output[row])
            if norm:
                output[row] /= norm
        return output

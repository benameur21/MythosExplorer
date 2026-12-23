"""Step 4 — Multilingual Embeddings with Sentence Transformers (cached)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from config.settings import DEFAULT_EMBEDDING_MODEL
from utils.helpers import get_logger

logger = get_logger(__name__)

# Process-level model cache so the model is loaded only once per session/process
_MODEL_CACHE: Dict[str, object] = {}


class EmbeddingGenerator:
    """Generates normalized multilingual vector embeddings for chunks and queries."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        """Lazily load and cache the SentenceTransformer model."""
        if self._model is not None:
            return self._model

        if self.model_name in _MODEL_CACHE:
            self._model = _MODEL_CACHE[self.model_name]
            return self._model

        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", self.model_name)
        model = SentenceTransformer(self.model_name)
        _MODEL_CACHE[self.model_name] = model
        self._model = model
        logger.info("Embedding model loaded successfully: %s", self.model_name)
        return model

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Encode a list of text passages into normalized float vectors."""
        if not texts:
            return []

        model = self._load_model()
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> List[float]:
        """Encode a single user query into a normalized float vector."""
        if not query or not query.strip():
            raise ValueError("La question ne peut pas être vide.")
        vectors = self.embed_texts([query.strip()], batch_size=1)
        return vectors[0]

    def get_embedding_dimension(self) -> int:
        """Return the output dimensionality of the configured model."""
        model = self._load_model()
        return int(model.get_sentence_embedding_dimension())

"""Step 6 — Semantic Retrieval from ChromaDB with similarity scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config.settings import DEFAULT_TOP_K
from src.document_embeddings import EmbeddingGenerator
from src.document_index import VectorStoreIndex
from utils.helpers import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A single chunk returned by vector similarity search."""

    rank: int
    chunk_id: str
    content: str
    document_name: str
    page: int
    source: str
    source_url: str
    title: str
    mythology: str
    similarity_score: float
    distance: float
    metadata: Dict[str, Any]


class DocumentRetriever:
    """Transforms user queries into embeddings and retrieves Top-K chunks."""

    def __init__(
        self,
        embedder: EmbeddingGenerator,
        vector_store: VectorStoreIndex,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        mythology_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Retrieve Top-K most relevant chunks sorted by descending similarity."""
        if not query or not query.strip():
            return []

        if self.vector_store.get_total_chunks() == 0:
            logger.warning("Retrieval called on empty vector store.")
            return []

        query_vec = self.embedder.embed_query(query)
        where = {"mythology": mythology_filter} if mythology_filter else None
        raw = self.vector_store.query(query_embedding=query_vec, top_k=top_k, where=where)

        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]
        ids = raw.get("ids", [[]])[0]

        results: List[RetrievedChunk] = []
        for idx, (doc_text, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
            meta = meta or {}
            # For ChromaDB cosine distance: similarity = 1 - distance, clamped to [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            chunk_id = ids[idx - 1] if idx - 1 < len(ids) else str(meta.get("chunk_id", ""))

            results.append(
                RetrievedChunk(
                    rank=idx,
                    chunk_id=chunk_id,
                    content=doc_text,
                    document_name=str(meta.get("document_name", "inconnu")),
                    page=int(meta.get("page", 1)),
                    source=str(meta.get("source", "")),
                    source_url=str(meta.get("source_url", "")),
                    title=str(meta.get("title", meta.get("document_name", "inconnu"))),
                    mythology=str(meta.get("mythology", "Non spécifiée")),
                    similarity_score=round(similarity, 4),
                    distance=round(float(dist), 4),
                    metadata=meta,
                )
            )

        logger.info(
            "Retrieved %d chunks for query '%s' (top score=%.4f)",
            len(results),
            query[:60],
            results[0].similarity_score if results else 0.0,
        )
        return results

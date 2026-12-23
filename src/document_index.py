"""Step 5 — Persistent Indexing & Storage in ChromaDB."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb

from config.settings import (
    CHROMA_COLLECTION_NAME,
    INDEX_REGISTRY_FILENAME,
    VECTORSTORE_DIR,
)
from src.document_chunk import TextChunk
from utils.helpers import get_logger, load_json_file, save_json_file

logger = get_logger(__name__)


class VectorStoreIndex:
    """Manages persistent ChromaDB storage and document hash registry."""

    def __init__(
        self,
        persist_dir: Path = VECTORSTORE_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.registry_path = self.persist_dir / INDEX_REGISTRY_FILENAME

        try:
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self.is_ready = True
            self.last_error: Optional[str] = None
            logger.info(
                "Connected to ChromaDB at '%s' (collection='%s', count=%d)",
                self.persist_dir,
                self.collection_name,
                self.collection.count(),
            )
        except Exception as exc:
            self.client = None
            self.collection = None
            self.is_ready = False
            self.last_error = str(exc)
            logger.error("Failed to initialize ChromaDB: %s", exc)

    def load_registry(self) -> Dict[str, Any]:
        """Load the indexed document registry mapping filenames to hashes and stats."""
        data = load_json_file(
            self.registry_path,
            default={"meta": {}, "documents": {}},
        )
        if not isinstance(data, dict):
            return {"meta": {}, "documents": {}}
        data.setdefault("meta", {})
        data.setdefault("documents", {})
        return data

    def save_registry(self, registry: Dict[str, Any]) -> None:
        """Persist the indexed document registry to disk."""
        save_json_file(self.registry_path, registry)

    def get_total_chunks(self) -> int:
        """Return total number of vectors stored in the collection."""
        if not self.is_ready or self.collection is None:
            return 0
        try:
            return int(self.collection.count())
        except Exception as exc:
            logger.error("Error counting ChromaDB chunks: %s", exc)
            return 0

    def upsert_document_chunks(
        self,
        document_name: str,
        file_hash: str,
        chunks: List[TextChunk],
        embeddings: List[List[float]],
        doc_info: Dict[str, Any],
        chunk_config: Dict[str, Any],
    ) -> None:
        """Replace chunks for a single document and update the registry."""
        if not self.is_ready or self.collection is None:
            raise RuntimeError(f"ChromaDB non initialisé : {self.last_error}")

        if len(chunks) != len(embeddings):
            raise ValueError("Le nombre de chunks ne correspond pas au nombre d'embeddings.")

        # Remove any stale chunks belonging to this document name
        self.delete_document(document_name)

        if not chunks:
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [c.metadata for c in chunks]

        # Add in safe batches to avoid SQLite/Chroma batch limits
        batch_size = 200
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

        registry = self.load_registry()
        registry["meta"] = {
            **registry.get("meta", {}),
            **chunk_config,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        registry["documents"][document_name] = {
            "file_hash": file_hash,
            "chunk_count": len(chunks),
            "total_pages": doc_info.get("total_pages", 0),
            "file_type": doc_info.get("file_type", ""),
            "title": doc_info.get("title", document_name),
            "mythology": doc_info.get("mythology", "Non spécifiée"),
            "language": doc_info.get("language", "auto"),
            "source_url": doc_info.get("source_url", ""),
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        }
        self.save_registry(registry)
        logger.info("Indexed '%s': %d chunks saved in ChromaDB", document_name, len(chunks))

    def delete_document(self, document_name: str) -> None:
        """Remove all vectors for a given document name from ChromaDB and registry."""
        if not self.is_ready or self.collection is None:
            return
        try:
            self.collection.delete(where={"document_name": document_name})
        except Exception as exc:
            logger.warning("Could not delete vectors for '%s': %s", document_name, exc)

        registry = self.load_registry()
        if document_name in registry.get("documents", {}):
            del registry["documents"][document_name]
            self.save_registry(registry)

    def reset(self) -> None:
        """Drop and recreate the ChromaDB collection and clear the registry."""
        if self.client is None:
            raise RuntimeError(f"ChromaDB non initialisé : {self.last_error}")
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.is_ready = True
        self.last_error = None
        self.save_registry({"meta": {}, "documents": {}})
        logger.info("Reset ChromaDB collection '%s'", self.collection_name)

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 4,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run cosine similarity search against ChromaDB, optionally filtered by metadata."""
        if not self.is_ready or self.collection is None:
            raise RuntimeError(f"ChromaDB non initialisé : {self.last_error}")
        count = self.get_total_chunks()
        if count == 0:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

        k = max(1, min(top_k, count))
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        try:
            return self.collection.query(**kwargs)
        except Exception as exc:
            logger.warning("Filtered ChromaDB query failed (%s); falling back gracefully.", exc)
            return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

"""End-to-end RAG Pipeline orchestrator for MythosExplorer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_SIMILARITY_THRESHOLD,
    DEFAULT_TOP_K,
    DOCUMENTS_DIR,
    VECTORSTORE_DIR,
)
from src.document_augmenter import ContextAugmenter, detect_language
from src.document_chunk import DocumentChunker
from src.document_embeddings import EmbeddingGenerator
from src.document_generator import AnswerGenerator, GeneratedAnswer
from src.document_index import VectorStoreIndex
from src.document_loader import DocumentLoader
from src.document_parser import DocumentParser
from src.document_retriever import DocumentRetriever, RetrievedChunk
from utils.helpers import get_logger

logger = get_logger(__name__)


@dataclass
class IndexingReport:
    """Summary of an indexing or reindexing run."""

    total_documents: int = 0
    indexed_documents: List[str] = field(default_factory=list)
    skipped_documents: List[str] = field(default_factory=list)
    removed_documents: List[str] = field(default_factory=list)
    failed_documents: Dict[str, str] = field(default_factory=dict)
    total_chunks_added: int = 0
    total_chunks_in_store: int = 0


@dataclass
class RAGResponse:
    """Complete result returned for a single user question (used by Chat & Diagnostics)."""

    query: str
    answer: str
    sources: List[Dict[str, Any]]
    retrieved_chunks: List[RetrievedChunk]
    system_prompt: str
    user_prompt: str
    model: str
    insufficient_context: bool
    error: Optional[str] = None


class RAGPipeline:
    """Coordinates all 8 stages of the MythosExplorer RAG architecture."""

    def __init__(
        self,
        documents_dir: Path = DOCUMENTS_DIR,
        vectorstore_dir: Path = VECTORSTORE_DIR,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        top_k: int = DEFAULT_TOP_K,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        llm_model: str = DEFAULT_LLM_MODEL,
    ) -> None:
        self.documents_dir = Path(documents_dir)
        self.vectorstore_dir = Path(vectorstore_dir)
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.llm_model = llm_model

        self.loader = DocumentLoader(documents_dir=self.documents_dir)
        self.parser = DocumentParser()
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = EmbeddingGenerator(model_name=embedding_model)
        self.vector_store = VectorStoreIndex(persist_dir=self.vectorstore_dir)
        self.retriever = DocumentRetriever(embedder=self.embedder, vector_store=self.vector_store)
        self.augmenter = ContextAugmenter()
        self.generator = AnswerGenerator(model=llm_model)

    def update_config(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        llm_model: Optional[str] = None,
    ) -> None:
        """Update runtime RAG parameters cleanly."""
        if chunk_size is not None:
            self.chunk_size = int(chunk_size)
        if chunk_overlap is not None:
            self.chunk_overlap = int(chunk_overlap)
        if chunk_size is not None or chunk_overlap is not None:
            self.chunker = DocumentChunker(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        if top_k is not None:
            self.top_k = int(top_k)
        if similarity_threshold is not None:
            self.similarity_threshold = float(similarity_threshold)
        if llm_model is not None:
            self.llm_model = llm_model
            self.generator = AnswerGenerator(model=llm_model)

    def index_corpus(self, force_reindex: bool = False) -> IndexingReport:
        """Index new or modified documents into ChromaDB, avoiding redundant work."""
        report = IndexingReport()
        if not self.vector_store.is_ready:
            report.failed_documents["vectorstore"] = (
                self.vector_store.last_error or "ChromaDB non disponible."
            )
            return report

        docs = self.loader.load_documents()
        report.total_documents = len(docs)
        current_names = {d.name for d in docs}

        registry = self.vector_store.load_registry()
        meta = registry.get("meta", {})
        config_changed = (
            meta.get("chunk_size") != self.chunk_size
            or meta.get("chunk_overlap") != self.chunk_overlap
            or meta.get("embedding_model") != self.embedding_model
        )

        if force_reindex or (config_changed and self.vector_store.get_total_chunks() > 0):
            logger.info(
                "Resetting vector store (force=%s, config_changed=%s)",
                force_reindex,
                config_changed,
            )
            self.vector_store.reset()
            registry = self.vector_store.load_registry()

        indexed_docs = registry.get("documents", {})

        # Remove vectors of documents that no longer exist on disk
        for old_name in list(indexed_docs.keys()):
            if old_name not in current_names:
                self.vector_store.delete_document(old_name)
                report.removed_documents.append(old_name)

        chunk_config = {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
        }

        for doc in docs:
            existing_entry = indexed_docs.get(doc.name)
            if (
                not force_reindex
                and not config_changed
                and existing_entry
                and existing_entry.get("file_hash") == doc.file_hash
            ):
                report.skipped_documents.append(doc.name)
                continue

            parsed = self.parser.parse(doc)
            if not parsed.is_valid:
                report.failed_documents[doc.name] = parsed.error or "Échec du parsing."
                continue

            chunks = self.chunker.chunk_document(parsed)
            if not chunks:
                report.failed_documents[doc.name] = "Aucun chunk généré après découpage."
                continue

            try:
                embeddings = self.embedder.embed_texts([c.text for c in chunks])
                self.vector_store.upsert_document_chunks(
                    document_name=doc.name,
                    file_hash=doc.file_hash,
                    chunks=chunks,
                    embeddings=embeddings,
                    doc_info={
                        "total_pages": parsed.total_pages,
                        "file_type": doc.file_type,
                        "title": doc.metadata.get("title", doc.name),
                        "mythology": doc.metadata.get("mythology", "Non spécifiée"),
                        "language": doc.metadata.get("language", "auto"),
                        "source_url": doc.metadata.get("source_url", ""),
                    },
                    chunk_config=chunk_config,
                )
                report.indexed_documents.append(doc.name)
                report.total_chunks_added += len(chunks)
            except Exception as exc:
                logger.error("Indexing failed for '%s': %s", doc.name, exc)
                report.failed_documents[doc.name] = str(exc)

        report.total_chunks_in_store = self.vector_store.get_total_chunks()
        logger.info(
            "Indexing complete: %d indexed, %d skipped, %d removed, %d failed, %d total chunks",
            len(report.indexed_documents),
            len(report.skipped_documents),
            len(report.removed_documents),
            len(report.failed_documents),
            report.total_chunks_in_store,
        )
        return report

    def delete_document_and_index(self, filename: str) -> tuple[bool, str]:
        """Delete a document file and purge its chunks from ChromaDB."""
        ok, msg = self.loader.delete_document(filename)
        if ok:
            self.vector_store.delete_document(filename)
        return ok, msg

    def retrieve_only(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        """Run retrieval step only (useful for diagnostics and unit tests)."""
        k = top_k if top_k is not None else self.top_k
        return self.retriever.retrieve(query=query, top_k=k)

    def ask(
        self,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> RAGResponse:
        """Execute full RAG pipeline: expand -> retrieve -> augment -> generate with citations."""
        k = top_k if top_k is not None else self.top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )

        # Expand/translate FR/EN query into primary-source English search terms for higher recall
        search_query = self.generator.expand_search_query(query)
        retrieved = self.retriever.retrieve(query=search_query, top_k=k)
        # Keep only chunks meeting the minimum relevance threshold
        relevant_chunks = [c for c in retrieved if c.similarity_score >= threshold]
        has_sufficient_context = len(relevant_chunks) > 0

        lang = detect_language(query)
        system_prompt, user_prompt = self.augmenter.build_messages(
            query=query,
            chunks=relevant_chunks if has_sufficient_context else retrieved,
            lang=lang,
        )

        gen: GeneratedAnswer = self.generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            chunks=relevant_chunks,
            has_sufficient_context=has_sufficient_context,
            lang=lang,
        )

        return RAGResponse(
            query=query,
            answer=gen.answer,
            sources=gen.sources,
            retrieved_chunks=retrieved,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=gen.model,
            insufficient_context=gen.insufficient_context,
            error=gen.error,
        )

    def compare_civilizations(
        self,
        topic: str,
        civilizations: List[str],
        chunks_per_civ: int = 3,
        similarity_threshold: Optional[float] = None,
    ) -> RAGResponse:
        """Signature feature: balanced per-civilization retrieval + structured comparison."""
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )
        combined: List[RetrievedChunk] = []
        for civ in civilizations:
            civ_chunks = self.retriever.retrieve(
                query=topic,
                top_k=chunks_per_civ,
                mythology_filter=civ,
            )
            combined.extend(civ_chunks)

        # Fallback to unfiltered search if metadata filters returned nothing
        if not combined:
            combined = self.retriever.retrieve(query=topic, top_k=max(4, self.top_k))

        # Re-rank globally by descending similarity and assign clean sequential ranks
        combined.sort(key=lambda c: c.similarity_score, reverse=True)
        for idx, ch in enumerate(combined, start=1):
            ch.rank = idx

        relevant = [c for c in combined if c.similarity_score >= threshold]
        has_sufficient = len(relevant) > 0

        lang = detect_language(topic)
        system_prompt, user_prompt = self.augmenter.build_comparison_messages(
            topic=topic,
            civilizations=civilizations,
            chunks=relevant if has_sufficient else combined,
            lang=lang,
        )
        gen = self.generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            chunks=relevant,
            has_sufficient_context=has_sufficient,
            lang=lang,
        )
        return RAGResponse(
            query=f"Comparaison [{', '.join(civilizations)}] : {topic}",
            answer=gen.answer,
            sources=gen.sources,
            retrieved_chunks=combined,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=gen.model,
            insufficient_context=gen.insufficient_context,
            error=gen.error,
        )

    def explore_myth(
        self,
        myth_query: str,
        civilization: str = "Toutes",
        top_k: int = 6,
        similarity_threshold: Optional[float] = None,
    ) -> RAGResponse:
        """Myth Explorer: retrieve narrative passages for a legend and contextualize the story."""
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )
        myth_filter = None if civilization == "Toutes" else civilization
        retrieved = self.retriever.retrieve(
            query=myth_query,
            top_k=top_k,
            mythology_filter=myth_filter,
        )
        relevant = [c for c in retrieved if c.similarity_score >= threshold]
        has_sufficient = len(relevant) > 0

        lang = detect_language(myth_query)
        system_prompt, user_prompt = self.augmenter.build_myth_explorer_messages(
            myth_query=myth_query,
            civilization=civilization,
            chunks=relevant if has_sufficient else retrieved,
            lang=lang,
        )
        gen = self.generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            chunks=relevant,
            has_sufficient_context=has_sufficient,
            lang=lang,
        )
        return RAGResponse(
            query=f"Mythe ({civilization}) : {myth_query}",
            answer=gen.answer,
            sources=gen.sources,
            retrieved_chunks=retrieved,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=gen.model,
            insufficient_context=gen.insufficient_context,
            error=gen.error,
        )

    def explore_symbol(
        self,
        symbol: str,
        top_k: int = 6,
        similarity_threshold: Optional[float] = None,
    ) -> RAGResponse:
        """Symbol Explorer: retrieve occurrences of a symbol/motif across all primary sources."""
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.similarity_threshold
        )
        retrieved = self.retriever.retrieve(
            query=symbol,
            top_k=top_k,
        )
        relevant = [c for c in retrieved if c.similarity_score >= threshold]
        has_sufficient = len(relevant) > 0

        lang = detect_language(symbol)
        system_prompt, user_prompt = self.augmenter.build_symbol_explorer_messages(
            symbol=symbol,
            chunks=relevant if has_sufficient else retrieved,
            lang=lang,
        )
        gen = self.generator.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            chunks=relevant,
            has_sufficient_context=has_sufficient,
            lang=lang,
        )
        return RAGResponse(
            query=f"Symbole : {symbol}",
            answer=gen.answer,
            sources=gen.sources,
            retrieved_chunks=retrieved,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=gen.model,
            insufficient_context=gen.insufficient_context,
            error=gen.error,
        )

    def get_status(self) -> Dict[str, Any]:
        """Return live metrics and health status for the dashboard."""
        registry = self.vector_store.load_registry()
        docs_on_disk = self.loader.load_documents()
        indexed_docs = registry.get("documents", {})
        return {
            "documents_on_disk": len(docs_on_disk),
            "documents_indexed": len(indexed_docs),
            "total_chunks": self.vector_store.get_total_chunks(),
            "vectorstore_ready": self.vector_store.is_ready,
            "vectorstore_error": self.vector_store.last_error,
            "llm_configured": self.generator.is_configured(),
            "llm_model": self.llm_model,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "registry_documents": indexed_docs,
            "last_updated": registry.get("meta", {}).get("last_updated", "Jamais"),
        }

"""Validation test suite covering all 9 mandatory MythosExplorer RAG checks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config.settings import DOCUMENTS_DIR, INSUFFICIENT_CONTEXT_MESSAGE
from src.document_augmenter import ContextAugmenter
from src.document_chunk import DocumentChunker
from src.document_generator import AnswerGenerator
from src.document_index import VectorStoreIndex
from src.document_loader import DocumentLoader
from src.document_parser import DocumentParser
from src.document_retriever import DocumentRetriever, RetrievedChunk
from src.rag_pipeline import RAGPipeline


class DeterministicEmbedder:
    """Fast deterministic embedder for unit tests that preserves semantic keywords."""

    VOCAB = [
        "zeus",
        "chaos",
        "hesiod",
        "theogony",
        "osiris",
        "isis",
        "seth",
        "typhon",
        "plutarch",
        "egypt",
        "yggdrasil",
        "odin",
        "thor",
        "loki",
        "ragnarok",
        "mjollnir",
        "norse",
        "nordique",
        "greek",
        "grecque",
        "egyptienne",
        "quantum",
        "blockchain",
        "pizza",
    ]

    def _encode(self, text: str) -> list[float]:
        low = text.lower()
        vec = np.zeros(len(self.VOCAB) + 1, dtype=np.float32)
        for i, term in enumerate(self.VOCAB):
            if term in low:
                vec[i] = float(low.count(term))
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        else:
            # Put tiny orthogonal signal in dedicated fallback slot so ChromaDB handles non-zero vector
            vec[-1] = 1e-3
        return vec.tolist()

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


def test_1_document_loading():
    """Verify corpus contains 5 authentic primary-source PDFs with metadata."""
    loader = DocumentLoader(DOCUMENTS_DIR)
    docs = loader.load_documents()
    assert len(docs) == 5
    assert all(d.file_type == "pdf" for d in docs)
    for d in docs:
        assert d.name
        assert len(d.file_hash) == 64
        assert d.size_bytes > 0
        assert d.metadata.get("source_url")


def test_2_parsing_and_pagination_and_errors(tmp_path: Path):
    """Verify text extraction preserves page numbers and handles empty/corrupt files."""
    loader = DocumentLoader(DOCUMENTS_DIR)
    parser = DocumentParser()
    docs = loader.load_documents()
    pdf_doc = next(d for d in docs if d.name == "hesiod_theogony.pdf")
    parsed_pdf = parser.parse(pdf_doc)
    assert parsed_pdf.is_valid
    assert parsed_pdf.total_pages >= 10
    assert parsed_pdf.pages[0].page_number == 1
    assert any(p.page_number > 1 for p in parsed_pdf.pages)

    # Empty TXT handling
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\n  ", encoding="utf-8")
    tmp_loader = DocumentLoader(tmp_path)
    empty_loaded = tmp_loader.load_documents()[0]
    parsed_empty = parser.parse(empty_loaded)
    assert not parsed_empty.is_valid
    assert parsed_empty.error is not None

    # Corrupt PDF handling
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"NOT A REAL PDF HEADER")
    corrupt_docs = [d for d in tmp_loader.load_documents() if d.name == "corrupt.pdf"]
    parsed_corrupt = parser.parse(corrupt_docs[0])
    assert not parsed_corrupt.is_valid
    assert parsed_corrupt.error is not None


def test_3_chunking_and_metadata():
    """Verify RecursiveCharacterTextSplitter (800/150) preserves required metadata."""
    loader = DocumentLoader(DOCUMENTS_DIR)
    parser = DocumentParser()
    chunker = DocumentChunker(chunk_size=800, chunk_overlap=150)

    docs = loader.load_documents()
    norse_doc = next(d for d in docs if d.name == "snorri_prose_edda_excerpt.pdf")
    parsed = parser.parse(norse_doc)
    chunks = chunker.chunk_document(parsed)

    assert len(chunks) >= 10
    for ch in chunks:
        assert ch.chunk_id
        assert len(ch.text) <= 850
        assert ch.metadata["document_name"] == norse_doc.name
        assert "source" in ch.metadata
        assert isinstance(ch.metadata["page"], int) and ch.metadata["page"] >= 1
        assert ch.metadata["chunk_id"] == ch.chunk_id


def test_4_embeddings_shape_and_normalization():
    """Verify embedder produces non-empty, equal-dimension normalized vectors."""
    embedder = DeterministicEmbedder()
    vecs = embedder.embed_texts(["Zeus and Chaos in Hesiod Theogony", "Yggdrasil and Odin"])
    assert len(vecs) == 2
    assert len(vecs[0]) == len(vecs[1]) > 0
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-4)


def test_5_chromadb_indexing_and_deduplication(tmp_path: Path):
    """Verify persistence in ChromaDB and skipping unchanged docs on second run."""
    vs_dir = tmp_path / "vectorstore"
    pipeline = RAGPipeline(documents_dir=DOCUMENTS_DIR, vectorstore_dir=vs_dir)
    pipeline.embedder = DeterministicEmbedder()
    pipeline.retriever = DocumentRetriever(pipeline.embedder, pipeline.vector_store)

    report1 = pipeline.index_corpus(force_reindex=True)
    assert len(report1.indexed_documents) >= 3
    assert report1.total_chunks_in_store > 0
    assert not report1.failed_documents

    # Second run without changes should skip all already-indexed documents
    report2 = pipeline.index_corpus(force_reindex=False)
    assert len(report2.indexed_documents) == 0
    assert len(report2.skipped_documents) == len(report1.indexed_documents)
    assert report2.total_chunks_in_store == report1.total_chunks_in_store


def test_6_retrieval_top_k_and_scores(tmp_path: Path):
    """Verify similarity search returns Top-K chunks with descending scores and pages."""
    vs_dir = tmp_path / "vectorstore"
    pipeline = RAGPipeline(documents_dir=DOCUMENTS_DIR, vectorstore_dir=vs_dir)
    pipeline.embedder = DeterministicEmbedder()
    pipeline.retriever = DocumentRetriever(pipeline.embedder, pipeline.vector_store)
    pipeline.index_corpus(force_reindex=True)

    results = pipeline.retrieve_only("Yggdrasil Odin Thor Loki Ragnarok", top_k=4)
    assert len(results) == 4
    assert results[0].similarity_score >= results[1].similarity_score
    assert results[0].document_name in {
        "snorri_prose_edda_excerpt.pdf",
        "poetic_edda_voluspa_excerpt.pdf",
    }
    assert results[0].mythology == "Mythologie nordique"
    assert results[0].page >= 1


def test_7_and_8_augmentation_generation_and_sources():
    """Verify strict prompt augmentation, mocked Groq generation, and real source citation."""
    chunk = RetrievedChunk(
        rank=1,
        chunk_id="abc_p2_c1",
        content="Yggdrasil est le frêne cosmique qui relie les Neuf Mondes.",
        document_name="edda_mythologie_nordique.txt",
        page=2,
        source="https://www.sacred-texts.com/neu/pre/index.htm",
        source_url="https://www.sacred-texts.com/neu/pre/index.htm",
        title="Guide de la Mythologie Nordique",
        mythology="Mythologie nordique",
        similarity_score=0.91,
        distance=0.09,
        metadata={},
    )
    augmenter = ContextAugmenter()
    sys_p, user_p = augmenter.build_messages("Qu'est-ce qu'Yggdrasil ?", [chunk])
    assert INSUFFICIENT_CONTEXT_MESSAGE in sys_p
    assert "edda_mythologie_nordique.txt" in user_p
    assert "Page: 2" in user_p

    mock_completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Yggdrasil est le frêne cosmique reliant les Neuf Mondes [edda_mythologie_nordique.txt, p. 2]."
                )
            )
        ]
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_completion

    generator = AnswerGenerator(api_key="gsk_test_fake_key", model="llama-3.3-70b-versatile")
    with patch("src.document_generator.Groq", return_value=mock_client):
        result = generator.generate(sys_p, user_p, [chunk], has_sufficient_context=True)

    assert result.error is None
    assert not result.insufficient_context
    assert "Yggdrasil" in result.answer
    assert len(result.sources) == 1
    assert result.sources[0]["document_name"] == "edda_mythologie_nordique.txt"
    assert result.sources[0]["page"] == 2


def test_9_out_of_scope_question_returns_exact_fallback(tmp_path: Path):
    """Verify out-of-scope query returns exact required fallback message without hallucinating."""
    vs_dir = tmp_path / "vectorstore"
    pipeline = RAGPipeline(
        documents_dir=DOCUMENTS_DIR,
        vectorstore_dir=vs_dir,
        similarity_threshold=0.5,
    )
    pipeline.embedder = DeterministicEmbedder()
    pipeline.retriever = DocumentRetriever(pipeline.embedder, pipeline.vector_store)
    pipeline.index_corpus(force_reindex=True)

    response = pipeline.ask("Comment configurer un cluster Kubernetes blockchain pizza ?")
    assert response.insufficient_context is True
    assert response.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert response.sources == []


def test_10_comparison_myth_and_symbol_modes(tmp_path: Path):
    """Verify Cross-Civilization Comparison, Myth Explorer, and Symbol Explorer retrieval & prompts."""
    vs_dir = tmp_path / "vectorstore"
    pipeline = RAGPipeline(
        documents_dir=DOCUMENTS_DIR,
        vectorstore_dir=vs_dir,
        similarity_threshold=0.1,
    )
    pipeline.embedder = DeterministicEmbedder()
    pipeline.retriever = DocumentRetriever(pipeline.embedder, pipeline.vector_store)
    pipeline.index_corpus(force_reindex=True)

    mock_completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Synthèse structurée avec citations."))]
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_completion
    pipeline.generator = AnswerGenerator(api_key="gsk_test_fake_key", model="llama-3.3-70b-versatile")

    with patch("src.document_generator.Groq", return_value=mock_client):
        cmp_res = pipeline.compare_civilizations(
            topic="Zeus Osiris Odin",
            civilizations=["Mythologie grecque", "Mythologie égyptienne", "Mythologie nordique"],
            chunks_per_civ=2,
        )
        assert cmp_res.error is None
        mythologies_found = {c.mythology for c in cmp_res.retrieved_chunks}
        assert len(mythologies_found) == 3
        assert (
            "Cross-Civilization Comparison" in cmp_res.system_prompt
            or "Comparaison Inter-Civilisations" in cmp_res.system_prompt
        )

        myth_res = pipeline.explore_myth(
            myth_query="Yggdrasil Ragnarok",
            civilization="Mythologie nordique",
            top_k=3,
        )
        assert myth_res.error is None
        assert all(c.mythology == "Mythologie nordique" for c in myth_res.retrieved_chunks)
        assert "Myth Explorer" in myth_res.system_prompt or "Explorateur de Mythes" in myth_res.system_prompt

        sym_res = pipeline.explore_symbol(symbol="typhon", top_k=4)
        assert sym_res.error is None
        assert "Symbol Explorer" in sym_res.system_prompt or "Explorateur de Symboles" in sym_res.system_prompt
        assert len(sym_res.sources) >= 1

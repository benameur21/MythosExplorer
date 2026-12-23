"""Step 3 — Chunking & Metadata enrichment using LangChain text splitters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.document_parser import ParsedDocument
from utils.helpers import get_logger

logger = get_logger(__name__)


@dataclass
class TextChunk:
    """A single chunk of document text paired with required citation metadata."""

    chunk_id: str
    text: str
    metadata: Dict[str, Any]


class DocumentChunker:
    """Splits ParsedDocument pages into overlapping chunks with rich metadata."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_document(self, parsed_doc: ParsedDocument) -> List[TextChunk]:
        """Split every page of a ParsedDocument while preserving exact page numbers."""
        if not parsed_doc.is_valid:
            logger.warning("Skipping chunking for invalid document: %s", parsed_doc.document.name)
            return []

        doc = parsed_doc.document
        chunks: List[TextChunk] = []
        chunk_counter = 0

        for page in parsed_doc.pages:
            page_splits = self.splitter.split_text(page.text)
            for split_text in page_splits:
                cleaned = split_text.strip()
                if not cleaned:
                    continue
                chunk_counter += 1
                chunk_id = f"{doc.file_hash[:12]}_p{page.page_number}_c{chunk_counter}"
                metadata: Dict[str, Any] = {
                    "chunk_id": chunk_id,
                    "document_name": doc.name,
                    "source": doc.source,
                    "source_url": doc.metadata.get("source_url", ""),
                    "page": int(page.page_number),
                    "file_type": doc.file_type,
                    "file_hash": doc.file_hash,
                    "title": doc.metadata.get("title", doc.name),
                    "mythology": doc.metadata.get("mythology", "Non spécifiée"),
                    "language": doc.metadata.get("language", "auto"),
                    "char_count": len(cleaned),
                }
                chunks.append(TextChunk(chunk_id=chunk_id, text=cleaned, metadata=metadata))

        logger.info(
            "Chunked '%s' into %d chunks (size=%d, overlap=%d)",
            doc.name,
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    def chunk_documents(self, parsed_docs: List[ParsedDocument]) -> List[TextChunk]:
        """Chunk multiple parsed documents into a flat list of TextChunk objects."""
        all_chunks: List[TextChunk] = []
        for parsed in parsed_docs:
            all_chunks.extend(self.chunk_document(parsed))
        return all_chunks

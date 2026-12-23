"""Step 2 — Parsing & Preprocessing for PDF and TXT documents."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

import pymupdf

from src.document_loader import LoadedDocument
from utils.helpers import get_logger

logger = get_logger(__name__)

# Matches explicit section markers like "[Page 2]" in structured TXT documents
_PAGE_MARKER_RE = re.compile(r"^\s*\[Page\s+(\d+)\]\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass
class ParsedPage:
    """Single extracted and cleaned page from a document."""

    page_number: int
    text: str


@dataclass
class ParsedDocument:
    """Result of parsing a LoadedDocument into cleaned pages."""

    document: LoadedDocument
    pages: List[ParsedPage] = field(default_factory=list)
    total_pages: int = 0
    error: Optional[str] = None

    @property
    def is_valid(self) -> bool:
        return self.error is None and len(self.pages) > 0

    @property
    def total_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


class DocumentParser:
    """Extracts, cleans, and paginates text from PDF and TXT files."""

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize whitespace, strip unwanted control chars, and collapse blank lines."""
        if not text:
            return ""

        # Replace non-breaking spaces and soft hyphens
        text = text.replace("\u00a0", " ").replace("\u00ad", "")
        # Remove ASCII control characters except newline and tab
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        # Rejoin hyphenated line breaks typical in PDFs (e.g. "mytho-\nlogy" -> "mythology")
        text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse excessive spaces/tabs on each line
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
        cleaned = "\n".join(lines)
        # Collapse 3+ consecutive newlines to 2
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def parse(self, document: LoadedDocument) -> ParsedDocument:
        """Dispatch parsing according to document file type."""
        if document.file_type == "pdf":
            return self._parse_pdf(document)
        if document.file_type == "txt":
            return self._parse_txt(document)
        return ParsedDocument(
            document=document,
            error=f"Type de fichier non supporté : {document.file_type}",
        )

    def _parse_pdf(self, document: LoadedDocument) -> ParsedDocument:
        """Extract text page by page from a PDF using PyMuPDF."""
        pages: List[ParsedPage] = []
        try:
            with pymupdf.open(str(document.path)) as pdf:
                total_pages = len(pdf)
                if total_pages == 0:
                    return ParsedDocument(
                        document=document,
                        total_pages=0,
                        error="Le document PDF ne contient aucune page.",
                    )

                for idx, page in enumerate(pdf, start=1):
                    raw_text = page.get_text("text") or ""
                    cleaned = self.clean_text(raw_text)
                    if cleaned:
                        pages.append(ParsedPage(page_number=idx, text=cleaned))

            if not pages:
                logger.warning("PDF contains no extractable text: %s", document.name)
                return ParsedDocument(
                    document=document,
                    total_pages=total_pages,
                    error="Aucun texte extractible trouvé (PDF possiblement scanné ou vide).",
                )

            logger.info(
                "Parsed PDF '%s': %d/%d pages with text",
                document.name,
                len(pages),
                total_pages,
            )
            return ParsedDocument(document=document, pages=pages, total_pages=total_pages)

        except Exception as exc:
            logger.error("Failed to parse PDF '%s': %s", document.name, exc)
            return ParsedDocument(
                document=document,
                error=f"Impossible de lire le PDF '{document.name}' (fichier corrompu ou illisible) : {exc}",
            )

    def _parse_txt(self, document: LoadedDocument) -> ParsedDocument:
        """Extract text from a TXT file, honoring optional [Page N] markers."""
        raw_text: Optional[str] = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                raw_text = document.path.read_text(encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
            except OSError as exc:
                logger.error("Failed to read TXT '%s': %s", document.name, exc)
                return ParsedDocument(
                    document=document,
                    error=f"Erreur de lecture du fichier TXT '{document.name}' : {exc}",
                )

        if raw_text is None:
            return ParsedDocument(
                document=document,
                error=f"Encodage non reconnu pour '{document.name}'.",
            )

        cleaned_full = self.clean_text(raw_text)
        if not cleaned_full:
            logger.warning("TXT document is empty: %s", document.name)
            return ParsedDocument(
                document=document,
                total_pages=0,
                error="Le document TXT est vide.",
            )

        # Check for explicit [Page N] markers
        matches = list(_PAGE_MARKER_RE.finditer(cleaned_full))
        pages: List[ParsedPage] = []
        if matches:
            for i, match in enumerate(matches):
                page_num = int(match.group(1))
                start = match.end()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned_full)
                section_text = self.clean_text(cleaned_full[start:end])
                if section_text:
                    pages.append(ParsedPage(page_number=page_num, text=section_text))
        else:
            pages.append(ParsedPage(page_number=1, text=cleaned_full))

        total_pages = len(pages)
        logger.info("Parsed TXT '%s': %d page(s)", document.name, total_pages)
        return ParsedDocument(document=document, pages=pages, total_pages=total_pages)

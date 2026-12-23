"""Step 1 — Document Loading for MythosExplorer RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from config.settings import DOCUMENTS_DIR, SUPPORTED_EXTENSIONS
from utils.helpers import (
    compute_bytes_hash,
    compute_file_hash,
    get_logger,
    load_sources_manifest,
    sanitize_filename,
)

logger = get_logger(__name__)


@dataclass
class LoadedDocument:
    """Represents a discovered document ready for parsing."""

    name: str
    path: Path
    file_type: str  # "pdf" or "txt"
    size_bytes: int
    file_hash: str
    source: str
    metadata: Dict[str, str] = field(default_factory=dict)


class DocumentLoader:
    """Loads PDF and TXT documents from disk or Streamlit uploads."""

    def __init__(self, documents_dir: Path = DOCUMENTS_DIR) -> None:
        self.documents_dir = Path(documents_dir)
        self.documents_dir.mkdir(parents=True, exist_ok=True)

    def load_documents(self) -> List[LoadedDocument]:
        """Scan documents_dir and return all supported documents with metadata."""
        manifest = load_sources_manifest(self.documents_dir)
        loaded: List[LoadedDocument] = []

        if not self.documents_dir.exists():
            logger.warning("Documents directory does not exist: %s", self.documents_dir)
            return loaded

        for path in sorted(self.documents_dir.iterdir()):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            try:
                file_hash = compute_file_hash(path)
                size_bytes = path.stat().st_size
                manifest_entry = manifest.get(path.name, {})
                source_url = str(manifest_entry.get("source_url", "")).strip()

                doc = LoadedDocument(
                    name=path.name,
                    path=path,
                    file_type=ext.lstrip("."),
                    size_bytes=size_bytes,
                    file_hash=file_hash,
                    source=source_url or str(path),
                    metadata={
                        "title": str(manifest_entry.get("title", path.stem)),
                        "mythology": str(manifest_entry.get("mythology", "Non spécifiée")),
                        "language": str(manifest_entry.get("language", "auto")),
                        "author": str(manifest_entry.get("author", "Non spécifié")),
                        "license": str(manifest_entry.get("license", "")),
                        "source_url": source_url,
                    },
                )
                loaded.append(doc)
                logger.info("Loaded document: %s (%s, %d bytes)", doc.name, doc.file_type, doc.size_bytes)
            except OSError as exc:
                logger.error("Failed to read file %s: %s", path.name, exc)

        logger.info("Total documents discovered: %d", len(loaded))
        return loaded

    def save_uploaded_file(
        self,
        filename: str,
        content: bytes,
        allow_overwrite: bool = False,
    ) -> tuple[Optional[Path], str]:
        """Save an uploaded PDF/TXT file to documents_dir with duplicate detection.

        Returns:
            (saved_path_or_none, status_message)
        """
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return None, f"Format non supporté ({ext}). Formats acceptés : PDF, TXT."

        if not content:
            return None, f"Le fichier '{safe_name}' est vide."

        new_hash = compute_bytes_hash(content)

        # Duplicate content check against existing files
        for existing in self.documents_dir.iterdir():
            if existing.is_file() and existing.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    if compute_file_hash(existing) == new_hash:
                        return (
                            None,
                            f"Doublon détecté : le contenu de '{safe_name}' est identique à '{existing.name}'.",
                        )
                except OSError:
                    continue

        target_path = self.documents_dir / safe_name
        if target_path.exists() and not allow_overwrite:
            return (
                None,
                f"Un document nommé '{safe_name}' existe déjà. Supprimez-le ou renommez votre fichier.",
            )

        try:
            target_path.write_bytes(content)
            logger.info("Saved uploaded file: %s (%d bytes)", safe_name, len(content))
            return target_path, f"Document '{safe_name}' ajouté avec succès."
        except OSError as exc:
            logger.error("Could not save uploaded file %s: %s", safe_name, exc)
            return None, f"Erreur lors de l'enregistrement de '{safe_name}' : {exc}"

    def is_protected_document(self, filename: str) -> bool:
        """Return True if filename is one of the built-in core corpus documents in sources_manifest.json."""
        safe_name = Path(filename).name
        manifest = load_sources_manifest(self.documents_dir)
        return safe_name in manifest

    def delete_document(self, filename: str) -> tuple[bool, str]:
        """Delete a user-uploaded document from documents_dir. Core corpus documents are protected."""
        safe_name = Path(filename).name
        if self.is_protected_document(safe_name):
            return False, f"Action refusée : '{safe_name}' fait partie du corpus principal protégé et ne peut pas être supprimé."
        target_path = self.documents_dir / safe_name
        if not target_path.exists() or not target_path.is_file():
            return False, f"Document introuvable : '{safe_name}'."
        try:
            target_path.unlink()
            logger.info("Deleted document: %s", safe_name)
            return True, f"Document '{safe_name}' supprimé."
        except OSError as exc:
            logger.error("Failed to delete %s: %s", safe_name, exc)
            return False, f"Impossible de supprimer '{safe_name}' : {exc}"

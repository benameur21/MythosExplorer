"""Shared utility functions: logging, hashing, text formatting, manifest I/O."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict

from config.settings import DOCUMENTS_DIR, LOGS_DIR, SOURCES_MANIFEST_FILENAME


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger writing to console and logs/mythosexplorer.log."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        log_file = LOGS_DIR / "mythosexplorer.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Fall back gracefully to console-only logging
        pass

    logger.propagate = False
    return logger


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file for change and duplicate detection."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha256.update(block)
    return sha256.hexdigest()


def compute_bytes_hash(data: bytes) -> str:
    """Compute SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Keep a safe basename preserving letters, digits, dots, underscores, and hyphens."""
    base = Path(filename).name
    cleaned = re.sub(r"[^a-zA-Z0-9._\- ]+", "_", base).strip()
    return cleaned or "document.txt"


def format_file_size(size_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} o"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} Ko"
    return f"{size_bytes / (1024 * 1024):.2f} Mo"


def load_sources_manifest(documents_dir: Path = DOCUMENTS_DIR) -> Dict[str, Dict[str, Any]]:
    """Load optional sources_manifest.json storing original links and references."""
    manifest_path = documents_dir / SOURCES_MANIFEST_FILENAME
    if not manifest_path.exists():
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_json_file(path: Path, data: Any) -> None:
    """Atomically write JSON data with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def load_json_file(path: Path, default: Any = None) -> Any:
    """Safely load JSON data, returning default on missing or corrupt files."""
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default

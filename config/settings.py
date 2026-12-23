"""Central configuration for MythosExplorer RAG application."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

APP_NAME = "MythosExplorer"
APP_SUBTITLE = "Assistant Intelligent de Mythologie Comparée (RAG)"

DATA_DIR = BASE_DIR / "data"
DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", str(DATA_DIR / "documents")))
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", str(BASE_DIR / "vectorstore")))
LOGS_DIR = BASE_DIR / "logs"

# Ensure runtime directories exist
DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Supported document types
SUPPORTED_EXTENSIONS = (".pdf", ".txt")

# Chunking defaults (per specification)
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Embeddings defaults
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-m3",
)
AVAILABLE_EMBEDDING_MODELS = [
    "BAAI/bge-m3",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
]

# ChromaDB defaults
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "mythosexplorer_corpus")
INDEX_REGISTRY_FILENAME = "indexed_documents.json"

# Retrieval defaults
DEFAULT_TOP_K = int(os.getenv("TOP_K", "6"))
DEFAULT_SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))

# Groq LLM defaults
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
DEFAULT_LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
AVAILABLE_LLM_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "allam-2-7b",
]
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# Strict fallback messages required by specification (FR & EN)
INSUFFICIENT_CONTEXT_MESSAGE = (
    "Je ne dispose pas d'informations suffisantes dans les documents fournis "
    "pour répondre à cette question."
)
INSUFFICIENT_CONTEXT_MESSAGE_EN = (
    "I do not have sufficient information in the provided documents "
    "to answer this question."
)

# Manifest filename for preserving original document links/references
SOURCES_MANIFEST_FILENAME = "sources_manifest.json"

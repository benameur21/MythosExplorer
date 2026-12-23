"""Step 8 — Answer Generation via Groq API with citation formatting."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from groq import Groq

from config.settings import (
    DEFAULT_LLM_MODEL,
    GROQ_API_KEY,
    INSUFFICIENT_CONTEXT_MESSAGE,
    INSUFFICIENT_CONTEXT_MESSAGE_EN,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
)
from src.document_retriever import RetrievedChunk
from utils.helpers import get_logger

logger = get_logger(__name__)


@dataclass
class GeneratedAnswer:
    """Structured answer returned by the generator."""

    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    model: str = ""
    insufficient_context: bool = False
    error: Optional[str] = None


class AnswerGenerator:
    """Generates grounded answers using the Groq LLM API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_LLM_MODEL,
        temperature: float = LLM_TEMPERATURE,
        max_tokens: int = LLM_MAX_TOKENS,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.getenv("GROQ_API_KEY", GROQ_API_KEY)).strip()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Groq API key is present."""
        return bool(self.api_key) and self.api_key != "your_groq_api_key_here"

    def expand_search_query(self, query: str) -> str:
        """Translate/expand a FR/EN user question into English search keywords for primary sources.

        Falls back silently to the original query if Groq is unconfigured or errors.
        """
        if not self.is_configured() or not query.strip():
            return query
        # Prefer fast non-reasoning model for query expansion if using gpt-oss
        expansion_model = (
            "qwen/qwen3.8-27b" if "gpt-oss" in self.model else self.model
        )
        try:
            client = Groq(api_key=self.api_key)
            completion = client.chat.completions.create(
                model=expansion_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Convert the user's mythology question into a concise English semantic search query "
                            "(8-16 keywords/names/concepts as they might appear in ancient primary-source translations "
                            "like Hesiod's Theogony, Plutarch, Budge, or the Eddas). Return ONLY the search query, nothing else."
                        ),
                    },
                    {"role": "user", "content": query.strip()},
                ],
                temperature=0.0,
                max_tokens=120,
            )
            expanded = (completion.choices[0].message.content or "").strip().strip('"').strip("'")
            if expanded and len(expanded) <= 300:
                logger.info("Expanded retrieval query: '%s' -> '%s'", query[:60], expanded)
                return expanded
        except Exception as exc:
            logger.warning("Query expansion skipped (%s); using original query.", exc)
        return query

    def check_connection(self) -> tuple[bool, str]:
        """Lightweight check of Groq API configuration status."""
        if not self.is_configured():
            return False, "Clé API Groq non configurée (GROQ_API_KEY absente dans .env)."
        try:
            client = Groq(api_key=self.api_key)
            # Fast models.list() call verifies key without consuming completion tokens
            client.models.list()
            return True, f"Connecté à Groq ({self.model})"
        except Exception as exc:
            logger.error("Groq connection check failed: %s", exc)
            return False, f"Erreur de connexion Groq : {exc}"

    @staticmethod
    def deduplicate_sources(chunks: List[RetrievedChunk]) -> List[Dict[str, Any]]:
        """Build deduplicated, sorted list of document + page citations from chunks."""
        seen = set()
        sources: List[Dict[str, Any]] = []
        for chunk in chunks:
            key = (chunk.document_name, chunk.page)
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                {
                    "document_name": chunk.document_name,
                    "title": chunk.title,
                    "page": chunk.page,
                    "similarity_score": chunk.similarity_score,
                    "mythology": chunk.mythology,
                    "source_url": chunk.source_url,
                }
            )
        return sources

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        chunks: List[RetrievedChunk],
        has_sufficient_context: bool = True,
        lang: str = "fr",
    ) -> GeneratedAnswer:
        """Generate a grounded answer from Groq or return the strict fallback message."""
        fallback_msg = (
            INSUFFICIENT_CONTEXT_MESSAGE_EN if lang == "en" else INSUFFICIENT_CONTEXT_MESSAGE
        )
        if not has_sufficient_context or not chunks:
            return GeneratedAnswer(
                answer=fallback_msg,
                sources=[],
                model=self.model,
                insufficient_context=True,
            )

        if not self.is_configured():
            msg = (
                "Impossible de générer la réponse : la clé API Groq (`GROQ_API_KEY`) "
                "n'est pas configurée dans votre fichier `.env`."
            )
            return GeneratedAnswer(
                answer=msg,
                sources=self.deduplicate_sources(chunks),
                model=self.model,
                error=msg,
            )

        try:
            client = Groq(api_key=self.api_key)
            completion = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            answer_text = (completion.choices[0].message.content or "").strip()
            if not answer_text:
                answer_text = fallback_msg

            low_answer = answer_text.lower()
            insufficient = (
                INSUFFICIENT_CONTEXT_MESSAGE.lower() in low_answer
                or INSUFFICIENT_CONTEXT_MESSAGE_EN.lower() in low_answer
            )
            sources = [] if insufficient else self.deduplicate_sources(chunks)

            logger.info(
                "Generated answer with model '%s' (%d chars, insufficient=%s)",
                self.model,
                len(answer_text),
                insufficient,
            )
            return GeneratedAnswer(
                answer=answer_text,
                sources=sources,
                model=self.model,
                insufficient_context=insufficient,
            )
        except Exception as exc:
            logger.error("Groq generation failed: %s", exc)
            err_msg = f"Erreur lors de la génération via Groq ({self.model}) : {exc}"
            return GeneratedAnswer(
                answer=err_msg,
                sources=[],
                model=self.model,
                error=err_msg,
            )

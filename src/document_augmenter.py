"""Step 7 — Dynamic Context Augmentation & strict grounding prompt builder."""

from __future__ import annotations

import re
from typing import List, Tuple

from config.settings import INSUFFICIENT_CONTEXT_MESSAGE, INSUFFICIENT_CONTEXT_MESSAGE_EN
from src.document_retriever import RetrievedChunk

_FRENCH_MARKERS = {
    "le", "la", "les", "des", "une", "un", "du", "de", "dans", "pour", "par",
    "sur", "avec", "est", "sont", "qui", "que", "quoi", "quel", "quelle",
    "quels", "quelles", "comment", "pourquoi", "quand", "où", "selon",
    "comparez", "décrivez", "racontez", "entre", "chez", "leur", "leurs",
    "ces", "cette", "cet", "au", "aux", "et", "ou", "pas", "plus", "moins",
    "dieu", "dieux", "mythe", "mythes", "mythologie", "récit", "symbole",
    "entités", "début", "origine", "origines", "monde", "création",
}
_ENGLISH_MARKERS = {
    "the", "is", "are", "was", "were", "what", "who", "how", "why", "when",
    "where", "which", "does", "did", "do", "can", "about", "according", "from",
    "with", "into", "between", "their", "they", "them", "this", "that", "these",
    "those", "and", "or", "not", "in", "of", "to", "for", "on", "at", "by",
    "compare", "describe", "explain", "tell", "role", "story", "myth", "god",
    "gods", "symbol", "beginning", "primordial", "world", "creation", "after",
}


def detect_language(text: str) -> str:
    """Detect whether a user query is French ('fr') or English ('en')."""
    if not text or not text.strip():
        return "fr"
    low = text.lower()
    # Strong signal: French diacritics/characters
    if re.search(r"[éèêëàâäîïôöùûüçœæ]", low):
        return "fr"
    tokens = re.findall(r"[a-z]+", low)
    fr_score = sum(1 for t in tokens if t in _FRENCH_MARKERS)
    en_score = sum(1 for t in tokens if t in _ENGLISH_MARKERS)
    if en_score > fr_score:
        return "en"
    if fr_score > en_score:
        return "fr"
    # Default to English for bare ASCII keyword queries (matches primary sources)
    return "en"


class ContextAugmenter:
    """Builds grounded system and user prompts strictly from retrieved chunks."""

    @staticmethod
    def _lang_instructions(lang: str) -> Tuple[str, str]:
        """Return (language_rule, fallback_message) for 'en' or 'fr'."""
        if lang == "en":
            return (
                "IMPORTANT LANGUAGE RULE: The user asked in ENGLISH. You MUST write your ENTIRE answer in ENGLISH (including headings, table headers, and source labels).",
                INSUFFICIENT_CONTEXT_MESSAGE_EN,
            )
        return (
            "RÈGLE DE LANGUE IMPORTANTE : L'utilisateur a posé sa question en FRANÇAIS. Tu DOIS rédiger TOUTE ta réponse en FRANÇAIS (y compris les titres, en-têtes de tableaux et sources).",
            INSUFFICIENT_CONTEXT_MESSAGE,
        )

    def format_context(self, chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks with explicit document names and page references."""
        if not chunks:
            return "(No relevant document excerpt found.)"

        blocks: List[str] = []
        for chunk in chunks:
            header = (
                f"--- EXCERPT {chunk.rank} | Document: {chunk.document_name} "
                f"| Page: {chunk.page} | Similarity score: {chunk.similarity_score:.2f} ---"
            )
            blocks.append(f"{header}\n{chunk.content}")
        return "\n\n".join(blocks)

    def build_messages(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        lang: str = "",
    ) -> Tuple[str, str]:
        """Return (system_prompt, user_prompt) strictly matching the user's language."""
        detected = lang or detect_language(query)
        lang_rule, fallback = self._lang_instructions(detected)
        context_block = self.format_context(chunks)

        if detected == "en":
            system_prompt = (
                "You are MythosExplorer, an intelligent academic assistant specialized in studying "
                "and comparing ancient mythologies (Greek, Egyptian, Norse, etc.).\n\n"
                f"{lang_rule}\n\n"
                "STRICT RULES:\n"
                "1. Answer ONLY from the document excerpts provided in the CONTEXT.\n"
                "2. NEVER invent facts, quotes, document names, or page numbers.\n"
                "3. If the provided context does not contain enough information to answer reliably, "
                f'reply EXACTLY:\n"{fallback}"\n'
                "4. Explicitly cite used sources in the format `[DocumentName, p. X]` in your answer.\n"
                "5. When comparing mythologies, clearly distinguish structural similarities, "
                "documented historical influences, and cultural differences."
            )
            user_prompt = (
                "DOCUMENT CONTEXT:\n"
                f"{context_block}\n\n"
                "USER QUESTION:\n"
                f"{query.strip()}\n\n"
                "INSTRUCTION:\n"
                "Answer clearly and rigorously in ENGLISH using exclusively the context above. "
                "End your answer by briefly listing the sources used (document and page number). "
                f'If the context cannot answer the question, reply EXACTLY: "{fallback}"'
            )
        else:
            system_prompt = (
                "Tu es MythosExplorer, un assistant académique intelligent spécialisé dans l'étude "
                "et la comparaison des mythologies anciennes (grecque, égyptienne, nordique, etc.).\n\n"
                f"{lang_rule}\n\n"
                "RÈGLES STRICTES :\n"
                "1. Réponds UNIQUEMENT à partir des extraits documentaires fournis dans le CONTEXTE.\n"
                "2. N'invente JAMAIS de faits, de citations, de noms de documents ou de numéros de page.\n"
                "3. Si le contexte fourni ne contient pas suffisamment d'informations pour répondre de manière fiable, "
                f"réponds EXACTEMENT :\n« {fallback} »\n"
                "4. Cite explicitement les sources utilisées au format `[NomDuDocument, p. X]` dans ta réponse.\n"
                "5. Lorsque la question porte sur une comparaison entre mythologies, distingue clairement "
                "les similitudes structurelles, les influences historiques documentées et les différences culturelles."
            )
            user_prompt = (
                "CONTEXTE DOCUMENTAIRE :\n"
                f"{context_block}\n\n"
                "QUESTION DE L'UTILISATEUR :\n"
                f"{query.strip()}\n\n"
                "CONSIGNE :\n"
                "Réponds de façon claire et structurée en FRANÇAIS en t'appuyant exclusivement sur le contexte ci-dessus. "
                "Termine ta réponse en indiquant brièvement les sources utilisées (document et numéro de page). "
                f"Si le contexte ne permet pas de répondre, indique exactement : « {fallback} »"
            )
        return system_prompt, user_prompt

    def build_comparison_messages(
        self,
        topic: str,
        civilizations: List[str],
        chunks: List[RetrievedChunk],
        lang: str = "",
    ) -> Tuple[str, str]:
        """Build structured Cross-Civilization Comparison prompt matching user language."""
        detected = lang or detect_language(topic)
        lang_rule, fallback = self._lang_instructions(detected)
        context_block = self.format_context(chunks)
        civ_list = ", ".join(civilizations)

        if detected == "en":
            system_prompt = (
                "You are MythosExplorer in **Cross-Civilization Comparison** mode.\n"
                "You analyze and compare ancient primary sources with academic rigor.\n\n"
                f"{lang_rule}\n\n"
                "STRICT RULES:\n"
                "1. Rely ONLY on the excerpts in the CONTEXT below.\n"
                "2. NEVER confuse structural similarity with direct equivalence or historical influence.\n"
                "3. Cite every claim using `[DocumentName, p. X]`.\n"
                f'4. If the excerpts cannot support the comparison, reply EXACTLY:\n"{fallback}"'
            )
            user_prompt = (
                f"CIVILIZATIONS COMPARED: {civ_list}\n"
                f"TOPIC / FIGURE: {topic.strip()}\n\n"
                "PRIMARY-SOURCE EXCERPTS:\n"
                f"{context_block}\n\n"
                "REQUIRED STRUCTURE (IN ENGLISH):\n"
                "1. **Comparative Summary Table** (Civilization | Figure/Concept | Role & Attributes | Source)\n"
                "2. **Structural Similarities** (recurring motifs attested in the texts)\n"
                "3. **Cultural & Theological Differences**\n"
                "4. **Historical Caution** (distinguishing parallels from attested influences)\n"
                "5. **Sources Used** (document and exact page)"
            )
        else:
            system_prompt = (
                "Tu es MythosExplorer en mode **Comparaison Inter-Civilisations**.\n"
                "Tu analyses et compares des sources primaires anciennes avec rigueur académique.\n\n"
                f"{lang_rule}\n\n"
                "RÈGLES STRICTES :\n"
                "1. Appuie-toi UNIQUEMENT sur les extraits du CONTEXTE ci-dessous.\n"
                "2. Ne confonds JAMAIS similitude structurelle et équivalence directe ou influence historique.\n"
                "3. Cite chaque affirmation avec `[NomDuDocument, p. X]`.\n"
                f"4. Si les extraits ne permettent pas de comparer le thème demandé, réponds EXACTEMENT :\n« {fallback} »"
            )
            user_prompt = (
                f"CIVILISATIONS COMPARÉES : {civ_list}\n"
                f"THÈME / FIGURE : {topic.strip()}\n\n"
                "EXTRAITS DES SOURCES PRIMAIRES :\n"
                f"{context_block}\n\n"
                "STRUCTURE ATTENDUE (EN FRANÇAIS) :\n"
                "1. **Tableau comparatif synthétique** (Civilisation | Figure/Concept | Rôle & attributs | Source)\n"
                "2. **Similitudes structurelles** (motifs récurrents attestés dans les textes)\n"
                "3. **Différences culturelles et théologiques**\n"
                "4. **Prudence historique** (distinguer parallèles et influences attestées)\n"
                "5. **Sources utilisées** (document et page exacte)"
            )
        return system_prompt, user_prompt

    def build_myth_explorer_messages(
        self,
        myth_query: str,
        civilization: str,
        chunks: List[RetrievedChunk],
        lang: str = "",
    ) -> Tuple[str, str]:
        """Build narrative Myth Explorer prompt matching user language."""
        detected = lang or detect_language(myth_query)
        lang_rule, fallback = self._lang_instructions(detected)
        context_block = self.format_context(chunks)
        scope = civilization if civilization and civilization != "Toutes" else "All civilizations in corpus"

        if detected == "en":
            system_prompt = (
                "You are MythosExplorer in **Myth Explorer** mode.\n"
                "Your mission is to narrate and contextualize a mythological story strictly from primary sources.\n\n"
                f"{lang_rule}\n\n"
                "STRICT RULES:\n"
                "1. Only include facts, names, and episodes present in the provided excerpts.\n"
                "2. NEVER invent episodes absent from the context.\n"
                "3. Cite exact sources as `[DocumentName, p. X]`.\n"
                f'4. If the myth does not appear in the excerpts, reply EXACTLY:\n"{fallback}"'
            )
            user_prompt = (
                f"MYTH / LEGEND REQUESTED: {myth_query.strip()}\n"
                f"SCOPE: {scope}\n\n"
                "PRIMARY-SOURCE EXCERPTS:\n"
                f"{context_block}\n\n"
                "REQUIRED STRUCTURE (IN ENGLISH):\n"
                "1. **Context & Origin of the Story**\n"
                "2. **Key Figures & Deities**\n"
                "3. **Storyline & Key Episodes (attested in the excerpts)**\n"
                "4. **Cultural & Symbolic Significance**\n"
                "5. **Cited Source Passages** (document and page number)"
            )
        else:
            system_prompt = (
                "Tu es MythosExplorer en mode **Explorateur de Mythes**.\n"
                "Ta mission est de raconter et contextualiser un récit mythologique à partir des sources primaires.\n\n"
                f"{lang_rule}\n\n"
                "RÈGLES STRICTES :\n"
                "1. Raconte uniquement les faits, noms et épisodes présents dans les extraits fournis.\n"
                "2. N'invente aucun épisode absent du contexte.\n"
                "3. Cite les sources exactes au format `[NomDuDocument, p. X]`.\n"
                f"4. Si le récit n'apparaît pas dans les extraits, réponds EXACTEMENT :\n« {fallback} »"
            )
            user_prompt = (
                f"MYTHE / LÉGENDE DEMANDÉ(E) : {myth_query.strip()}\n"
                f"CADRE : {scope}\n\n"
                "EXTRAITS DES SOURCES PRIMAIRES :\n"
                f"{context_block}\n\n"
                "STRUCTURE ATTENDUE (EN FRANÇAIS) :\n"
                "1. **Contexte & Origine du récit**\n"
                "2. **Figures et divinités principales**\n"
                "3. **Déroulement du récit (épisodes clés attestés dans les extraits)**\n"
                "4. **Signification culturelle & symbolique**\n"
                "5. **Passages sources cités** (document et numéro de page)"
            )
        return system_prompt, user_prompt

    def build_symbol_explorer_messages(
        self,
        symbol: str,
        chunks: List[RetrievedChunk],
        lang: str = "",
    ) -> Tuple[str, str]:
        """Build Symbol Explorer prompt matching user language."""
        detected = lang or detect_language(symbol)
        lang_rule, fallback = self._lang_instructions(detected)
        context_block = self.format_context(chunks)

        if detected == "en":
            system_prompt = (
                "You are MythosExplorer in **Symbol Explorer** mode.\n"
                "You analyze symbols, natural elements, sacred artifacts, and recurring motifs in ancient texts.\n\n"
                f"{lang_rule}\n\n"
                "STRICT RULES:\n"
                "1. Base your analysis EXCLUSIVELY on the occurrences and descriptions in the CONTEXT.\n"
                "2. Always cite documents and page numbers `[DocumentName, p. X]`.\n"
                f'3. If the symbol is not documented in the excerpts, reply EXACTLY:\n"{fallback}"'
            )
            user_prompt = (
                f"SYMBOL / MOTIF ANALYZED: {symbol.strip()}\n\n"
                "PRIMARY-SOURCE EXCERPTS:\n"
                f"{context_block}\n\n"
                "REQUIRED STRUCTURE (IN ENGLISH):\n"
                "1. **Nature of the Symbol & Appearances in the Sources**\n"
                "2. **Associated Deities, Places, or Myths**\n"
                "3. **Interpretations & Meanings by Civilization**\n"
                "4. **Cultural Parallels & Contrasts**\n"
                "5. **Sources Cited** (document and page number)"
            )
        else:
            system_prompt = (
                "Tu es MythosExplorer en mode **Explorateur de Symboles**.\n"
                "Tu analyses les symboles, éléments naturels, objets sacrés et motifs récurrents dans les textes anciens.\n\n"
                f"{lang_rule}\n\n"
                "RÈGLES STRICTES :\n"
                "1. Base-toi EXCLUSIVEMENT sur les occurrences et descriptions présentes dans le CONTEXTE.\n"
                "2. Cite systématiquement les documents et numéros de pages `[NomDuDocument, p. X]`.\n"
                f"3. Si le symbole n'est pas documenté dans les extraits, réponds EXACTEMENT :\n« {fallback} »"
            )
            user_prompt = (
                f"SYMBOLE / MOTIF ANALYSÉ : {symbol.strip()}\n\n"
                "EXTRAITS DES SOURCES PRIMAIRES :\n"
                f"{context_block}\n\n"
                "STRUCTURE ATTENDUE (EN FRANÇAIS) :\n"
                "1. **Nature du symbole et apparitions dans les sources**\n"
                "2. **Divinités, lieux ou récits associés**\n"
                "3. **Interprétations & significations par civilisation**\n"
                "4. **Parallèles et contrastes culturels**\n"
                "5. **Sources citées** (document et numéro de page)"
            )
        return system_prompt, user_prompt

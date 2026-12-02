# MythosExplorer — Data Sources

This document describes the initial documentary corpus used by MythosExplorer, an intelligent RAG-based platform for exploring and comparing ancient mythologies.

The initial corpus contains three historical literary sources, representing Greek, Egyptian, and Norse mythology.

## 1. Greek Mythology

| Field | Details |
|---|---|
| Title | *Theogony* |
| Author | Hesiod |
| Translator | Hugh G. Evelyn-White |
| Publication year | 1914 |
| Language | English |
| Civilization | Ancient Greek |
| Source type | Ancient Greek literary poem |
| Source URL | [Perseus Digital Library](http://www.perseus.tufts.edu/hopper/text?doc=urn:cts:greekLit:tlg0020.tlg001.perseus-eng1) |
| Local filename | `theogony_hesiod_evelyn_white_1914.pdf` |

**Content overview:**

- Origins and creation of the universe.
- Genealogy of the Greek gods.
- Primordial deities and Titans.
- Rise of Zeus and the Olympian gods.
- Relationships between gods and other divine beings.

**Preprocessing considerations:**

- Extract the main poem while distinguishing editorial notes and footnotes.
- Preserve the original poem structure and relevant section headings.
- Retain the author, translator, publication year, and page references as metadata.
- Avoid treating editorial commentary as part of Hesiod's original poem.

## 2. Egyptian Mythology

| Field | Details |
|---|---|
| Title | *The Book of the Dead: The Papyrus of Ani in the British Museum* |
| Author / Editor / Translator | E. A. Wallis Budge |
| Publication year | 1895 |
| Language | English, with hieroglyphic and transliterated material |
| Civilization | Ancient Egyptian |
| Source type | Ancient Egyptian funerary religious text and scholarly edition |
| Source URL | [Internet Archive](https://archive.org/details/TheBookOfTheDead-Budge-1895) |
| Local filename | `book_of_the_dead_budge_1895.pdf` |

**Content overview:**

- Ancient Egyptian beliefs about death and the afterlife.
- Funerary rituals and religious practices.
- Judgement of the dead.
- Gods and divine beings associated with the afterlife.
- Spells, prayers, and religious formulae.

**Preprocessing considerations:**

- Distinguish the English translation from hieroglyphic text and transliteration.
- Prioritize the English translation for the initial RAG corpus.
- Preserve relevant section titles, spell numbers, and page references.
- Keep explanatory notes and historical introduction identifiable as separate content.
- Avoid mixing illustrations and poorly extracted scanned pages into the textual corpus.
- Consider the historical age of Budge's translation when presenting interpretations.

## 3. Norse Mythology

| Field | Details |
|---|---|
| Title | *The Poetic Edda* |
| Author | Anonymous traditional Icelandic poets |
| Translator | Henry Adams Bellows |
| Publication year | 1923 |
| Language | English |
| Civilization | Norse |
| Source type | Collection of mythological and heroic poems |
| Source URL | [Internet Archive](https://archive.org/details/poeticedda00edda) |
| Local filename | `poetic_edda_bellows_1923.pdf` |

**Content overview:**

- Norse gods, including Odin, Thor, and Loki.
- Creation and destruction of the world.
- Divine knowledge, prophecies, and conflicts.
- Norse cosmology and beliefs.
- Legendary heroes and heroic narratives.

**Preprocessing considerations:**

- Distinguish the lays of the gods from the lays of the heroes.
- Preserve individual poem titles and their internal structure.
- Separate the poems from the general introduction and translator's notes.
- Preserve explanatory notes when relevant to understanding a poem.
- Exclude publisher material, blank pages, and unrelated preliminary content.
- Retain page references and document metadata for source traceability.

## 4. Corpus Summary

| Civilization | Documents | Publication year |
|---|---:|---:|
| Greek | 1 | 1914 |
| Egyptian | 1 | 1895 |
| Norse | 1 | 1923 |
| **Total** | **3** | — |

The initial corpus is intentionally limited to one carefully selected source per civilization. It will be expanded progressively as the project develops and additional documentary needs are identified.

## 5. Data Management and Traceability

The original PDF documents are stored locally in the project directory and are excluded from Git version control.

Each document should retain metadata such as:

- `source_id`
- `civilization`
- `title`
- `author`
- `translator`
- `publication_year`
- `source_url`
- `page_number`
- `section_title`
- `content_type`

These metadata fields will support document identification, retrieval filtering, and source citation in the RAG application.

## 6. Academic Considerations

The initial sources are historical translations and editions. They provide a documentary foundation for exploring ancient mythology, but they do not represent every surviving tradition or scholarly interpretation.

MythosExplorer will distinguish between:

- Similarities between mythological figures.
- Historically documented cultural influences.
- Explicitly attested divine equivalences.
- Differences in roles, attributes, narratives, and cultural contexts.

Similarity alone will not be treated as proof of historical influence or direct equivalence.

Additional academic sources may be introduced in future versions to improve coverage, contextual accuracy, and historical reliability.
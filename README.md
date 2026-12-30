# 🏛️ MythosExplorer

**An Intelligent RAG-Based Assistant for Exploring and Comparing Ancient Mythologies**

MythosExplorer is an academic Retrieval-Augmented Generation (RAG) web application that allows users to explore and compare **Greek, Egyptian, and Norse mythologies** strictly grounded in **5 authentic public-domain primary-source PDFs**. Every answer is accompanied by exact document and page citations (`[Document, p. X]`), with strict anti-hallucination guardrails and automatic **English / French** language matching.

---

## ✨ Core Features

1. **Grounded Q&A (Chat)** — Natural-language question answering strictly grounded in the primary-source corpus, with numbered citation badges and exact page references.
2. **Cross-Civilization Comparison** — Balanced per-civilization retrieval using ChromaDB metadata filtering to generate structured comparison tables separating structural similarities, historical influences, and cultural differences.
3. **Myth Explorer** — Narrative exploration of ancient myths and legends (origin, key figures, episodes, and symbolic meaning) from original primary texts.
4. **Symbol Explorer** — Cross-source analysis of recurring symbols and motifs (thunderbolt, world tree, serpent/dragon, primordial ocean, sun, monsters) across all civilizations.
5. **Diagnostic Mode** — Toggleable retrieval inspector displaying Top-K chunks, source documents, page numbers, chunk IDs, and cosine similarity scores.
6. **Corpus Protection & Management** — Built-in core primary sources are locked (`🔒 Core` / HTTP `403`), while users can freely upload, index, and delete their own PDF/TXT documents.
7. **Bilingual & Modern Web UI** — Minimalist editorial web interface (`web/server.py` + `web/index.html`) featuring a live **🇫🇷 FR / 🇬🇧 EN** UI switcher, **Dark / Light mode**, session history, and automatic query-language response matching.

---

## 🏗️ Project Structure

```text
MythosExplorer/
│
├── web/                           # Web application (backend + frontend)
│   ├── server.py                  # Starlette / Uvicorn API server
│   └── index.html                 # Minimalist FR/EN + Dark/Light SaaS web UI
│
├── config/
│   └── settings.py                # Centralized configuration & .env loading
│
├── data/
│   └── documents/                 # 5 protected primary-source PDFs + manifest
│       ├── hesiod_theogony.pdf
│       ├── plutarch_isis_osiris_excerpt.pdf
│       ├── budge_book_of_the_dead_excerpt.pdf
│       ├── snorri_prose_edda_excerpt.pdf
│       ├── poetic_edda_voluspa_excerpt.pdf
│       └── sources_manifest.json
│
├── vectorstore/                   # Persistent ChromaDB index (auto-generated)
│
├── src/
│   ├── document_loader.py         # Step 1: PDF/TXT loading, hashing & protection
│   ├── document_parser.py         # Step 2: PyMuPDF/TXT extraction & pagination
│   ├── document_chunk.py          # Step 3: RecursiveCharacterTextSplitter + metadata
│   ├── document_embeddings.py     # Step 4: Cached multilingual BGE-M3 embeddings
│   ├── document_index.py          # Step 5: Persistent ChromaDB + SHA-256 registry
│   ├── document_retriever.py      # Step 6: Top-K cosine search + metadata filtering
│   ├── document_augmenter.py      # Step 7: Bilingual EN/FR strict grounded prompts
│   ├── document_generator.py      # Step 8: Query expansion & Groq LLM generation
│   └── rag_pipeline.py            # End-to-end RAG orchestrator
│
├── utils/
│   └── helpers.py                 # Logging, SHA-256 hashing & JSON utilities
│
├── tests/
│   └── test_rag_pipeline.py       # Automated pytest suite (9 checks)
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## ⚙️ The 8-Stage RAG Pipeline

1. **Document Loading** (`src/document_loader.py`) — Loads `.pdf` and `.txt` files from `data/documents/` or user uploads, with SHA-256 duplicate detection and core-corpus protection.
2. **Parsing & Preprocessing** (`src/document_parser.py`) — Extracts text page by page with **PyMuPDF** (or multi-encoding TXT parsing), cleans whitespace/control characters, preserves 1-based page numbers, and handles corrupt or empty files.
3. **Chunking & Metadata** (`src/document_chunk.py`) — Splits each page using **LangChain `RecursiveCharacterTextSplitter`** (default `800` characters, `150` overlap) and attaches `document_name`, `source`, `source_url`, `page`, `mythology`, and `chunk_id`.
4. **Embeddings** (`src/document_embeddings.py`) — Encodes chunks into L2-normalized vectors using **`BAAI/bge-m3`** (multilingual, cached in memory; `paraphrase-multilingual-MiniLM-L12-v2` also supported).
5. **Indexing & Storage** (`src/document_index.py`) — Stores embeddings, text, and metadata locally in **ChromaDB** (`vectorstore/`). A SHA-256 registry (`indexed_documents.json`) prevents redundant reindexing across restarts.
6. **Retrieval** (`src/document_retriever.py`) — Expands/translates FR/EN questions into primary-source search keywords via Groq (`qwen/qwen3.8-27b`), embeds the query, and retrieves the **Top-K** chunks (default `6`) with cosine similarity scores.
7. **Context Augmentation** (`src/document_augmenter.py`) — Dynamically builds strict EN or FR prompts matching the user's question language, forbidding hallucination or invented references.
8. **Answer Generation** (`src/document_generator.py`) — Calls **Groq API** (`openai/gpt-oss-120b`), returns structured answers with exact citations, or outputs the strict fallback message when context is insufficient:
   - EN: *"I do not have sufficient information in the provided documents to answer this question."*
   - FR: *"Je ne dispose pas d'informations suffisantes dans les documents fournis pour répondre à cette question."*

---

## 🛠️ Tech Stack & Justification

| Component | Technology | Why |
|---|---|---|
| Backend & UI | **Starlette / Uvicorn + Modern Web UI** | Fast, zero-build, minimalist editorial interface |
| PDF Parsing | **PyMuPDF (`pymupdf`)** | Reliable, high-speed page-by-page extraction |
| Chunking | **LangChain Text Splitters** | `RecursiveCharacterTextSplitter` preserves semantic boundaries |
| Embeddings | **Sentence Transformers (`BAAI/bge-m3`)** | Strong cross-lingual FR ↔ EN retrieval on archaic literary texts |
| Vector Store | **ChromaDB** | Local, persistent, metadata-filterable vector database |
| LLM | **Groq API** (`openai/gpt-oss-120b` / `qwen/qwen3.8-27b`) | Fast inference with generous free tier |
| Testing | **pytest** | Automated end-to-end pipeline validation |

---

## 📚 Primary-Source Corpus (5 PDFs, 49 Pages)

| File | Mythology | Pages | Source / License |
|---|---|---|---|
| `hesiod_theogony.pdf` | Greek | 16 p. | Hesiod, *Theogony* (trans. Hugh G. Evelyn-White, 1914) — [Perseus Digital Library](http://www.perseus.tufts.edu/hopper/text?doc=urn:cts:greekLit:tlg0020.tlg001.perseus-eng1), CC BY-SA 3.0 |
| `plutarch_isis_osiris_excerpt.pdf` | Egyptian | 10 p. | Plutarch, *De Iside et Osiride* (trans. Frank Cole Babbitt, Loeb 1936) — [LacusCurtius](https://penelope.uchicago.edu/Thayer/E/Roman/Texts/Plutarch/Moralia/Isis_and_Osiris*/A.html), Public Domain |
| `budge_book_of_the_dead_excerpt.pdf` | Egyptian | 5 p. | Sir E. A. Wallis Budge, *The Book of the Dead* (1895) — [Project Gutenberg #7145](https://www.gutenberg.org/ebooks/7145), Public Domain |
| `snorri_prose_edda_excerpt.pdf` | Norse | 12 p. | Snorri Sturluson, *Prose Edda / Gylfaginning* (trans. Rasmus B. Anderson, 1879) — [Project Gutenberg #18947](https://www.gutenberg.org/ebooks/18947), Public Domain |
| `poetic_edda_voluspa_excerpt.pdf` | Norse | 6 p. | *Elder (Poetic) Edda — Völuspá* (trans. Benjamin Thorpe, 1866) — [Project Gutenberg #14726](https://www.gutenberg.org/ebooks/14726), Public Domain |

---

## 🚀 Installation & Running Locally

### 1. Create / activate virtual environment and install dependencies

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure your Groq API key

Get a free API key at [https://console.groq.com/keys](https://console.groq.com/keys), then copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Set your key inside `.env` (never commit `.env` to Git):

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
EMBEDDING_MODEL=BAAI/bge-m3
TOP_K=6
```

### 3. Launch the web application

```powershell
.\venv\Scripts\python.exe web/server.py
```

Open **[http://localhost:8000](http://localhost:8000)** in your browser. On first launch (if `vectorstore/` is empty), open **Corpus & index** and click **Reindex**.

---

## 🧪 Example Test Queries

- **Greek (Q&A)**: *What are the primordial entities at the beginning of Hesiod's Theogony?*
- **Greek (FR)**: *Quelles sont les entités primordiales au début de la Théogonie d'Hésiode ?*
- **Egyptian (Q&A)**: *What does Plutarch say about Isis and Osiris?*
- **Egyptian (Q&A)**: *What is the Papyrus of Ani mentioned by Budge?*
- **Norse (Q&A)**: *What is Yggdrasil and what are its three roots?*
- **Comparison**: *Creation of the world and forces of chaos*
- **Myth Explorer**: *Ragnarok, the final battle, and the regeneration of the earth*
- **Symbol Explorer**: *serpent dragon Typhon Midgard*
- **Anti-hallucination (out of scope)**: *What is the recipe for chocolate cake?*

---

## ✅ Running Tests

```powershell
.\venv\Scripts\python.exe -m pytest -v tests\test_rag_pipeline.py
```

*(All 9 checks run offline without requiring a live Groq API key.)*

## 👩‍💻 Author

**Islem Ben Ameur**  
*Data Science & AI Engineer*

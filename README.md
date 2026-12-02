
# MythosExplorer

### An Intelligent RAG-Based Platform for Exploring and Comparing Ancient Mythologies

## About the Project

MythosExplorer is an intelligent knowledge exploration platform based on Retrieval-Augmented Generation (RAG). It aims to facilitate access to historical and mythological knowledge by allowing users to explore ancient civilizations, discover their deities, legends, symbols, and beliefs, and compare their mythological traditions.

The system retrieves relevant information from a curated collection of historical and academic documents and uses a Large Language Model (LLM) to generate contextualized, source-grounded answers.

## Objectives

- Explore ancient mythologies and their cultural contexts.
- Retrieve relevant information from historical and academic documents.
- Generate accurate and contextualized answers using RAG.
- Compare deities, myths, symbols, and beliefs across civilizations.
- Distinguish between similarities, historical influences, direct equivalences, and cultural differences.
- Provide source references to support generated answers.

## Main Features

- **Mythology Knowledge Assistant:** Ask questions about ancient gods, legends, and beliefs.
- **Cross-Civilization Comparison:** Compare mythological figures and traditions.
- **Myth and Legend Explorer:** Discover ancient stories and their cultural significance.
- **Symbol and Belief Explorer:** Understand ancient symbols, rituals, and religious concepts.
- **Source-Grounded Answers:** Access the documentary sources supporting generated responses.

## Initial Scope

The project will initially focus on:

- Ancient Greek mythology
- Ancient Egyptian mythology
- Norse mythology

Additional civilizations may be integrated as the project evolves.

## Proposed Technologies

| Component | Technology |
|---|---|
| Programming Language | Python |
| Document Processing | PyMuPDF |
| Text Splitting | LangChain Text Splitters |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Retrieval | Similarity Search |
| Language Model | Ollama / LLM API |
| User Interface | Streamlit |

*The technology stack is proposed and may evolve during development.*

## RAG Architecture

The proposed workflow consists of:

1. Collect historical and academic documents.
2. Extract and preprocess document content.
3. Split documents into smaller text chunks.
4. Generate vector embeddings.
5. Store embeddings in a vector database.
6. Retrieve relevant information based on user queries.
7. Generate contextualized answers using an LLM.
8. Present answers with supporting source references.

## Project Structure

```text
MythosExplorer/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── embeddings/
│   ├── retrieval/
│   └── generation/
│
├── app/
├── tests/
├── docs/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Academic Context

This project is developed as an academic exploration of Retrieval-Augmented Generation and its application to historical and cultural knowledge discovery.

Particular attention will be given to historical accuracy, contextual understanding, and the reliability of generated answers.

## Project Status

**Status:** Initial Setup

Development and experimentation are ongoing.

## License

License to be determined.

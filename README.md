# Tamil Nadu Government Schemes — Hybrid RAG Assistant

A Hybrid Retrieval-Augmented Generation (RAG) system for exploring Tamil Nadu government schemes (`tn.gov.in`). It combines semantic vector retrieval via **FAISS** with structured entity-relationship context from a **Neo4j AuraDB** knowledge graph, served through an interactive **Streamlit** interface.

---

## Architecture & Pipeline

1. **Data Ingestion (`src/ingest.py`):** Scrapes scheme listing content from `tn.gov.in` using `requests` and `BeautifulSoup` and stores deduplicated items in `data/schemes_raw_v2.json`.
2. **Chunking & Vector Indexing (`src/chunk.py`):** Splits scraped content into structured chunks (`data/chunks_v2.json`) and generates a local FAISS index (`data/faiss_index_v2/`).
3. **Knowledge Graph Ingestion (`src/kg_pipeline.py`):** Uses LangChain's `LLMGraphTransformer` to extract `:Scheme` nodes and relationships into Neo4j AuraDB in controlled batches.
4. **Hybrid Retrieval Engine (`src/hybrid_rag.py`):** Runs concurrent/combined retrieval across FAISS and Neo4j to ground LLM responses in both unstructured text and structured graph facts.
5. **Web Frontend (`src/app.py`):** Streamlit interface for querying Tamil Nadu government schemes interactively.

---

## Knowledge Graph Schema

* **Primary Node:** `:Scheme`
* **Relationships:**
  * `OFFERED_BY` — Department or agency offering the scheme
  * `PROVIDES_BENEFIT` — Subsidies, loans, grants, or support provided
  * `TARGETS_BENEFICIARY` — Eligible groups (e.g., MSMEs, farmers, entrepreneurs)
  * `REQUIRES_DOCUMENT` — Supporting documents needed to apply

---

## Project Structure

```text
├── data/
│   ├── faiss_index_v2/
│   │   ├── index.faiss
│   │   └── index.pkl
│   ├── chunks_v2.json
│   └── schemes_raw_v2.json
├── src/
│   ├── app.py            # Streamlit frontend
│   ├── chunk.py          # Text chunking & FAISS indexing
│   ├── hybrid_rag.py     # Dual retrieval engine (FAISS + Neo4j)
│   ├── ingest.py         # Web scraper for tn.gov.in
│   └── kg_pipeline.py    # Batched Neo4j knowledge graph ingestion
├── .env                  # Local environment secrets (not tracked in Git)
├── .gitignore
├── README.md
└── requirements.txt# Week3_Day1_KG RAG_TN Schemes
Hybrid RAG assistant for Tamil Nadu government schemes combining FAISS vector search and a Neo4j AuraDB knowledge graph with a Streamlit interface.

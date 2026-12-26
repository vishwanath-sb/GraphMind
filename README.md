# GraphMind — AI-Powered Knowledge Graph & Hybrid GraphRAG Platform

GraphMind transforms unstructured documents (`.pdf`, `.docx`, `.txt`) into a structured **Neo4j Knowledge Graph** with vector embeddings, an interactive **React Flow** explorer, and a **Hybrid GraphRAG** question-answering assistant that combines **Traditional Vector RAG**, **1–2 Hop GraphRAG**, and **Reciprocal Rank Fusion (RRF)**.

## Screenshots

### Dashboard
![GraphMind Dashboard](docs/screenshots/dashboard.png)

### Document Upload & Extraction
![GraphMind Documents](docs/screenshots/documents.png)

### Interactive Knowledge Graph Explorer
![GraphMind Graph Explorer](docs/screenshots/graph-explorer.png)

### Hybrid GraphRAG Q&A (Vector / Graph / Hybrid Modes)
![GraphMind Ask GraphMind](docs/screenshots/chat.png)

## Architecture

```text
React + TypeScript (Vite, Tailwind, React Flow)
        │  REST / JSON (Axios)
        ▼
FastAPI Backend (Routes → Services → Repositories)
        ├──► LangChain LLM & Embeddings (Gemini / OpenAI)
        ├──► Hybrid Context Fusion Engine (RRF + Deduplication)
        └──► Neo4j (Property Graph + Cosine Vector Index)
```

### End-to-End Data Flow
1. **Document Ingestion**: Files are validated (type, size, SHA-256 hash for deduplication), parsed (`PyMuPDF`, `python-docx`, UTF-8) with PDF page numbers preserved, cleaned, and split into configurable overlapping chunks stored as `(:Document)-[:HAS_CHUNK]->(:Chunk)`.
2. **Structured LLM Extraction**: Each chunk is sent to the configured LLM (`with_structured_output`) with automatic 429 rate-limit retry handling to extract typed entities (`Person`, `Organization`, `Company`, `Technology`, `Product`, `Concept`, `Location`, `Process`, `Department`) and relationships with mandatory `evidence` quotes.
3. **Entity Resolution & Graph Construction**: Entity names are normalized and assigned deterministic UUID5 identifiers so cross-document mentions merge into single `:Entity` nodes, linked via `(:Chunk)-[:MENTIONS {evidence}]->(:Entity)`.
4. **Vector Indexing**: Unchanged chunks are skipped; new chunks are embedded (`gemini-embedding-001` at 768 dims) and stored on `:Chunk(embedding)` backed by a Neo4j cosine vector index (`chunk_embedding_idx`).
5. **Hybrid GraphRAG Q&A (`vector` | `graph` | `hybrid`)**:
   - **Vector RAG**: Embeds the question and runs Neo4j cosine similarity search with configurable similarity thresholds and optional `document_ids` filtering.
   - **GraphRAG**: Extracts entity terms via structured output (falling back to graph overview for global questions) and executes parameterized, read-only 1–2 hop Cypher traversal with source document provenance.
   - **Hybrid Fusion**: Combines both pipelines using **Reciprocal Rank Fusion (RRF)**, deduplicates overlapping evidence, enforces context budgets, and synthesizes a grounded answer with page-numbered citations and retrieval metadata.

## Local Development

1. Copy `.env.example` to `.env` and set your `NEO4J_PASSWORD` and `GOOGLE_API_KEY` (or `OPENAI_API_KEY`).
2. Start Neo4j:
   ```powershell
   docker compose up -d neo4j
   ```
3. Start FastAPI:
   ```powershell
   cd backend
   .\.venv\Scripts\activate
   uvicorn app.main:app --reload
   ```
4. Start React Frontend:
   ```powershell
   cd frontend
   npm run dev
   ```

## Full-Stack Docker Compose

Start all services:
```powershell
docker compose up --build -d
```

- Frontend: `http://localhost:5173`
- Backend Swagger Docs: `http://localhost:8000/docs`
- Neo4j Browser: `http://localhost:7474`

Stop all services (preserves Neo4j graph data and uploaded files):
```powershell
docker compose down
```

Stop and remove volumes (wipes database and uploads):
```powershell
docker compose down -v
```

## Running Tests

Backend (unit, API, fusion, and retrieval mode evaluation):
```powershell
backend\.venv\Scripts\python.exe -m pytest backend/tests -v
```

Frontend (Vitest + React Testing Library):
```powershell
cd frontend
npm test
```

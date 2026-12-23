# GraphMind — AI-Powered Knowledge Graph from Documents

GraphMind transforms unstructured documents (`.pdf`, `.docx`, `.txt`) into a structured **Neo4j Knowledge Graph** with vector embeddings, an interactive **React Flow** explorer, and a **Hybrid GraphRAG** question-answering assistant.

## Screenshots

### Dashboard
![GraphMind Dashboard](docs/screenshots/dashboard.png)

### Document Upload & Extraction
![GraphMind Documents](docs/screenshots/documents.png)

### Interactive Knowledge Graph Explorer
![GraphMind Graph Explorer](docs/screenshots/graph-explorer.png)

### Hybrid GraphRAG Q&A
![GraphMind Ask GraphMind](docs/screenshots/chat.png)

## Architecture

```text
React + TypeScript (Vite, Tailwind, React Flow)
        │  REST / JSON (Axios)
        ▼
FastAPI Backend (Routes → Services → Repositories)
        ├──► LangChain LLM & Embeddings (Gemini / OpenAI)
        └──► Neo4j (Graph + Vector Index)
```

### End-to-End Data Flow
1. **Document Ingestion**: Files are validated (type, size, SHA-256 hash for deduplication), parsed (`PyMuPDF`, `python-docx`, UTF-8), cleaned, and split into overlapping chunks stored as `(:Document)-[:HAS_CHUNK]->(:Chunk)`.
2. **Structured LLM Extraction**: Each chunk is sent to the configured LLM (`with_structured_output`) to extract typed entities (`Person`, `Organization`, `Company`, `Technology`, `Product`, `Concept`, `Location`, `Process`, `Department`) and relationships with exact `evidence` quotes.
3. **Entity Resolution & Graph Construction**: Entity names are normalized and assigned deterministic UUID5 identifiers so cross-document mentions merge into single `:Entity` nodes, linked via `(:Chunk)-[:MENTIONS {evidence}]->(:Entity)`.
4. **Vector Indexing**: Chunk texts are embedded and stored on `:Chunk(embedding)` backed by a Neo4j cosine vector index (`chunk_embedding_idx`).
5. **Hybrid GraphRAG Q&A**: Questions are parsed into key entity terms for **parameterized, read-only Cypher traversal** alongside **vector similarity search**, then synthesized into a grounded answer with source citations.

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

```powershell
backend\.venv\Scripts\python.exe -m pytest backend/tests -v
```

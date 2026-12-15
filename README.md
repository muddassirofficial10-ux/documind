# DocuMind

![CI](https://github.com/muddassirofficial10-ux/documind/actions/workflows/ci.yml/badge.svg)

Ask questions about your documents and get answers **with sources**. DocuMind is a Retrieval-Augmented Generation (RAG) app: it finds the most relevant passages in your files and lets an LLM answer using only those passages, citing the file and page.

## How it works
```
Upload  ->  Load (PDF/DOCX/TXT)  ->  Chunk (800 chars, 150 overlap)  ->  Embed  ->  FAISS index
Ask     ->  Embed question  ->  Top-k search  ->  Relevance guard  ->  LLM with numbered context  ->  Answer + [1][2] sources
```

## Features
- PDF, Word, TXT and Markdown support, with page/section tracking for citations
- Semantic search with FAISS (cosine similarity on normalised embeddings), saved to disk
- Grounded answers: strict system prompt + similarity threshold, so off-topic questions return "not found" instead of a made-up answer
- FastAPI backend with upload / list / delete / ask endpoints and automatic Swagger docs
- Responsive web UI for laptop and phone, with a private workspace per browser
- Two run modes from the same code: fully local (Ollama) or cloud (Groq LLM + in-process fastembed embeddings)
- Public-use protections: per-IP rate limits, document and upload-size limits, path-traversal protection, XSS-safe rendering, graceful 503 when the AI service is down
- 25 automated tests with fake models (no GPU or Ollama needed), Docker image, GitHub Actions CI that builds and smoke-tests the container

## Tech stack
Python, FastAPI, LangChain text splitters, FAISS, NumPy, Ollama (llama3.2, nomic-embed-text), Groq API (Llama 3.1 8B), fastembed (bge-small-en-v1.5, ONNX), HTML/CSS/JavaScript, pytest, Docker, GitHub Actions, Render

## Run locally (Ollama, no API key)
```bash
ollama pull llama3.2
ollama pull nomic-embed-text
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements-dev.txt
uvicorn documind.api:app --reload --port 8001
```
Open http://127.0.0.1:8001 for the app, or http://127.0.0.1:8001/docs for the API.

## Run in cloud mode (Groq + fastembed)
```bash
export LLM_PROVIDER=groq EMBED_PROVIDER=fastembed GROQ_API_KEY=your-key DATA_DIR=data-cloud
uvicorn documind.api:app --port 8001
```
The Docker image uses cloud mode by default. Deploy it on Render (free web service, Docker runtime) and set `GROQ_API_KEY` as an environment variable; the app listens on `$PORT`.

## Run with Docker + Ollama
```bash
docker compose up --build
docker compose exec ollama ollama pull llama3.2
docker compose exec ollama ollama pull nomic-embed-text
```
Then open http://localhost:8001.

## Tests
```bash
python -m pytest -v
```

## Configuration
| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `groq` |
| `EMBED_PROVIDER` | `ollama` | `ollama` or `fastembed` |
| `GROQ_API_KEY` | (none) | Groq key, set as a secret, never in code |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `CHAT_MODEL` | `llama3.2` | Ollama model that writes answers |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `DATA_DIR` | `data` | Where documents and indexes are stored |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `MAX_DOCUMENTS` | `20` | Documents per workspace |
| `ASK_LIMIT` / `UPLOAD_LIMIT` | `20` / `10` | Questions per 10 min / uploads per hour, per IP |
| `MIN_SCORE` | `0.40` | Relevance guard threshold |

## Roadmap
- [x] Version 1: documents, semantic search, cited answers, web UI
- [x] Version 1.5: cloud mode, rate limits, Docker deployment
- [ ] Installable on phones (PWA)
- [ ] Version 2: video, audio and YouTube links (speech-to-text with timestamps)
- [ ] Version 3: visual understanding of video frames and slides

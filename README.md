---
title: DocuMind
emoji: 📄
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
short_description: Ask your documents questions, get cited answers
---


\# DocuMind



!\[CI](https://github.com/muddassirofficial10-ux/documind/actions/workflows/ci.yml/badge.svg)



Ask questions about your documents and get answers \*\*with sources\*\*. DocuMind is a Retrieval-Augmented Generation (RAG) app: it finds the most relevant passages in your files and lets an LLM answer using only those passages, citing the file and page.



\## How it works

```

Upload  ->  Load (PDF/DOCX/TXT)  ->  Chunk (800 chars, 150 overlap)  ->  Embed (nomic-embed-text)  ->  FAISS index

Ask     ->  Embed question  ->  Top-k search  ->  Relevance guard  ->  LLM (llama3.2) with numbered context  ->  Answer + \[1]\[2] sources

```



\## Features

\- PDF, Word, TXT and Markdown support, with page/section tracking for citations

\- Semantic search with FAISS (cosine similarity on normalised embeddings), saved to disk

\- Grounded answers: strict system prompt + similarity threshold, so off-topic questions return "not found" instead of a made-up answer

\- FastAPI backend with upload / list / delete / ask endpoints and automatic Swagger docs

\- Responsive web UI for laptop and phone, with a private workspace per browser

\- Input validation, upload size limit, path-traversal protection, XSS-safe rendering

\- 19 automated tests with fake models (no GPU or Ollama needed), Docker image, GitHub Actions CI



\## Tech stack

Python, FastAPI, LangChain text splitters, FAISS, NumPy, Ollama (llama3.2, nomic-embed-text), HTML/CSS/JavaScript, pytest, Docker, GitHub Actions



\## Run locally

```bash

ollama pull llama3.2

ollama pull nomic-embed-text

python -m venv .venv

.venv\\Scripts\\activate          # Windows  (Linux/macOS: source .venv/bin/activate)

pip install -r requirements-dev.txt

uvicorn documind.api:app --reload --port 8001

```

Open http://127.0.0.1:8001 for the app, or http://127.0.0.1:8001/docs for the API.



\## Run with Docker

```bash

docker compose up --build

docker compose exec ollama ollama pull llama3.2

docker compose exec ollama ollama pull nomic-embed-text

```

Then open http://localhost:8001.



\## Tests

```bash

python -m pytest -v

```



\## Configuration

| Variable | Default | Meaning |

|---|---|---|

| `OLLAMA\_URL` | `http://localhost:11434` | Ollama server |

| `CHAT\_MODEL` | `llama3.2` | Model that writes answers |

| `EMBED\_MODEL` | `nomic-embed-text` | Embedding model |

| `DATA\_DIR` | `data` | Where documents and indexes are stored |

| `MAX\_UPLOAD\_MB` | `20` | Upload size limit |



\## Roadmap

\- \[x] Version 1: documents, semantic search, cited answers, web UI

\- \[ ] Version 1.5: public deployment with a hosted LLM, installable on phones (PWA)

\- \[ ] Version 2: video, audio and YouTube links (speech-to-text with timestamps)

\- \[ ] Version 3: visual understanding of video frames and slides


"""Ingestion pipeline: file -> segments -> chunks -> vectors -> vector store."""
from pathlib import Path

from documind.chunking import make_chunks
from documind.loaders import load_file
from documind.vectorstore import VectorStore


def ingest_file(path, store: VectorStore, embedder) -> int:
    path = Path(path)
    if path.name in store.sources():
        print(f"Skipped {path.name}: already in the store")
        return 0
    segments = load_file(path)
    chunks = make_chunks(segments, start_id=len(store.chunks))  # ids continue after existing chunks
    if not chunks:
        print(f"Skipped {path.name}: no text found (scanned image PDF?)")
        return 0
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.add(chunks, vectors)
    return len(chunks)
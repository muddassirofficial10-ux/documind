"""Turn text into vectors (embeddings) that capture meaning."""
import os

import httpx
import numpy as np

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


class OllamaEmbedder:
    """Creates embeddings with a local Ollama model."""

    def __init__(self, model: str = EMBED_MODEL, url: str = OLLAMA_URL, batch_size: int = 32):
        self.model = model
        self.url = url
        self.batch_size = batch_size

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        # Send texts in batches: faster than one by one, safer than all at once.
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            response = httpx.post(f"{self.url}/api/embed",
                                  json={"model": self.model, "input": batch}, timeout=120)
            response.raise_for_status()  # stop with a clear error if Ollama fails
            vectors.extend(response.json()["embeddings"])
        array = np.array(vectors, dtype="float32")
        # Normalise each vector to length 1, so dot product = cosine similarity.
        array /= np.linalg.norm(array, axis=1, keepdims=True) + 1e-12
        return array

    # nomic-embed-text was trained with these prefixes; using them improves search quality.
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([f"search_query: {text}"])[0]


def get_embedder():
    """The 'switch': choose the embedding provider from an environment variable.
    Today only Ollama; Version 1.5 adds an online provider for the public website."""
    provider = os.getenv("EMBED_PROVIDER", "ollama")
    if provider == "ollama":
        return OllamaEmbedder()
    raise ValueError(f"Unknown EMBED_PROVIDER: {provider}")
"""Turn text into vectors (embeddings) that capture meaning."""
import os

import httpx
import numpy as np

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def normalise(array: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so dot product = cosine similarity."""
    array = np.asarray(array, dtype="float32")
    return array / (np.linalg.norm(array, axis=1, keepdims=True) + 1e-12)


class OllamaEmbedder:
    """Creates embeddings with a local Ollama model (used on your laptop)."""
    dim = 768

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
        return normalise(vectors)

    # nomic-embed-text was trained with these prefixes; using them improves search quality.
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([f"search_query: {text}"])[0]


class FastEmbedEmbedder:
    """A small embedding model that runs inside the app itself (used on the public website)."""

    def __init__(self, model: str = os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")):
        from fastembed import TextEmbedding  # imported here, so laptop runs don't load it
                # threads=1 and small batches keep memory low (free servers have only 512 MB RAM)
        self.model = TextEmbedding(model, cache_dir=os.getenv("MODEL_CACHE"), threads=1)
        self.batch_size = 8
        self.dim = len(next(iter(self.model.embed(["dimension check"]))))  # 384 for bge-small

    # passage_embed / query_embed add the prefixes this model was trained with.
    def embed_documents(self, texts: list[str]) -> np.ndarray:
                return normalise(list(self.model.passage_embed(texts, batch_size=self.batch_size)))

    def embed_query(self, text: str) -> np.ndarray:
        return normalise(list(self.model.query_embed(text)))[0]


def get_embedder():
    """The 'switch': choose the embedding provider from an environment variable."""
    provider = os.getenv("EMBED_PROVIDER", "ollama")
    if provider == "ollama":
        return OllamaEmbedder()
    if provider == "fastembed":
        return FastEmbedEmbedder()
    raise ValueError(f"Unknown EMBED_PROVIDER: {provider}")
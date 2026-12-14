"""Shared test helpers: fake AI models, so tests run fast and without Ollama."""
import hashlib

import numpy as np
import pytest


class FakeEmbedder:
    """Bag-of-words embedder: texts that share words get similar vectors. No AI model needed."""
    dim = 768

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype="float32")
        for word in text.lower().split():
            word = word.strip(".,?!:;()[]\"'")
            if word:
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_documents(self, texts):
        return np.array([self._vector(t) for t in texts], dtype="float32")

    def embed_query(self, text):
        return self._vector(text)


class FakeLLM:
    """Records every prompt it receives and always gives the same answer."""

    def __init__(self):
        self.calls = []

    def chat(self, system, user):
        self.calls.append(user)
        return "Fake answer [1]"


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def llm():
    return FakeLLM()
"""Talk to the language model that writes answers."""
import os

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")


class OllamaLLM:
    """Local model through Ollama (used on your laptop)."""

    def __init__(self, model: str = CHAT_MODEL, url: str = OLLAMA_URL):
        self.model = model
        self.url = url

    def chat(self, system: str, user: str) -> str:
        response = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},  # the rules
                    {"role": "user", "content": user},      # context + question
                ],
                "stream": False,
                "options": {"temperature": 0.1},  # low = factual and consistent, not creative
            },
            timeout=300,
        )
        response.raise_for_status()
        return response.json()["message"]["content"].strip()


class GroqLLM:
    """Groq cloud API (OpenAI-compatible, fast, free tier). Used on the public website."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")):
        self.model = model

    def chat(self, system: str, user: str) -> str:
        key = os.getenv("GROQ_API_KEY")  # secret: read from the environment, never written in code
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")
        response = httpx.post(
            self.URL,
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.1,
                "max_tokens": 800,  # cap the answer length (cost and speed)
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


def get_llm():
    """The 'switch': Ollama on your laptop, Groq on the public website."""
    provider = os.getenv("LLM_PROVIDER", "ollama")
    if provider == "ollama":
        return OllamaLLM()
    if provider == "groq":
        return GroqLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
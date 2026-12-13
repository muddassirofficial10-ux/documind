"""Talk to the language model that writes answers."""
import os

import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2")


class OllamaLLM:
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


def get_llm():
    """The 'switch': Ollama on your laptop; Version 1.5 adds Groq for the public website."""
    provider = os.getenv("LLM_PROVIDER", "ollama")
    if provider == "ollama":
        return OllamaLLM()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
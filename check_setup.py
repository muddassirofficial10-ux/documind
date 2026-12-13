import httpx, faiss, fastapi, pypdf, docx
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("Libraries OK. FastAPI", fastapi.__version__, "| FAISS", faiss.__version__)

r = httpx.post("http://localhost:11434/api/embed",
               json={"model": "nomic-embed-text", "input": "hello world"}, timeout=60)
vec = r.json()["embeddings"][0]
print("Embedding OK. Vector length:", len(vec))

r = httpx.post("http://localhost:11434/api/generate",
               json={"model": "llama3.2", "prompt": "Say hi in 5 words.", "stream": False}, timeout=120)
print("LLM OK:", r.json()["response"])
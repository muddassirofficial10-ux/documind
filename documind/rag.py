"""RAG: retrieve the best chunks, then let the LLM answer using only them."""
from dataclasses import dataclass, field

from documind.vectorstore import VectorStore

NOT_FOUND = "I couldn't find this in your documents."

SYSTEM_PROMPT = f"""You are DocuMind, an assistant that answers questions using ONLY the context
from the user's documents.
Rules:
- Use only facts found in the context. Never use outside knowledge.
- If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
- After each fact, cite its source number in square brackets, like [1] or [2].
- Be clear and concise."""


@dataclass
class Answer:
    text: str
    sources: list[dict] = field(default_factory=list)


def build_prompt(question: str, results) -> str:
    blocks = []
    for n, (chunk, score) in enumerate(results, start=1):
        blocks.append(f"[{n}] ({chunk.source}, {chunk.location})\n{chunk.text}")
    context = "\n\n".join(blocks)
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def answer_question(question: str, store: VectorStore, embedder, llm,
                    k: int = 4, min_score: float = 0.40) -> Answer:
    # 1. Retrieve: find the k chunks closest in meaning to the question.
    results = store.search(embedder.embed_query(question), k=k)

    # 2. Guard: if nothing is relevant enough, do not ask the LLM at all (no hallucination, no cost).
    results = [(c, s) for c, s in results if s >= min_score]
    if not results:
        return Answer(NOT_FOUND)

    # 3. Generate: the LLM answers using only these chunks.
    text = llm.chat(SYSTEM_PROMPT, build_prompt(question, results))

    sources = [{"n": n, "source": c.source, "location": c.location, "score": round(s, 3),
                "preview": c.text[:200]}
               for n, (c, s) in enumerate(results, start=1)]
    return Answer(text, sources)
import sys
import time
from documind.embeddings import get_embedder
from documind.llm import get_llm
from documind.rag import answer_question
from documind.vectorstore import VectorStore

store = VectorStore("data/default")
question = sys.argv[1]

start = time.time()
answer = answer_question(question, store, get_embedder(), get_llm())
print(f"Q: {question}\n")
print(f"A: {answer.text}\n")
for s in answer.sources:
    print(f"  [{s['n']}] {s['source']} | {s['location']} | score {s['score']}")
print(f"\n({time.time() - start:.1f}s)")
import sys
import time
from documind.embeddings import get_embedder
from documind.ingest import ingest_file
from documind.vectorstore import VectorStore

store = VectorStore("data/default")
embedder = get_embedder()
command = sys.argv[1]

if command == "add":
    for file in sys.argv[2:]:
        start = time.time()
        n = ingest_file(file, store, embedder)
        print(f"Added {n} chunks from {file} in {time.time() - start:.1f}s")
    print(f"Store now has {store.index.ntotal} chunks from: {store.sources()}")

elif command == "search":
    question = sys.argv[2]
    start = time.time()
    results = store.search(embedder.embed_query(question), k=4)
    print(f"Searched {store.index.ntotal} chunks in {time.time() - start:.2f}s\n")
    for chunk, score in results:
        print(f"[{score:.3f}] {chunk.source} | {chunk.location}")
        print("   " + chunk.text[:200].replace("\n", " ") + "\n")
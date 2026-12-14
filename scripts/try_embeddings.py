import sys
from documind.embeddings import get_embedder
from documind.loaders import load_file
from documind.chunking import make_chunks

embedder = get_embedder()

# Part 1: meaning beats keywords
sentences = [
    "Steps to change your login credentials",
    "The weather in Dubai is very hot in summer",
    "Invoices must be paid within 30 days",
]
query = "How do I reset my password?"
scores = embedder.embed_documents(sentences) @ embedder.embed_query(query)
print(f"Query: {query}")
for s, score in sorted(zip(sentences, scores), key=lambda x: -x[1]):
    print(f"  {score:.3f}  {s}")

# Part 2: search your own document
chunks = make_chunks(load_file(sys.argv[1]))
vectors = embedder.embed_documents([c.text for c in chunks])
print(f"\nEmbedded {len(chunks)} chunks -> matrix shape {vectors.shape}")

question = sys.argv[2]
scores = vectors @ embedder.embed_query(question)
best = scores.argsort()[::-1][:2]  # indexes of the 2 highest scores
print(f"\nQuestion: {question}")
for i in best:
    print(f"\n[{scores[i]:.3f}] {chunks[i].source} | {chunks[i].location}")
    print(chunks[i].text[:300])
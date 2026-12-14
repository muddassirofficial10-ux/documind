import sys
from documind.loaders import load_file
from documind.chunking import make_chunks

segments = load_file(sys.argv[1])
chunks = make_chunks(segments)
print(f"{len(segments)} segments -> {len(chunks)} chunks")
for c in chunks[:3]:
    print(f"\n--- chunk {c.id} | {c.source} | {c.location} | {len(c.text)} chars ---")
    print(c.text)
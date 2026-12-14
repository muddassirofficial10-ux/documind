"""Store chunk vectors in FAISS and save them to disk."""
import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from documind.chunking import Chunk


class VectorStore:
    def __init__(self, folder, dim: int = 768):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path = self.folder / "index.faiss"
        self.chunks_path = self.folder / "chunks.json"

        if self.index_path.exists() and self.chunks_path.exists():
            # Load what was saved before: no need to embed again.
            self.index = faiss.read_index(str(self.index_path))
            data = json.loads(self.chunks_path.read_text(encoding="utf-8"))
            self.chunks = [Chunk(**c) for c in data]
        else:
            self.index = faiss.IndexFlatIP(dim)  # exact search, inner product = cosine (normalised vectors)
            self.chunks = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.index.add(vectors.astype("float32"))  # FAISS position i  <->  self.chunks[i]
        self.chunks.extend(chunks)
        self.save()

    def search(self, query_vector: np.ndarray, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(query_vector.reshape(1, -1).astype("float32"), k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        self.chunks_path.write_text(json.dumps([asdict(c) for c in self.chunks], indent=1),
                                    encoding="utf-8")       
    def remove_source(self, source: str) -> int:
        """Delete every chunk of one document and rebuild the index without them."""
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        removed = len(self.chunks) - len(keep)
        if removed == 0:
            return 0
        new_index = faiss.IndexFlatIP(self.index.d)
        if keep:
            # reconstruct(i) gives back the stored vector, so we don't need to embed again
            new_index.add(np.vstack([self.index.reconstruct(i) for i in keep]))
        self.chunks = [Chunk(new_id, c.text, c.source, c.location)
                       for new_id, c in enumerate([self.chunks[i] for i in keep])]
        self.index = new_index
        self.save()
        return removed
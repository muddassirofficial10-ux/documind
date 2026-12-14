from documind.chunking import Chunk
from documind.vectorstore import VectorStore


def make_store(folder, embedder):
    store = VectorStore(folder)
    chunks = [Chunk(0, "reset your password in active directory", "a.txt", "page 1"),
              Chunk(1, "invoices are paid within thirty days", "b.txt", "page 1")]
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    return store


def test_search_finds_most_similar_chunk(tmp_path, embedder):
    store = make_store(tmp_path, embedder)
    best, score = store.search(embedder.embed_query("how to reset password"), k=1)[0]
    assert best.source == "a.txt"
    assert score > 0.3


def test_store_is_saved_and_reloaded_from_disk(tmp_path, embedder):
    make_store(tmp_path, embedder)
    reloaded = VectorStore(tmp_path)
    assert reloaded.index.ntotal == 2
    assert reloaded.sources() == ["a.txt", "b.txt"]


def test_remove_source(tmp_path, embedder):
    store = make_store(tmp_path, embedder)
    assert store.remove_source("a.txt") == 1
    assert store.sources() == ["b.txt"]
    assert store.index.ntotal == 1
    assert store.chunks[0].id == 0  # renumbered
    assert store.remove_source("missing.txt") == 0


def test_empty_store_returns_nothing(tmp_path, embedder):
    assert VectorStore(tmp_path).search(embedder.embed_query("anything")) == []
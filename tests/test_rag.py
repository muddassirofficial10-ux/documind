from documind.chunking import Chunk
from documind.rag import NOT_FOUND, answer_question
from documind.vectorstore import VectorStore


def store_with_one_doc(folder, embedder):
    store = VectorStore(folder)
    chunk = Chunk(0, "DocuMind supports PDF Word and text files", "guide.txt", "full text")
    store.add([chunk], embedder.embed_documents([chunk.text]))
    return store


def test_answer_comes_with_numbered_sources(tmp_path, embedder, llm):
    store = store_with_one_doc(tmp_path, embedder)
    answer = answer_question("Which files does DocuMind support", store, embedder, llm,
                             min_score=0.1)
    assert answer.text == "Fake answer [1]"
    assert answer.sources[0]["source"] == "guide.txt"
    assert "[1] (guide.txt, full text)" in llm.calls[0]  # the LLM saw the numbered context


def test_unrelated_question_never_reaches_the_llm(tmp_path, embedder, llm):
    store = store_with_one_doc(tmp_path, embedder)
    answer = answer_question("zebra xylophone", store, embedder, llm)
    assert answer.text == NOT_FOUND
    assert answer.sources == []
    assert llm.calls == []  # guard stopped it: no cost, no hallucination
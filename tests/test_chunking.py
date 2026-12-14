from documind.chunking import make_chunks
from documind.loaders import Segment


def test_long_text_is_split_and_keeps_location():
    text = " ".join(f"Sentence number {i} about IT support." for i in range(200))
    chunks = make_chunks([Segment(text, "guide.pdf", "page 7")], start_id=10)
    assert len(chunks) > 1
    assert all(len(c.text) <= 800 for c in chunks)
    assert all(c.source == "guide.pdf" and c.location == "page 7" for c in chunks)
    assert [c.id for c in chunks] == list(range(10, 10 + len(chunks)))


def test_short_text_stays_one_chunk():
    chunks = make_chunks([Segment("Short note.", "a.txt", "full text")])
    assert len(chunks) == 1
    assert chunks[0].text == "Short note."
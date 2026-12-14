import docx
import pytest

from documind.loaders import load_file


def test_text_file(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Hello DocuMind", encoding="utf-8")
    [segment] = load_file(path)
    assert segment.text == "Hello DocuMind"
    assert segment.source == "notes.txt"
    assert segment.location == "full text"


def test_empty_text_file_gives_nothing(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   ", encoding="utf-8")
    assert load_file(path) == []


def test_word_file(tmp_path):
    document = docx.Document()
    document.add_paragraph("First paragraph")
    document.add_paragraph("Second paragraph")
    path = tmp_path / "report.docx"
    document.save(path)
    [segment] = load_file(path)
    assert "Second paragraph" in segment.text
    assert segment.location == "section 1"


def test_unsupported_type_raises_error(tmp_path):
    with pytest.raises(ValueError):
        load_file(tmp_path / "photo.jpg")
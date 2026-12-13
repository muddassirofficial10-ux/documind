"""Read documents and turn them into text segments that remember where they came from."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
import docx


@dataclass
class Segment:
    text: str        # the extracted words
    source: str      # file name (later also a video name or YouTube link)
    location: str    # where in the source: "page 3" (later a timestamp like "12:35")


def load_pdf(path: Path) -> list[Segment]:
    reader = PdfReader(path)
    segments = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:  # skip empty pages
            segments.append(Segment(text, path.name, f"page {number}"))
    return segments


def load_docx(path: Path) -> list[Segment]:
    document = docx.Document(path)
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    # Word files have no fixed pages, so every 20 paragraphs become one "section".
    segments = []
    for i in range(0, len(paragraphs), 20):
        block = "\n".join(paragraphs[i:i + 20])
        segments.append(Segment(block, path.name, f"section {i // 20 + 1}"))
    return segments


def load_text(path: Path) -> list[Segment]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [Segment(text, path.name, "full text")] if text else []


# File type -> the function that reads it. Version 2 adds ".mp4", ".mp3" and so on here.
LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
}


def load_file(path) -> list[Segment]:
    path = Path(path)
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return loader(path)
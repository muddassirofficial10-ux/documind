"""Split segments into small overlapping chunks for search."""
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from documind.loaders import Segment


@dataclass
class Chunk:
    id: int          # unique number for this chunk
    text: str        # the chunk's words
    source: str      # file name it came from
    location: str    # page / section (later: video timestamp)


splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,      # max characters per chunk
    chunk_overlap=150,   # characters repeated between neighbouring chunks
    separators=["\n\n", "\n", ". ", " ", ""],  # try to split at paragraphs, then lines, then sentences
)


def make_chunks(segments: list[Segment], start_id: int = 0) -> list[Chunk]:
    chunks = []
    for seg in segments:
        # Split each page separately, so every chunk keeps its correct page number.
        for piece in splitter.split_text(seg.text):
            chunks.append(Chunk(start_id + len(chunks), piece, seg.source, seg.location))
    return chunks
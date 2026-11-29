"""Step 1: Load documents and split them into chunks.

Chunking is the same as in the first (simple RAG) approach: fixed-size
character chunks with overlap. Each chunk tries to end at a sentence or word
boundary so that sentences are not cut in the middle.
"""

from dataclasses import dataclass, asdict
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    id: int
    text: str
    source: str  # file the chunk came from

    def to_dict(self):
        return asdict(self)


def load_documents(data_dir: Path) -> list[tuple[str, str]]:
    """Read every .txt / .md / .pdf file in the folder -> [(filename, text)]."""
    docs = []
    for path in sorted(data_dir.rglob("*")):
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            reader = PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            continue
        if text.strip():
            docs.append((path.name, text))
    return docs


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into ~chunk_size character pieces with the given overlap."""
    text = " ".join(text.split())  # collapse extra whitespace / newlines
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # try to end the chunk at a sentence boundary, else a word boundary
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
            if cut < chunk_size * 0.5:
                cut = window.rfind(" ")
            if cut > 0:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_documents(docs, chunk_size: int, overlap: int) -> list[Chunk]:
    chunks = []
    for source, text in docs:
        for piece in split_text(text, chunk_size, overlap):
            chunks.append(Chunk(id=len(chunks), text=piece, source=source))
    return chunks

"""ingest.py - extract text from a PDF, normalize it, and split it into chunks."""
import unicodedata
from pathlib import Path

from pypdf import PdfReader

PDF_PATH = Path("data") / "test.pdf"

CHUNK_SIZE = 500      # max characters per chunk
CHUNK_OVERLAP = 100   # characters shared between neighbor chunks
SEPARATORS = ["\n", ". ", "؟", "!", "؛", " "]  # preferred cut points


def normalize_text(text: str) -> str:
    """NFKC converts Arabic Presentation Forms (returned by some PDFs) to normal letters."""
    return unicodedata.normalize("NFKC", text).strip()


def extract_pages(pdf_path: Path) -> list[dict]:
    """Return one dict per page: {"page": 1-based number, "text": normalized text}."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        pages.append({"page": i, "text": normalize_text(raw)})
    return pages


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Sliding window over characters; cut at a natural boundary when possible."""
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # look for a separator in the second half of the window
            cut = -1
            for sep in SEPARATORS:
                pos = text.rfind(sep, start + size // 2, end)
                if pos != -1:
                    cut = pos + len(sep)
                    break
            if cut != -1:
                end = cut
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        # never start the next chunk in the middle of a word:
        # if we landed inside a word, jump forward to the next space
        if not text[next_start - 1].isspace():
            space = text.find(" ", next_start, end)
            if space != -1:
                next_start = space + 1
        start = next_start
    return chunks


def build_chunks(pages: list[dict], source: str) -> list[dict]:
    """Chunk each page separately so every chunk keeps its page number."""
    result = []
    for p in pages:
        for i, chunk in enumerate(split_text(p["text"]), start=1):
            result.append({
                "id": f"{source}-p{p['page']}-c{i}",
                "text": chunk,
                "page": p["page"],
                "source": source,
            })
    return result
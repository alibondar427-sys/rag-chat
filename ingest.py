"""ingest.py - extract text from a PDF, clean it, split it into chunks, and index it in Chroma."""
from pathlib import Path

import chromadb
import pymupdf  # PyMuPDF
from sentence_transformers import SentenceTransformer

from textclean import clean_text

PDF_PATH = Path("data") / "test.pdf"

CHUNK_SIZE = 500      # max characters per chunk
CHUNK_OVERLAP = 100   # characters shared between neighbor chunks
SEPARATORS = ["\n", ". ", "؟", "!", "؛", " "]  # preferred cut points

EMBED_MODEL = "intfloat/multilingual-e5-small"
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "docs"

_model = None  # loaded lazily so importing this file stays fast


def normalize_text(text: str) -> str:
    """clean_text applies NFKC plus targeted fixes for broken Persian ligatures."""
    return clean_text(text).strip()


def table_sentences(page) -> str:
    """Turn each table row into a self-contained sentence (tab name + its columns)."""
    lines = []
    for table in page.find_tables().tables:
        for row in table.extract()[1:]:  # skip header row
            if not row or len(row) < 3:
                continue
            cols = " ".join((row[1] or "").split())
            name = " ".join((row[2] or "").split())
            if cols and name:
                lines.append(f"تب {name} ستون‌های {cols} را دارد.")
    return "\n".join(lines)


def extract_pages(pdf_path: Path) -> list[dict]:
    """Return one dict per page: {"page": 1-based number, "text": cleaned text}."""
    pages = []
    with pymupdf.open(str(pdf_path)) as doc:
        for i, page in enumerate(doc, start=1):
            raw = page.get_text() or ""
            text = normalize_text(raw)
            extra = table_sentences(page)
            if extra:
                text += "\n" + extra
            pages.append({"page": i, "text": text})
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
        # never start the next chunk in the middle of a word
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


def get_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed_passages(texts: list[str]) -> list[list[float]]:
    """E5 models need the 'passage: ' prefix for documents."""
    prefixed = ["passage: " + t for t in texts]
    vectors = get_model().encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    """E5 models need the 'query: ' prefix for questions."""
    vectors = get_model().encode(["query: " + text], normalize_embeddings=True)
    return vectors.tolist()[0]


def get_collection():
    """Open (or create) the persistent Chroma collection on disk."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def index_chunks(chunks: list[dict]) -> int:
    """Rebuild the collection from scratch, then store the chunks.
    Returns total records in the collection."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(COLLECTION_NAME)  # drop chunks of the old document
    except Exception:
        pass  # collection did not exist yet
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    texts = [c["text"] for c in chunks]
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=embed_passages(texts),
        metadatas=[{"page": c["page"], "source": c["source"]} for c in chunks],
    )
    return collection.count()
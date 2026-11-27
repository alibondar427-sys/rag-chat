"""RAG core: question -> retrieve chunks from Chroma -> ask the LLM -> answer + sources."""
import re

EMBED_MODEL = "intfloat/multilingual-e5-small"   # same model used when indexing
COLLECTION = "docs"
TOP_K = 4
# Provisional: in our first test, answerable questions had distance 0.25-0.27 and an
# Tuned with the 30-question golden set (0.35 rejected 2 answerable questions; 0.40 gave 22/22 retrieval hits and 8/8 correct refusals).
MAX_DISTANCE = 0.36
NOT_FOUND = "این موضوع را در اسناد پیدا نکردم."

SYSTEM_PROMPT = (
    "تو دستیار پاسخ به سؤال درباره اسناد هستی. "
    "فقط از بخش‌های شماره‌دار داده‌شده برای پاسخ استفاده کن و چیزی از خودت اضافه نکن. "
    f"اگر پاسخ در بخش‌ها نیست، دقیقاً همین جمله را بنویس: {NOT_FOUND} "
    "پاسخ را کوتاه و به فارسی بنویس و بعد از هر ادعا شماره بخش مرتبط را مثل [1] یا [2] بگذار."
)

_state = {}


def _load():
    """Load the embedding model and the Chroma collection once."""
    if not _state:
        import chromadb
        from sentence_transformers import SentenceTransformer

        _state["model"] = SentenceTransformer(EMBED_MODEL)
        client = chromadb.PersistentClient(path="chroma_db")
        _state["col"] = client.get_collection(COLLECTION)
    return _state["model"], _state["col"]


def retrieve(question, k=TOP_K):
    """Return the k most similar chunks as dicts (text, source, page, distance)."""
    model, col = _load()
    vec = model.encode([f"query: {question}"], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=vec, n_results=k,
                    include=["documents", "metadatas", "distances"])
    return [
        {"text": d, "source": m["source"], "page": m["page"], "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def build_prompt(question, chunks):
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] (فایل: {c['source']}، صفحه {c['page']})\n{c['text']}")
    context = "\n\n".join(parts)
    return f"بخش‌های سند:\n{context}\n\nسؤال: {question}\nپاسخ:"


def cited_indexes(answer, n_chunks):
    """Numbers like [1] found in the answer, limited to valid chunk numbers."""
    found = {int(x) for x in re.findall(r"\[(\d+)\]", answer)}
    return sorted(i for i in found if 1 <= i <= n_chunks)


def answer_question(question, generate):
    chunks = retrieve(question)
    best = chunks[0]["distance"] if chunks else None
    if not chunks or best > MAX_DISTANCE:
        return {"answer": NOT_FOUND, "sources": [], "best_distance": best, "llm_called": False}

    answer = generate(build_prompt(question, chunks), system=SYSTEM_PROMPT)
    used = cited_indexes(answer, len(chunks)) or list(range(1, len(chunks) + 1))
    sources = [
        {"source": chunks[i - 1]["source"], "page": chunks[i - 1]["page"]} for i in used
    ]
    return {"answer": answer, "sources": sources, "best_distance": best, "llm_called": True}
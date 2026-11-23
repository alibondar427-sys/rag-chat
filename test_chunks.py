from ingest import PDF_PATH, extract_pages, build_chunks

pages = extract_pages(PDF_PATH)
chunks = build_chunks(pages, PDF_PATH.name)
print("pages:", len(pages), "chunks:", len(chunks))
print("lengths:", [len(c["text"]) for c in chunks])

with open("data/chunks_debug.txt", "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(f"[{c['id']}] page={c['page']}\n{c['text']}\n\n")
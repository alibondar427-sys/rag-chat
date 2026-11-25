from ingest import PDF_PATH, extract_pages, build_chunks, index_chunks

pages = extract_pages(PDF_PATH)
chunks = build_chunks(pages, PDF_PATH.name)
total = index_chunks(chunks)
print("chunks indexed:", total)
import sys
from pypdf import PdfReader

reader = PdfReader(sys.argv[1])
print("pages:", len(reader.pages))
for i, page in enumerate(reader.pages[:3], start=1):
    text = page.extract_text() or ""
    print(f"--- page {i} ({len(text)} chars) ---")
    print(text[:500])
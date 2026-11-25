
import os
import time

from dotenv import load_dotenv
from google import genai

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
if not key:
    raise SystemExit("GEMINI_API_KEY not found in .env")
client = genai.Client(api_key=key)

PROMPT = (
    "فقط از متن زیر برای پاسخ استفاده کن.\n"
    "متن: هر دعوت موفق بیست امتیاز برای دعوت‌کننده دارد.\n"
    "سؤال: هر دعوت موفق چند امتیاز دارد؟"
)
CANDIDATES = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"]

out = []
for name in CANDIDATES:
    start = time.time()
    try:
        resp = client.models.generate_content(model=name, contents=PROMPT)
        text = resp.text or ""
        found = "بیست" in text
        print(f"{name}: OK | {time.time() - start:.1f}s | answer_correct: {found}")
        out.append(f"=== {name}\n{text}\n")
    except Exception as e:
        print(name, "FAILED |", repr(e)[:200])

os.makedirs("data", exist_ok=True)
with open("data/gemini_answer.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("Answers saved to data/gemini_answer.txt")
"""Usage: python ask.py "your question"   (without a question it runs 4 sample questions)."""
import sys

from llm import generate, model_name
from rag import answer_question

SAMPLES = [
    "هر دعوت موفق چند امتیاز دارد؟",
    "اگر عضو کانال نباشم چه می‌شود؟",
    "کد رفرال خودم را از کجا پیدا کنم؟",
    "قیمت بیت‌کوین امروز چقدر است؟",
]

questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else SAMPLES
print("model:", model_name())
lines = []
for q in questions:
    r = answer_question(q, generate)
    pages = sorted({s["page"] for s in r["sources"]})
    print(f"best distance: {r['best_distance']:.3f} | llm_called: {r['llm_called']} | pages: {pages}")
    lines.append(f"سؤال: {q}\nپاسخ: {r['answer']}\nمنابع: {r['sources']}\n")

with open("data/last_answer.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Full answers saved to data/last_answer.txt (open it in VS Code)")
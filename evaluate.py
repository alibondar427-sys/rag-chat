"""Run the golden set against the /ask API and report metrics."""
import json
import time
import unicodedata

import requests

API = "http://127.0.0.1:8000/ask"


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    s = s.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789"))
    return " ".join(s.split())


def call(q):
    for attempt in range(2):  # one retry (Gemini may return 503)
        try:
            r = requests.post(API, json={"question": q}, timeout=90)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            err = str(e)
            time.sleep(5)
    return {"error": err}


import sys
EVAL_FILE = sys.argv[1] if len(sys.argv) > 1 else "eval_set.json"
items = json.load(open(EVAL_FILE, encoding="utf-8"))
rows = []
for it in items:
    t = time.perf_counter()
    d = call(it["question"])
    ms = int((time.perf_counter() - t) * 1000)
    row = {"question": it["question"], "answerable": it["answerable"], "latency_ms": ms}
    if "error" in d:
        row["error"] = d["error"]
    else:
        ans = d["answer"]
        row["answer"] = ans
        row["llm_called"] = d["llm_called"]
        row["distance"] = round(d["best_distance"], 3)
        row["refused"] = "پیدا نکردم" in ans
        row["pages"] = sorted({s["page"] for s in d["sources"]})
        if it["answerable"]:
            row["retrieval_hit"] = any(p in it["pages"] for p in row["pages"])
            row["answer_ok"] = (not row["refused"]) and norm(it["expected"]) in norm(ans)
        else:
            row["correct_refusal"] = row["refused"]
    rows.append(row)
    print(len(rows), "/", len(items), "done")
    time.sleep(3)  # be gentle with the free API quota

ok = [r for r in rows if "error" not in r]
ans_rows = [r for r in ok if r["answerable"]]
un_rows = [r for r in ok if not r["answerable"]]

lines = [
    f"errors: {len(rows) - len(ok)}",
    f"answerable: retrieval hit {sum(r['retrieval_hit'] for r in ans_rows)}/{len(ans_rows)}",
    f"answerable: answer ok {sum(r['answer_ok'] for r in ans_rows)}/{len(ans_rows)}",
    f"unanswerable: correct refusal {sum(r['correct_refusal'] for r in un_rows)}/{len(un_rows)}",
    f"unanswerable: stopped by threshold {sum(not r['llm_called'] for r in un_rows)}/{len(un_rows)}",
    f"avg latency (llm called): {int(sum(r['latency_ms'] for r in ok if r['llm_called']) / max(1, sum(r['llm_called'] for r in ok)))} ms",
    "",
    "--- failures ---",
]
for r in ok:
    bad = (r["answerable"] and not (r["retrieval_hit"] and r["answer_ok"])) or (
        not r["answerable"] and not r["correct_refusal"]
    )
    if bad:
        lines.append(f"Q: {r['question']}\nA: {r['answer']}\npages={r['pages']} dist={r['distance']}\n")

json.dump(rows, open("eval_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
open("eval_report.txt", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines[:6]))
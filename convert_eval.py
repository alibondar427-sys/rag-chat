"""convert_eval.py - convert eval_new.json to the format evaluate.py expects.
Writes eval_set.json (tuning set) and eval_heldout.json (final test only)."""
import json

items = json.load(open("eval_new.json", encoding="utf-8"))
tune, heldout = [], []
for it in items:
    row = {
        "question": it["q"],
        "answerable": it["expected"] is not None,
        "pages": it["pages"],
    }
    if it["expected"] is not None:
        row["expected"] = it["expected"]
    (heldout if it.get("heldout") else tune).append(row)

json.dump(tune, open("eval_set.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(heldout, open("eval_heldout.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("tuning:", len(tune), "heldout:", len(heldout))
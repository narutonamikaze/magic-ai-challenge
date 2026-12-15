import json
from pathlib import Path

from bot import compose


base = Path("dataset") / "expanded"
pair_file = base / "test_pairs.json"
pairs = json.loads(pair_file.read_text(encoding="utf-8"))["pairs"]
rows = []

for pair in pairs:
    trigger = json.loads((base / "triggers" / f"{pair['trigger_id']}.json").read_text(encoding="utf-8"))
    merchant = json.loads((base / "merchants" / f"{pair['merchant_id']}.json").read_text(encoding="utf-8"))
    category_file = base / "categories" / f"{merchant['category_slug']}.json"
    category = json.loads(category_file.read_text(encoding="utf-8"))
    customer = None
    if pair.get("customer_id"):
        customer_file = base / "customers" / f"{pair['customer_id']}.json"
        if customer_file.exists():
            customer = json.loads(customer_file.read_text(encoding="utf-8"))
    result = compose(category, merchant, trigger, customer)
    rows.append({
        "test_id": pair["test_id"],
        "body": result["body"],
        "cta": result["cta"],
        "send_as": result["send_as"],
        "suppression_key": result["suppression_key"],
        "rationale": result["rationale"],
    })

submission = Path("submission.jsonl")
submission.write_text(
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    encoding="utf-8",
)
print(f"Wrote {len(rows)} submissions to {submission}")

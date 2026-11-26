"""Record qualitative human review of train-only band plots."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REVIEW_DIR = ROOT / "exp_env/out/confirm_20261126/band_review"
NOTE = (
    "Visual review of training-only median/P10-P90 PSD plots: IR, OR, and B show broad elevated "
    "energy/resonance within the fixed 2300-3800 Hz band for every shown split; no consistent "
    "class-level resonance shift outside the band is apparent. This is qualitative and does not "
    "establish optimality or cover every individual peak. Band remains fixed by protocol."
)

rows = []
for path in sorted(REVIEW_DIR.rglob("*.json")):
    if path.name == "review_summary.json":
        continue
    item = json.loads(path.read_text(encoding="utf-8"))
    item["review_status"] = "reviewed_train_only"
    item["reviewer"] = "Codex independent visual review"
    item["review_date"] = "2026-11-26"
    item["qualitative_note"] = NOTE
    path.write_text(json.dumps(item, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows.append({"protocol": item["protocol"], "heldout_group": item["heldout_group"],
                 "n_train_files": len(item["train_file_ids"]),
                 "n_test_files": len(item["test_file_ids"]),
                 "fixed_band_hz": "2300-3800", "review_status": item["review_status"],
                 "qualitative_note": NOTE})
pd.DataFrame(rows).to_csv(REVIEW_DIR / "review_summary.csv", index=False)
print(f"reviewed={len(rows)}; lolo={sum(x['protocol']=='lolo' for x in rows)}; lodo={sum(x['protocol']=='lodo' for x in rows)}")
print(NOTE)

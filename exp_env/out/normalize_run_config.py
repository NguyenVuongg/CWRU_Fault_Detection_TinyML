"""Create a repo-relative copy of the legacy run_config without modifying it."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/run_config.json"
DEST = Path(__file__).with_name("run_config.relative.json")
TABLE_PATHS = {
    "hybrid": "notebooks/giai_doan_1_tien_xu_ly/outputs/tables/features_mlp_hybrid.parquet",
    "hilbert_offline": "notebooks/giai_doan_1_tien_xu_ly/outputs/tables/features_mlp_hilbert.parquet",
    "hilbert_block": "notebooks/giai_doan_1_tien_xu_ly/outputs/tables/features_mlp_hilbert_block.parquet",
}

raw = SOURCE.read_bytes()
config = json.loads(raw.decode("utf-8-sig"))
config["source_config_sha256"] = hashlib.sha256(raw).hexdigest()
for method, relpath in TABLE_PATHS.items():
    if method in config.get("tables", {}):
        config["tables"][method]["path"] = relpath
        config["tables"][method]["sha256"] = hashlib.sha256((ROOT / relpath).read_bytes()).hexdigest()
DEST.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"source={SOURCE.relative_to(ROOT)}")
print(f"source_sha256={config['source_config_sha256']}")
print(f"wrote={DEST.relative_to(ROOT)}")
for method, entry in config.get("tables", {}).items():
    print(method, entry["path"], "exists=", (ROOT / entry["path"]).is_file())

from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent.parent

data_path = (
    ROOT / "data" /
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()

data_hash = calculate_sha256(data_path)

print("SHA-256:", data_hash)

metadata = {
    "dataset_name": "Telco Customer Churn",
    "dataset_version": "1.0",
    "source": "Kaggle",
    "filename": data_path.name,
    "sha256": data_hash
}

report_path = ROOT / "reports" / "data_version.json"

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=4)
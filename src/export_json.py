
from pathlib import Path
import pandas as pd
import json

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = BASE_DIR / "outputs" / "cleaned"
JSON_DIR = BASE_DIR / "outputs" / "json"

JSON_DIR.mkdir(parents=True, exist_ok=True)

for csv_file in CSV_DIR.glob("*.csv"):
    if csv_file.name == "export_manifest.csv":
        continue

    df = pd.read_csv(csv_file, dtype=str, encoding="utf-8-sig").fillna("")

    records = df.to_dict(orient="records")

    json_file = JSON_DIR / f"{csv_file.stem}.json"

    with json_file.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"Exported: {json_file.name} ({len(records)} records)")

print("\nJSON EXPORT COMPLETED!")

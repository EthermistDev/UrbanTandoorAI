
from pathlib import Path
import json
import os

from dotenv import load_dotenv
from pymongo import MongoClient, ReplaceOne

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

client = MongoClient(
    os.getenv("MONGODB_URI"),
    serverSelectionTimeoutMS=15000
)

db = client[os.getenv("MONGODB_DATABASE")]

JSON_DIR = BASE_DIR / "outputs" / "json"

try:
    client.admin.command("ping")
    print("MongoDB connected!")

    total = 0

    for file in sorted(JSON_DIR.glob("*.json")):
        with file.open("r", encoding="utf-8") as f:
            records = json.load(f)

        collection = db[file.stem]

        operations = []

        for index, record in enumerate(records):
            document = {
                **record,
                "_source_file": file.name,
                "_source_row": index
            }

            operations.append(
                ReplaceOne(
                    {"_id": f"{file.stem}_{index}"},
                    {"_id": f"{file.stem}_{index}", **document},
                    upsert=True
                )
            )

        if operations:
            collection.bulk_write(operations, ordered=False)

        # Remove obsolete imported rows if the JSON file was updated.
        collection.delete_many({
            "_source_file": file.name,
            "_source_row": {"$gte": len(records)}
        })

        print(f"{file.stem}: {len(records)} records imported")
        total += len(records)

    print(f"\nIMPORT COMPLETE: {total} records across {len(list(JSON_DIR.glob('*.json')))} collections")

finally:
    client.close()

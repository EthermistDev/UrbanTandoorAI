
from pathlib import Path
import sys
import json

from dotenv import load_dotenv
from pymongo import MongoClient, ReplaceOne
from sqlalchemy import text

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

load_dotenv(BASE_DIR / ".env")

from db_connection import engine
import os


def normalize(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


client = MongoClient(
    os.getenv("MONGODB_URI"),
    serverSelectionTimeoutMS=15000
)

try:
    client.admin.command("ping")
    db = client[os.getenv("MONGODB_DATABASE")]
    collection = db["document_embeddings"]

    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT document_id, source_file, record_key,
                   content, metadata, embedding,
                   model_name, updated_at
            FROM document_embeddings
        """)).mappings().all()

    operations = []

    for row in rows:
        doc = dict(row)

        document_id = str(doc["document_id"])

        doc["document_id"] = document_id
        doc["metadata"] = normalize(doc["metadata"])
        doc["embedding"] = normalize(doc["embedding"])

        operations.append(
            ReplaceOne(
                {"_id": document_id},
                {"_id": document_id, **doc},
                upsert=True
            )
        )

    if operations:
        collection.bulk_write(operations, ordered=False)

    print("Embedding migration successful!")
    print("PostgreSQL records:", len(rows))
    print("MongoDB records:", collection.count_documents({}))

finally:
    client.close()

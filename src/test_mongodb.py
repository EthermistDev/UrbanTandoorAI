
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient
import os

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

uri = os.getenv("MONGODB_URI")
database = os.getenv("MONGODB_DATABASE")

if not uri or not database:
    raise ValueError("MongoDB settings missing from .env")

client = MongoClient(uri, serverSelectionTimeoutMS=10000)

try:
    client.admin.command("ping")
    print("MongoDB connected successfully!")
    print("Database:", database)
except Exception as e:
    print("MongoDB connection failed:", e)
finally:
    client.close()

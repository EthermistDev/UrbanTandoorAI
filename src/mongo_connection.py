
from pathlib import Path
import os

from dotenv import load_dotenv
from pymongo import MongoClient

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE")

if not MONGODB_URI or not MONGODB_DATABASE:
    raise ValueError("MongoDB configuration missing in .env")

client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=15000)
db = client[MONGODB_DATABASE]

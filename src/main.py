
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .mongo_connection import db
from .chatbot import answer_question

app = FastAPI(
    title="Urban Tandoor AI API",
    description="Restaurant datasets CRUD API and AI chatbot",
    version="1.0.0"
)


def get_collection(dataset):
    allowed = [
        name for name in db.list_collection_names()
        if name != "document_embeddings"
        and not name.startswith("system.")
    ]

    if dataset not in allowed:
        raise HTTPException(404, "Dataset not found")

    return db[dataset]


def clean_document(document):
    document["_id"] = str(document["_id"])
    return document


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


@app.get("/")
def home():
    return {
        "project": "Urban Tandoor AI",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/datasets")
def list_datasets():
    return {
        "datasets": [
            name for name in db.list_collection_names()
            if name != "document_embeddings"
            and not name.startswith("system.")
        ]
    }


@app.get("/datasets/{dataset}")
def get_records(
    dataset: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500)
):
    collection = get_collection(dataset)

    records = [
        clean_document(doc)
        for doc in collection.find().skip(skip).limit(limit)
    ]

    return {
        "dataset": dataset,
        "total": collection.count_documents({}),
        "records": records
    }


@app.get("/datasets/{dataset}/{record_id}")
def get_record(dataset: str, record_id: str):
    collection = get_collection(dataset)
    document = collection.find_one({"_id": record_id})

    if not document:
        raise HTTPException(404, "Record not found")

    return clean_document(document)


@app.post("/datasets/{dataset}", status_code=201)
def create_record(dataset: str, document: dict[str, Any]):
    collection = get_collection(dataset)

    document = dict(document)
    document["_id"] = str(uuid4())

    collection.insert_one(document)

    return {
        "message": "Record created",
        "record": clean_document(document)
    }


@app.put("/datasets/{dataset}/{record_id}")
def update_record(
    dataset: str,
    record_id: str,
    updates: dict[str, Any]
):
    collection = get_collection(dataset)

    updates.pop("_id", None)

    if not updates:
        raise HTTPException(400, "No update fields provided")

    result = collection.update_one(
        {"_id": record_id},
        {"$set": updates}
    )

    if result.matched_count == 0:
        raise HTTPException(404, "Record not found")

    updated = collection.find_one({"_id": record_id})

    return {
        "message": "Record updated",
        "record": clean_document(updated)
    }


@app.delete("/datasets/{dataset}/{record_id}")
def delete_record(dataset: str, record_id: str):
    collection = get_collection(dataset)

    result = collection.delete_one({"_id": record_id})

    if result.deleted_count == 0:
        raise HTTPException(404, "Record not found")

    return {"message": "Record deleted", "id": record_id}


@app.post("/chat")
def restaurant_chat(request: ChatRequest):
    try:
        return answer_question(request.question)
    except ValueError as error:
        raise HTTPException(503, str(error))
    except Exception as error:
        raise HTTPException(502, f"Chatbot error: {str(error)}")

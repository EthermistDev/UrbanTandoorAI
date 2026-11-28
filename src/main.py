
import logging
from typing import Any, Optional
from uuid import uuid4, UUID
from .chatbot import answer_question

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .mongo_connection import db
from .chatbot import answer_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Urban Tandoor AI API",
    description="Restaurant CRUD API and AI Chatbot",
    version="2.1.0"
)


# ==========================================
# DATABASE HELPERS
# ==========================================

def get_collection(dataset: str):

    try:
        allowed = [
            name for name in db.list_collection_names()
            if name != "document_embeddings"
            and not name.startswith("system.")
        ]

        if dataset not in allowed:
            raise HTTPException(404, "Dataset not found")

        return db[dataset]

    except HTTPException:
        raise

    except Exception:
        logger.exception("Database collection error")
        raise HTTPException(503, "Database unavailable")


def clean_document(document):

    if document is None:
        return None

    document["_id"] = str(document["_id"])
    return document


# ==========================================
# REQUEST MODELS
# ==========================================

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=2,
        max_length=1000
    )

    session_id: Optional[str] = Field(
        default=None,
        max_length=100
    )


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "project": "Urban Tandoor AI",
        "status": "running",
        "version": "2.1.0",
        "docs": "/docs"
    }


# ==========================================
# DATASETS
# ==========================================

@app.get("/datasets")
def list_datasets():

    try:
        return {
            "datasets": [
                name for name in db.list_collection_names()
                if name != "document_embeddings"
                and not name.startswith("system.")
            ]
        }

    except Exception:
        logger.exception("Dataset listing failed")
        raise HTTPException(503, "Database unavailable")


@app.get("/datasets/{dataset}")
def get_records(
    dataset: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500)
):

    collection = get_collection(dataset)

    try:
        records = [
            clean_document(doc)
            for doc in collection.find()
            .skip(skip)
            .limit(limit)
        ]

        return {
            "dataset": dataset,
            "total": collection.count_documents({}),
            "records": records
        }

    except Exception:
        logger.exception("Record retrieval failed")
        raise HTTPException(503, "Database query failed")


@app.get("/datasets/{dataset}/{record_id}")
def get_record(dataset: str, record_id: str):

    collection = get_collection(dataset)

    try:
        document = collection.find_one({"_id": record_id})

        if not document:
            raise HTTPException(404, "Record not found")

        return clean_document(document)

    except HTTPException:
        raise

    except Exception:
        logger.exception("Record retrieval failed")
        raise HTTPException(503, "Database query failed")


@app.post("/datasets/{dataset}", status_code=201)
def create_record(
    dataset: str,
    document: dict[str, Any]
):

    collection = get_collection(dataset)

    try:
        document = dict(document)
        document["_id"] = str(uuid4())

        collection.insert_one(document)

        return {
            "message": "Record created",
            "record": clean_document(document)
        }

    except Exception:
        logger.exception("Record creation failed")
        raise HTTPException(503, "Database insert failed")


@app.put("/datasets/{dataset}/{record_id}")
def update_record(
    dataset: str,
    record_id: str,
    updates: dict[str, Any]
):

    collection = get_collection(dataset)

    try:
        updates.pop("_id", None)

        if not updates:
            raise HTTPException(
                400,
                "No update fields provided"
            )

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

    except HTTPException:
        raise

    except Exception:
        logger.exception("Record update failed")
        raise HTTPException(503, "Database update failed")


@app.delete("/datasets/{dataset}/{record_id}")
def delete_record(dataset: str, record_id: str):

    collection = get_collection(dataset)

    try:
        result = collection.delete_one({"_id": record_id})

        if result.deleted_count == 0:
            raise HTTPException(404, "Record not found")

        return {
            "message": "Record deleted",
            "id": record_id
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception("Record deletion failed")
        raise HTTPException(503, "Database delete failed")


# ==========================================
# CHAT WITH SESSION MEMORY
# ==========================================

@app.post("/chat")
def restaurant_chat(request: ChatRequest):

    question = request.question.strip()

    if len(question) < 2:
        raise HTTPException(422, "Question is too short")

    session_id = (request.session_id or "").strip()

    if session_id:
        try:
            UUID(session_id)
        except ValueError:
            raise HTTPException(
                422,
                "Invalid session_id. Provide a valid UUID."
            )
    else:
        session_id = str(uuid4())

    try:
        result = answer_question(
            question=question,
            session_id=session_id
        )

        if isinstance(result, str):
            answer = result
            result = {
                "answer": answer,
                "category": "unknown",
                "sources": []
            }

        if not isinstance(result, dict):
            logger.error("Invalid chatbot result type: %s", type(result))
            raise HTTPException(
                502,
                "Chatbot returned an invalid response"
            )

        answer = result.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            answer = (
                "Sorry, I could not generate a response. "
                "Please try asking your question again."
            )

        return {
            "session_id": session_id,
            "answer": answer,
            "category": result.get("category") or "unknown",
            "sources": result.get("sources") or [],
            "latency_ms": result.get("latency_ms", 0)
        }

    except HTTPException:
        raise

    except ValueError as error:
        logger.exception("Chat configuration error")
        raise HTTPException(503, str(error))

    except Exception:
        logger.exception("Chatbot execution failed")
        raise HTTPException(
            502,
            "Chatbot service temporarily unavailable"
        )

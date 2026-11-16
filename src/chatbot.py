
import os
import re
import json

from groq import Groq
from .mongo_connection import db


STOP_WORDS = {
    "what", "which", "where", "when", "who", "how",
    "the", "is", "are", "was", "were", "do", "does",
    "can", "you", "me", "your", "our", "for", "and",
    "with", "from", "have", "has", "tell", "about",
    "please", "show", "give", "this", "that", "there",
    "restaurant", "urban", "tandoor", "menu", "items",
    "item", "price", "prices", "available", "list"
}


def get_menu_context():
    items = list(db["menu_menu_items"].find(
        {"Catalog_Status": "Active"},
        {"_id": 0}
    ))

    branches = list(db["menu_branch_menu"].find({}, {"_id": 0}))
    variants = list(db["menu_variants"].find({}, {"_id": 0}))
    categories = list(db["menu_categories"].find({}, {"_id": 0}))

    branch_map = {}
    for branch in branches:
        branch_map.setdefault(branch.get("Menu_ID"), []).append(branch)

    variant_map = {}
    for variant in variants:
        variant_map.setdefault(variant.get("Menu_ID"), []).append(variant)

    category_map = {
        category.get("Category_ID"): category.get("Category_Name")
        for category in categories
    }

    result = []

    for item in items:
        menu_id = item.get("Menu_ID")

        enabled_branches = [
            {
                "branch": branch.get("Branch_Name"),
                "price_pkr": branch.get("Price_PKR"),
                "enabled_for_order": branch.get("Enabled_For_Order"),
                "base_variant_orderable": branch.get("Base_Variant_Orderable"),
            }
            for branch in branch_map.get(menu_id, [])
        ]

        approved_variants = [
            {
                "name": variant.get("Variant_Name"),
                "price_pkr": variant.get("Price_PKR")
            }
            for variant in variant_map.get(menu_id, [])
            if str(variant.get("Approved_For_Orders", "")).lower() == "yes"
        ]

        result.append({
            "menu_id": menu_id,
            "name": item.get("Item_Name"),
            "category": category_map.get(
                item.get("Category_ID"),
                item.get("Category")
            ),
            "description": item.get("Description"),
            "base_price_pkr": item.get("Base_Price_PKR"),
            "currency": item.get("Currency"),
            "catalog_status": item.get("Catalog_Status"),
            "branches": enabled_branches,
            "approved_variants": approved_variants
        })

    return result


def find_relevant_data(question):
    terms = [
        word.lower()
        for word in re.findall(r"[a-zA-Z0-9]+", question)
        if len(word) > 2 and word.lower() not in STOP_WORDS
    ]

    if not terms:
        return []

    matches = []

    collections = [
        name for name in db.list_collection_names()
        if name != "document_embeddings"
        and not name.startswith("system.")
    ]

    for collection_name in collections:
        for doc in db[collection_name].find().limit(1500):
            searchable = json.dumps(doc, default=str).lower()

            score = sum(
                searchable.count(term)
                for term in terms
            )

            if score:
                doc.pop("_id", None)

                matches.append({
                    "dataset": collection_name,
                    "score": score,
                    "record": doc
                })

    matches.sort(key=lambda item: item["score"], reverse=True)

    return matches[:35]


def answer_question(question):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing from .env")

    menu_question = any(
        word in question.lower()
        for word in ["menu", "dish", "dishes", "food items", "menu items"]
    )

    price_question = any(
        word in question.lower()
        for word in ["price", "prices", "cost", "rate"]
    )

    if menu_question or price_question:
        relevant_data = get_menu_context()
        sources = [
            "menu_menu_items",
            "menu_branch_menu",
            "menu_variants",
            "menu_categories"
        ]
    else:
        relevant_data = find_relevant_data(question)
        sources = list(dict.fromkeys(
            item["dataset"] for item in relevant_data
        ))

    if not relevant_data:
        return {
            "answer": "I could not find matching information in the restaurant database.",
            "sources": []
        }

    context = json.dumps(
        relevant_data,
        ensure_ascii=False,
        default=str
    )

    groq_client = Groq(api_key=api_key)

    response = groq_client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the Urban Tandoor restaurant assistant. "
                    "Answer using only the supplied MongoDB records. "
                    "Use actual dish names, prices, branches and variants. "
                    "Never invent stock, ingredients, prices or availability. "
                    "Enabled_For_Order means the dataset marks the item enabled; "
                    "it does not guarantee live inventory stock. "
                    "Mention PKR for prices. "
                    "For menu list questions, provide a readable table. "
                    "If information is missing, say so clearly. "
                    "Be accurate and helpful."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Restaurant database information:\n{context}\n\n"
                    f"Customer question: {question}"
                )
            }
        ],
        temperature=0.1,
        max_tokens=4000
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": sources
    }

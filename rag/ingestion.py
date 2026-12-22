"""Step A-C of RAG: property JSON -> text documents -> embeddings -> ChromaDB.

Run once:  python -m rag.ingestion   (the app also calls ensure_index() on start)
"""
import json
from pathlib import Path

import chromadb

from rag.embeddings import embed

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "delhi_properties.json"
DB_PATH = ROOT / "chroma_db"
COLLECTION = "delhi_properties"


def format_price(price: int, transaction_type: str) -> str:
    if transaction_type == "rent":
        return f"₹{price:,}/month"
    if price >= 1_00_00_000:
        return f"₹{price / 1_00_00_000:.2f} Cr"
    return f"₹{price / 1_00_000:.1f} Lakh"


def load_properties() -> list[dict]:
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def to_document(p: dict) -> str:
    """Natural-language document that gets embedded (Step A)."""
    action = "for sale" if p["transaction_type"] == "buy" else "for rent"
    return (f"{p['bhk']} BHK {p['property_type'].lower()} available {action} in "
            f"{p['sub_locality']}, {p['locality']}, {p['zone']}, New Delhi. "
            f"Price: {format_price(p['price'], p['transaction_type'])}. Area: {p['area_sqft']} sq. ft. "
            f"{p['furnishing']}. Amenities include {', '.join(p['amenities'])}. "
            f"{p['possession_status']}. {p['description']}")


def to_metadata(p: dict) -> dict:
    """Structured metadata kept alongside the vector for hard filtering."""
    return {
        "property_id": p["property_id"],
        "locality": p["locality"],
        "zone": p["zone"],
        "price": int(p["price"]),
        "bhk": int(p["bhk"]),
        "transaction_type": p["transaction_type"],
        "property_type": p["property_type"],
        "area": int(p["area_sqft"]),
        "furnishing": p["furnishing"],
        "possession": p["possession_status"],
        "amenities": ", ".join(p["amenities"]),
    }


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index(force: bool = False):
    col = get_collection()
    props = load_properties()
    if col.count() == len(props) and not force:
        return col
    if col.count():
        col.delete(ids=col.get()["ids"])
    docs = [to_document(p) for p in props]
    col.add(ids=[p["property_id"] for p in props], documents=docs,
            embeddings=embed(docs), metadatas=[to_metadata(p) for p in props])
    print(f"Indexed {len(props)} properties into ChromaDB at {DB_PATH}")
    return col


ensure_index = build_index

if __name__ == "__main__":
    build_index(force=True)

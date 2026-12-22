"""Step D of RAG: hybrid retrieval = structured metadata filters + vector similarity,
then re-ranking with a combined match score. Relaxes filters step-by-step if
nothing matches, and reports what it relaxed so the LLM can be honest about it."""
from rag.embeddings import embed
from rag.ingestion import get_collection, load_properties

_PROPS = {p["property_id"]: p for p in load_properties()}
LOCALITY_ZONES = {p["locality"]: p["zone"] for p in _PROPS.values()}


def _build_where(prefs: dict, relax: set) -> dict | None:
    conds = []
    if prefs.get("transaction_type"):
        conds.append({"transaction_type": prefs["transaction_type"]})
    if prefs.get("bhk") and "bhk" not in relax:
        conds.append({"bhk": int(prefs["bhk"])})
    budget_factor = 1.25 if "budget" in relax else 1.0
    if prefs.get("max_budget"):
        conds.append({"price": {"$lte": int(prefs["max_budget"] * budget_factor)}})
    if prefs.get("min_budget"):
        conds.append({"price": {"$gte": int(prefs["min_budget"])}})
    if "location" not in relax:
        if prefs.get("localities") and "location_to_zone" in relax:
            zones = sorted({LOCALITY_ZONES[l] for l in prefs["localities"]})
            conds.append({"zone": {"$in": zones}})
        elif prefs.get("localities"):
            conds.append({"locality": {"$in": prefs["localities"]}})
        elif prefs.get("zone"):
            conds.append({"zone": prefs["zone"]})
    if prefs.get("property_type") and "property_type" not in relax:
        conds.append({"property_type": prefs["property_type"]})
    if prefs.get("furnishing") and "furnishing" not in relax:
        conds.append({"furnishing": prefs["furnishing"]})
    if prefs.get("min_area") and "area" not in relax:
        conds.append({"area": {"$gte": int(prefs["min_area"])}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def _structured_fit(p: dict, prefs: dict) -> float:
    """0..1 score for soft preferences that are not hard filters (amenities etc.)."""
    parts = []
    wanted = [a.lower() for a in prefs.get("amenities") or []]
    if wanted:
        have = " ".join(p["amenities"]).lower()
        parts.append(sum(a in have for a in wanted) / len(wanted))
    if prefs.get("max_budget"):  # a bit under budget is good, over budget (relaxed) is bad
        ratio = p["price"] / prefs["max_budget"]
        parts.append(1.0 if ratio <= 1 else max(0.0, 1 - (ratio - 1) * 3))
    if prefs.get("possession"):
        parts.append(1.0 if prefs["possession"].lower() in p["possession_status"].lower() else 0.0)
    return sum(parts) / len(parts) if parts else 1.0


# Progressive relaxation: least important constraint first. Locality widens to its zone
# (Dwarka -> West Delhi) before BHK is dropped; whole-Delhi is the last resort.
_R = ["furnishing", "budget", "area", "property_type", "location_to_zone", "bhk", "location"]
RELAX_ORDER = [set()] + [set(_R[:i]) for i in (1, 2, 4, 5, 6, 7)]


def search(query: str, prefs: dict, k: int = 5, exclude_ids: set | None = None,
           allow_budget_relax: bool = True, min_results: int = 3) -> tuple[list[dict], list[str]]:
    """Returns (results, relaxed_constraints). Each result is the full property dict
    plus 'match_score' (0-100) and 'similarity'."""
    col = get_collection()
    qvec = embed([query])[0]
    exclude_ids = exclude_ids or set()
    collected, used_relax = [], []
    for relax in RELAX_ORDER:
        if not allow_budget_relax:
            relax = relax - {"budget"}
        where = _build_where(prefs, relax)
        res = col.query(query_embeddings=[qvec], n_results=min(40, col.count()), where=where)
        hits = []
        for pid, dist in zip(res["ids"][0], res["distances"][0]):
            if pid in exclude_ids or any(c["property_id"] == pid for c in collected):
                continue
            p = dict(_PROPS[pid])
            sim = max(0.0, 1 - dist)  # cosine distance -> similarity
            fit = _structured_fit(p, prefs)
            p["similarity"] = round(sim, 3)
            p["match_score"] = round(100 * (0.5 * sim + 0.5 * fit))
            p["exact_match"] = not relax
            hits.append(p)
        if hits:
            hits.sort(key=lambda x: x["match_score"], reverse=True)
            collected += hits[:k - len(collected)]  # exact matches first, then nearest alternatives
            used_relax = sorted(relax)
        if len(collected) >= min_results:
            break
    return collected[:k], (used_relax if any(not c["exact_match"] for c in collected) else [])


def get_property(pid: str) -> dict | None:
    return _PROPS.get(pid)

"""Conversation brain: intent extraction -> memory update -> RAG retrieval -> grounded generation.

Works in two modes:
  * LLM mode (GEMINI_API_KEY set): Gemini extracts requirements and writes replies.
  * Offline mode (no key): rule-based extractor + templated replies, so the demo still runs.
"""
import copy
import json
import os
import re

from agent.prompts import EXTRACTION_PROMPT, SALES_SYSTEM_PROMPT
from rag.ingestion import format_price
from rag.retrieval import LOCALITY_ZONES, search

ZONES = sorted(set(LOCALITY_ZONES.values()))

DEFAULT_PREFS = {
    "transaction_type": None, "max_budget": None, "min_budget": None,
    "localities": [], "zone": None, "open_to_all_delhi": False,
    "bhk": None, "property_type": None, "furnishing": None, "min_area": None,
    "amenities": [], "possession": None, "other_preferences": None,
}


def new_state() -> dict:
    return {"prefs": copy.deepcopy(DEFAULT_PREFS), "history": [], "last_results": [],
            "shown_ids": [], "rejected_ids": []}


GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
# Tried in order when a model is overloaded (503) or rate-limited (429). Free-tier quotas are per model,
# so falling through the chain also multiplies the requests/minute available for a demo.
GEMINI_FALLBACKS = [GEMINI_MODEL] + [m for m in ("gemini-3.1-flash-lite", "gemini-3.5-flash") if m != GEMINI_MODEL]


def llm_available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def provider_label() -> str:
    return f"Gemini ({GEMINI_MODEL})" if llm_available() else "offline"


_gclient = None


def gclient():
    global _gclient
    if _gclient is None:
        from google import genai
        from google.genai import types
        _gclient = genai.Client(api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
                                http_options=types.HttpOptions(timeout=25_000))  # ms; fail fast, then fall back
    return _gclient


def _gemini_call(fn):
    """Run fn(model) across the fallback chain; re-raise the last error if every model fails."""
    err = None
    for model in GEMINI_FALLBACKS:
        try:
            return fn(model)
        except Exception as e:  # 503 overloaded / 429 quota / timeout -> try the next model
            print(f"[gemini] {model} failed: {str(e)[:120]}")
            err = e
    raise err


def _gconfig(system: str, **extra):
    from google.genai import types
    return types.GenerateContentConfig(system_instruction=system, **extra)


# ---------------------------------------------------------------- extraction
def _money(num: str, unit: str) -> int:
    n, u = float(num), unit.lower()
    if u.startswith("c"):
        return int(n * 1_00_00_000)
    if u.startswith("l"):
        return int(n * 1_00_000)
    if u in ("k", "thousand"):
        return int(n * 1_000)
    return int(n)


MONEY_RE = r"(\d+(?:\.\d+)?)\s*(crores?|cr|lakhs?|lacs?|lac|l\b|k\b|thousand)"
AMENITY_WORDS = {"parking": "Parking", "lift": "Lift", "elevator": "Lift", "gym": "Gym",
                 "pool": "Swimming Pool", "park": "Park", "power backup": "Power Backup",
                 "security": "24x7 Security", "balcony": "Balcony", "club": "Club House",
                 "gated": "Gated Society", "play area": "Kids Play Area"}


def rule_extract(msg: str, prefs: dict) -> dict:
    """Deterministic fallback extractor. Returns {'prefs', 'action', 'compare_indices', 'reject_indices'}."""
    t = msg.lower()
    p = copy.deepcopy(prefs)
    old_tx = p["transaction_type"]
    if re.search(r"\b(rent|rental|lease|renting)\b", t):
        p["transaction_type"] = "rent"
    elif re.search(r"\b(buy|purchase|buying|invest|own)\b", t):
        p["transaction_type"] = "buy"
    if old_tx and p["transaction_type"] != old_tx:
        p["max_budget"] = p["min_budget"] = None

    between = re.search(r"between\s+" + MONEY_RE + r"\s*(?:and|to|-)\s*" + MONEY_RE, t)
    if between:
        p["min_budget"] = _money(between.group(1), between.group(2))
        p["max_budget"] = _money(between.group(3), between.group(4))
    else:
        m = re.search(MONEY_RE, t)
        if m:
            amount = _money(m.group(1), m.group(2))
            before = t[:m.start()]
            if re.search(r"(above|over|at least|minimum|min)\s*$", before.strip() + " "):
                p["min_budget"] = amount
            else:
                p["max_budget"] = amount

    m = re.search(r"(\d)\s*-?\s*bhk", t)
    if m:
        p["bhk"] = int(m.group(1))
    if "studio" in t:
        p["property_type"], p["bhk"] = "Studio Apartment", 1
    elif "builder floor" in t:
        p["property_type"] = "Builder Floor"
    elif re.search(r"independent house|villa|bungalow|kothi", t):
        p["property_type"] = "Independent House"
    elif re.search(r"\b(apartment|flat)\b", t) and not p["property_type"]:
        p["property_type"] = "Apartment"

    if re.search(r"semi[- ]?furnished", t):
        p["furnishing"] = "Semi-Furnished"
    elif re.search(r"unfurnished", t):
        p["furnishing"] = "Unfurnished"
    elif re.search(r"\bfurnished\b", t):
        p["furnishing"] = "Furnished"

    locs = [loc for loc in LOCALITY_ZONES if loc.lower() in t]
    if "gk" in t.split():
        locs.append("Greater Kailash")
    zone = next((z for z in ZONES if z.lower() in t), None)
    if locs:
        p["localities"], p["zone"] = locs, None
    elif zone:
        p["zone"], p["localities"] = zone, []
    if re.search(r"anywhere|across delhi|any locality|all of delhi|no preference", t):
        p["open_to_all_delhi"], p["localities"], p["zone"] = True, [], None

    for word, name in AMENITY_WORDS.items():
        if re.search(rf"\b{word}\b", t) and name not in p["amenities"]:
            p["amenities"].append(name)
    if "ready to move" in t:
        p["possession"] = "Ready to Move"
    elif "under construction" in t:
        p["possession"] = "Under Construction"
    m = re.search(r"(\d{3,4})\s*(?:sq\.?\s*ft|sqft|square feet)", t)
    if m:
        p["min_area"] = int(m.group(1))

    action = "search"
    if "compare" in t:
        action = "compare"
    elif re.search(r"cheaper|too expensive|less expensive|lower (price|budget)|more affordable|costly", t):
        action = "cheaper"
    elif p == prefs and not re.search(r"show|find|options|suggest|recommend|looking|want|need", t):
        action = "chat"

    ordinals = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
    nums = [int(n) for n in re.findall(r"#?\b([1-5])\b(?!\s*bhk)", t)]
    nums += [v for k, v in ordinals.items() if k in t]
    if "first two" in t or "top two" in t:
        nums = [1, 2]
    compare = sorted(set(nums))[:2] if action == "compare" else []
    if action == "compare" and len(compare) < 2:
        compare = [1, 2]
    reject = sorted(set(nums)) if re.search(r"not interested|reject|don't like|remove", t) else []
    return {"prefs": p, "action": action, "compare_indices": compare, "reject_indices": reject}


def _nullable(t):
    return {"anyOf": [{"type": t}, {"type": "null"}]}


EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "transaction_type": {"anyOf": [{"type": "string", "enum": ["buy", "rent"]}, {"type": "null"}]},
        "max_budget": _nullable("integer"), "min_budget": _nullable("integer"),
        "localities": {"type": "array", "items": {"type": "string"}},
        "zone": _nullable("string"), "open_to_all_delhi": {"type": "boolean"},
        "bhk": _nullable("integer"), "property_type": _nullable("string"),
        "furnishing": _nullable("string"), "min_area": _nullable("integer"),
        "amenities": {"type": "array", "items": {"type": "string"}},
        "possession": _nullable("string"), "other_preferences": _nullable("string"),
        "action": {"type": "string", "enum": ["search", "cheaper", "compare", "chat"]},
        "compare_indices": {"type": "array", "items": {"type": "integer"}},
        "reject_indices": {"type": "array", "items": {"type": "integer"}},
    },
    "required": list(DEFAULT_PREFS) + ["action", "compare_indices", "reject_indices"],
    "additionalProperties": False,
}


def llm_extract(msg: str, state: dict) -> dict:
    recent = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in state["history"][-4:])
    system = EXTRACTION_PROMPT.format(localities=", ".join(LOCALITY_ZONES), zones=", ".join(ZONES))
    user = (f"CURRENT profile:\n{json.dumps(state['prefs'])}\n\nRecent conversation:\n{recent or '(none)'}"
            f"\n\nLATEST customer message:\n{msg}")
    resp = _gemini_call(lambda model: gclient().models.generate_content(
        model=model, contents=user,
        config=_gconfig(system, response_mime_type="application/json", response_json_schema=EXTRACTION_SCHEMA)))
    data = json.loads(resp.text)
    prefs = {k: data[k] for k in DEFAULT_PREFS}
    prefs["localities"] = [l for l in prefs["localities"] if l in LOCALITY_ZONES]
    if prefs["zone"] not in ZONES:
        prefs["zone"] = None
    return {"prefs": prefs, "action": data["action"],
            "compare_indices": data["compare_indices"], "reject_indices": data["reject_indices"]}


def _infer_transaction(out: dict) -> dict:
    """Delhi rents are never >= 5 lakh/month and sale prices never < 2 lakh, so the budget implies buy/rent."""
    p = out["prefs"]
    budget = p["max_budget"] or p["min_budget"]
    if not p["transaction_type"] and budget:
        p["transaction_type"] = "buy" if budget >= 5_00_000 else "rent" if budget < 2_00_000 else None
    return out


def extract(msg: str, state: dict) -> dict:
    return _infer_transaction(_extract(msg, state))


def _extract(msg: str, state: dict) -> dict:
    rules = rule_extract(msg, state["prefs"])
    if not llm_available():
        return rules
    try:
        out = llm_extract(msg, state)
        # Deterministic keywords win for the two actions that drive special logic.
        if rules["action"] in ("cheaper", "compare"):
            out["action"] = rules["action"]
            out["compare_indices"] = out["compare_indices"] or rules["compare_indices"]
        return out
    except Exception as e:  # network/key problem -> never break the conversation
        print(f"[extract] LLM extraction failed, using rules: {e}")
        return rules


# ---------------------------------------------------------------- dialogue logic
def next_followup(prefs: dict) -> str | None:
    """Pick the single most valuable missing slot (ask at most one question)."""
    if not prefs["transaction_type"]:
        return "Are you looking to buy or to rent?"
    if not prefs["localities"] and not prefs["zone"] and not prefs["open_to_all_delhi"]:
        return "Do you have a preferred locality or area of Delhi, or should I explore options across Delhi?"
    if not prefs["max_budget"]:
        return ("What monthly rent budget do you have in mind?" if prefs["transaction_type"] == "rent"
                else "What budget range are you working with?")
    if not prefs["bhk"]:
        return "How many bedrooms (BHK) do you need?"
    if not prefs["amenities"] and not prefs["furnishing"]:
        return "Any must-haves, such as parking, a lift, or a particular furnishing level?"
    return None


def search_query(msg: str, prefs: dict) -> str:
    bits = [msg]
    if prefs["bhk"]:
        bits.append(f"{prefs['bhk']} BHK")
    if prefs["property_type"]:
        bits.append(prefs["property_type"])
    bits += prefs["localities"] or ([prefs["zone"]] if prefs["zone"] else [])
    bits += prefs["amenities"]
    if prefs["other_preferences"]:
        bits.append(prefs["other_preferences"])
    return " ".join(bits)


def handle_turn(msg: str, state: dict) -> dict:
    """Updates memory in `state` and returns the turn context used for generation + UI."""
    ex = extract(msg, state)
    state["prefs"] = ex["prefs"]
    prefs, action = state["prefs"], ex["action"]
    last = state["last_results"]

    for i in ex["reject_indices"]:
        if 1 <= i <= len(last) and last[i - 1]["property_id"] not in state["rejected_ids"]:
            state["rejected_ids"].append(last[i - 1]["property_id"])

    turn = {"action": action, "results": [], "relaxed": [], "compare": [], "note": None}

    if action == "compare":
        idx = [i for i in ex["compare_indices"] if 1 <= i <= len(last)][:2]
        turn["compare"] = [last[i - 1] for i in idx]
        turn["results"] = last
        if len(turn["compare"]) < 2:
            turn["compare"] = []
            turn["note"] = "Not enough properties on screen to compare - ask the customer to search first."
        return turn

    exclude = set(state["rejected_ids"])
    no_budget_relax = False
    if action == "cheaper":
        exclude |= {p["property_id"] for p in last}
        no_budget_relax = True
        if last:
            cheapest = min(p["price"] for p in last) - 1
            prefs["max_budget"] = min(cheapest, prefs["max_budget"] or cheapest)
            turn["note"] = (f"Customer found previous options too expensive. Now searching at or below "
                            f"{format_price(prefs['max_budget'], last[0]['transaction_type'])}.")
        elif prefs["max_budget"]:
            prefs["max_budget"] = int(prefs["max_budget"] * 0.8)
        action = "search"

    if action == "chat" and last:
        turn["results"] = last
        return turn

    results, relaxed = search(search_query(msg, prefs), prefs, k=5, exclude_ids=exclude,
                              allow_budget_relax=not no_budget_relax)
    turn["results"], turn["relaxed"] = results, relaxed
    state["last_results"] = results
    for r in results:
        if r["property_id"] not in state["shown_ids"]:
            state["shown_ids"].append(r["property_id"])
    return turn


# ---------------------------------------------------------------- generation
def _prop_line(i: int, p: dict) -> str:
    return (f"#{i} [{p['property_id']}] {p['title']} | {format_price(p['price'], p['transaction_type'])} | "
            f"{p['bhk']} BHK | {p['area_sqft']} sq.ft | {p['property_type']} | {p['furnishing']} | "
            f"{p['possession_status']} | Amenities: {', '.join(p['amenities'])} | Match: {p['match_score']}% | "
            f"{p['description']}")


def build_context(msg: str, state: dict, turn: dict) -> str:
    prefs = {k: v for k, v in state["prefs"].items() if v not in (None, [], False)}
    notes = []
    if turn["relaxed"]:
        n_exact = sum(r.get("exact_match", False) for r in turn["results"])
        notes.append(f"{n_exact} exact match(es); the rest are alternatives. ")
        notes.append("Not enough exact matches for all requirements. To find alternatives these constraints were "
                     f"relaxed: {', '.join(turn['relaxed'])}. Tell the customer honestly.")
    if turn["note"]:
        notes.append(turn["note"])
    if turn["action"] == "search" and not turn["results"]:
        notes.append("No properties found at all. Say so and suggest which requirement to relax.")
    props = "\n".join(_prop_line(i, p) for i, p in enumerate(turn["results"], 1)) or "(none)"
    compare = ""
    if turn["compare"]:
        compare = ("\nThe customer wants to compare these (a comparison table is already shown on screen; "
                   "give a short verdict on which suits them better and why):\n"
                   + "\n".join(_prop_line(state['last_results'].index(p) + 1, p) for p in turn["compare"]))
    followup = next_followup(state["prefs"])
    return (f"Customer requirements (remembered): {json.dumps(prefs)}\n"
            f"Retrieval notes: {' '.join(notes) or 'Exact matches found.'}\n"
            f"Retrieved properties (shown as cards on screen, in this order):\n{props}\n{compare}\n"
            f"Most useful missing information (ask this as your one follow-up question if it fits, "
            f"otherwise ask nothing or something more relevant): {followup or 'nothing essential missing'}\n\n"
            f"Customer's latest message: {msg}")


def generate(msg: str, state: dict, turn: dict):
    """Yields text chunks of the assistant reply."""
    if not llm_available():
        yield offline_reply(state, turn)
        return
    history = [{"role": m["role"], "content": m["content"]} for m in state["history"][-10:]]
    messages = history + [{"role": "user", "content": build_context(msg, state, turn)}]
    yield from _generate_gemini(messages, state, turn)


def _generate_gemini(messages: list[dict], state: dict, turn: dict):
    from google.genai import types
    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=m["content"])]) for m in messages]
    def start(model):  # pull the first chunk inside the fallback chain so connection errors trigger it
        it = gclient().models.generate_content_stream(model=model, contents=contents,
                                                      config=_gconfig(SALES_SYSTEM_PROMPT))
        return it, next(it)
    try:
        it, first = _gemini_call(start)
        if first.text:
            yield first.text
        for chunk in it:
            if chunk.text:
                yield chunk.text
    except Exception as e:
        print(f"[generate] Gemini failed: {e}")
        yield offline_reply(state, turn) + "\n\n_(AI service unavailable - showing a basic summary.)_"


def offline_reply(state: dict, turn: dict) -> str:
    res = turn["results"]
    if turn["action"] == "compare" and len(turn["compare"]) < 2:
        return "I need at least two properties on screen to compare - tell me what you're looking for first."
    if turn["compare"]:
        a, b = turn["compare"]
        cheaper = a if a["price"] <= b["price"] else b
        bigger = a if a["area_sqft"] >= b["area_sqft"] else b
        if cheaper is bigger:
            return (f"Here's the side-by-side comparison. **{cheaper['title']}** wins on both price "
                    f"({format_price(cheaper['price'], cheaper['transaction_type'])}) and space ({cheaper['area_sqft']} sq.ft).")
        return (f"Here's the side-by-side comparison. **{cheaper['title']}** is the more affordable option, "
                f"while **{bigger['title']}** offers more space ({bigger['area_sqft']} sq.ft).")
    if not res:
        return "I couldn't find matching properties. Could you relax your budget or try a nearby locality?"
    n_exact = sum(r.get("exact_match", False) for r in res)
    head = (f"I found {n_exact or 'no'} exact match{'es' if n_exact != 1 else ''}, plus the closest alternatives"
            if turn["relaxed"] else "Here are the best matches for you")
    if turn["relaxed"]:
        head += f" (relaxed: {', '.join(turn['relaxed'])})"
    lines = [f"- **#{i} {p['title']}** - {format_price(p['price'], p['transaction_type'])}, "
             f"{p['area_sqft']} sq.ft, {p['furnishing']}" for i, p in enumerate(res[:3], 1)]
    q = next_followup(state["prefs"])
    return head + ":\n" + "\n".join(lines) + (f"\n\n{q}" if q else "")


def chat(msg: str, state: dict):
    """Convenience for tests/CLI: returns (reply_text, turn)."""
    turn = handle_turn(msg, state)
    reply = "".join(generate(msg, state, turn))
    state["history"] += [{"role": "user", "content": msg}, {"role": "assistant", "content": reply}]
    return reply, turn

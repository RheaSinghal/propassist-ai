# PropAssist AI - Design Decisions & Implementation Notes

A walkthrough of **what was built, why, and the trade-offs**, written so you can explain it in an interview.

---

## 1. One-line pitch

A Delhi-only real estate **sales** chatbot: it extracts the customer's requirements from natural language,
remembers and updates them across turns, retrieves matching properties with **hybrid RAG**
(vector similarity + hard metadata filters), and has an LLM write recommendations grounded **only**
in the retrieved listings. Streamlit shows property cards, a live requirements sidebar and comparisons.

## 2. Architecture (request flow for one user message)

```
user message
   │
   ▼
1. Intent extraction  (agent/chatbot.py: extract)
   - Gemini + JSON-schema structured output  -> full updated preference profile + action
   - rule-based regex extractor as fallback (no key / API error)
   │
   ▼
2. Memory update  (st.session_state["bot"])
   prefs, history, last_results, shown_ids, rejected_ids
   │
   ▼
3. Action routing
   search | cheaper (lower budget below cheapest shown) | compare (no retrieval) | chat
   │
   ▼
4. Retrieval  (rag/retrieval.py: search)
   a. build ChromaDB `where` filter from prefs (buy/rent, BHK, budget, locality/zone, type, furnishing, area)
   b. embed query (message + remembered prefs) with all-MiniLM-L6-v2
   c. vector search INSIDE the filtered set (top 40)
   d. re-rank: match_score = 50% semantic similarity + 50% structured fit (amenities, budget headroom, possession)
   e. fewer than 3 exact matches? relax constraints step by step
      (furnishing -> budget +25% -> area/type -> locality widened to its zone -> BHK -> all Delhi),
      exact matches stay first, alternatives are appended, and what was relaxed is recorded
   │
   ▼
5. Grounded generation  (agent/chatbot.py: generate)
   Gemini gets: system sales prompt + conversation history + remembered requirements
   + retrieved properties (numbered like the cards) + retrieval notes (what was relaxed) + the single best follow-up question
   │
   ▼
6. UI (app.py): streamed reply + property cards / comparison table; sidebar refreshes requirements
```

## 3. Key decisions

### 3.1 Data source: synthetic dataset instead of scraping 99acres
- **Decision:** generated 200 clearly-labelled synthetic Delhi listings (`data/generate_data.py`).
- **Why:** 99acres has no public API; its Terms of Use prohibit automated scraping and the site uses bot
  protection. The brief said not to bypass access restrictions and to switch to synthetic data quickly.
- **Honesty safeguards:** every record has `is_synthetic: true`, `source: "SYNTHETIC ..."`, IDs `SYN-DEL-xxxx`,
  `listing_url: null`. The UI shows "Synthetic demo listing", and the system prompt tells the bot to say listings
  are demo data if asked. Nothing is presented as a real 99acres listing.
- **Realism:** 19 real Delhi localities in 5 zones (South/West/North/East/Central), each with a realistic price
  per sq.ft (Uttam Nagar ~₹6k, Dwarka ~₹9.5k, Greater Kailash ~₹25k), ±20% noise; the localities named in the brief
  (Dwarka, Rohini, Janakpuri, Uttam Nagar, Vasant Kunj, Saket, Lajpat Nagar, Pitampura) get 2-4x more inventory; BHK-based area ranges,
  rents ≈ 2.9% annual yield (with a furnishing premium). Seeded random => reproducible.
- **Swap-in path:** the schema mirrors 99acres fields (title, price, locality, BHK, area, type, furnishing,
  amenities, description, transaction type, possession, URL, image). A permitted feed can replace the JSON
  without touching the rest. Dedup is on (title, price, area); with real data it would be on listing ID/URL.

### 3.2 Hybrid retrieval, not pure vector search
- **Problem:** embeddings are bad at numbers. "2 BHK under 80 lakh" is semantically close to a 3 BHK at 1.2 Cr.
- **Decision:** numeric/categorical constraints are **hard filters** in ChromaDB's `where` clause
  (`$lte` on price, equality on BHK/transaction type, `$in` on localities). Vector similarity only ranks
  *within* the valid set and captures soft intent ("peaceful", "family", "green").
- **Re-ranking:** `match_score = 0.5 * cosine_similarity + 0.5 * structured_fit`. Structured fit rewards
  matching amenities (soft, e.g. parking), being within budget and possession preference. Shown on every card.
- **Amenities are soft, not hard filters** - so "I need parking" ranks parking homes first but doesn't
  produce an empty result if one amenity is missing.

### 3.3 Progressive relaxation + honesty
- If filters return fewer than 3 results, relax in a fixed order: furnishing -> budget +25% -> area & property type
  -> locality widened to its zone (Dwarka -> West Delhi) -> BHK -> all of Delhi. Exact matches are always listed
  first; alternatives are appended (each result carries `exact_match`). This is also what makes
  "compare the first two" work even when only one exact match exists.
- The relaxed constraints are passed to the LLM as "Retrieval notes", so it says
  "no exact match, here are the closest alternatives (slightly above budget)" instead of pretending.
- Rationale: a sales executive never says "nothing found" and stops; they offer the nearest option and explain the gap.

### 3.4 Document design for embeddings
- Each listing -> one natural-language document ("3 BHK apartment available for sale in Sector 12, Dwarka,
  West Delhi... Amenities include ... Ready to Move. <description>"). Including zone + locality flavour text
  ("green, peaceful South Delhi enclave") lets vague queries like "peaceful family home in South Delhi" match.
- Structured metadata stored separately (property_id, locality, zone, price, bhk, transaction_type,
  property_type, area, furnishing, possession, amenities).

### 3.5 Embeddings & vector DB
- `sentence-transformers/all-MiniLM-L6-v2`: 384-dim, fast on CPU, free, runs locally, good enough for short docs.
  Normalised vectors + Chroma `cosine` space.
- ChromaDB `PersistentClient` at `chroma_db/`: index is built once and reused; the app only rebuilds if the
  record count changes (`ensure_index`). Embeddings are computed by us and passed in explicitly, so the same
  model is guaranteed for documents and queries.

### 3.6 Intent extraction: LLM with structured output + rule-based fallback
- **LLM path:** Gemini receives the *current* profile + recent turns + latest message and returns the **full
  updated profile** as JSON constrained by a JSON schema (`response_json_schema`). Letting the LLM do the merge
  handles "actually, increase the budget to 1.8 crore" (changes budget, keeps BHK/locality) and vague phrasing.
  Output is validated (localities/zones must exist in the dataset).
- **Rule path:** regex extractor (money in lakh/crore/k, BHK, localities, zones, furnishing, amenities, actions).
  Used when no API key or the API fails, so the conversation never breaks.
- **Deterministic override:** "cheaper"/"compare" keywords are detected by rules too and win, because those
  actions trigger special logic that must be reliable.
- Business rules encoded: switching buy <-> rent clears the budget (a 80 L purchase budget is meaningless for rent);
  if buy/rent is not stated, it is inferred from the budget size (>= ₹5 L => buy, < ₹2 L => rent), so
  "2 BHK under 80 lakhs" is correctly treated as a purchase, exactly as in the brief's example.

### 3.7 Conversation memory (Streamlit session_state)
`st.session_state.bot` holds:
- `prefs` - current requirement profile (shown live in the sidebar)
- `history` - chat turns sent back to the LLM (last 10 messages)
- `last_results` - latest search results (so "compare the first two" / "#2" resolve to what is on screen)
- `shown_ids` - every property recommended so far
- `rejected_ids` - properties the user rejected ("not interested in #2"); excluded from future searches

### 3.8 "Show me something cheaper"
- Deterministic: new `max_budget = min(cheapest price shown last time - 1, current budget)`, keep everything
  else, exclude the listings just rejected as too expensive, and **disable budget relaxation** for this search.
  Guarantees every new result is genuinely cheaper and never above the customer's own budget.

### 3.9 Follow-up questions: one at a time, never repeated
- `next_followup()` picks the single most valuable *missing* slot in priority order:
  buy/rent -> location -> budget -> BHK -> must-haves. Already-known slots are never asked.
- The LLM is told to ask that one question "if it fits" - so it stays natural, but can't fire off a questionnaire.
- Still shows results while asking (search first, refine later) - lower friction than gatekeeping.

### 3.10 Grounded generation (anti-hallucination)
- System prompt: recommend only properties in "Retrieved properties", never invent prices/amenities/availability,
  explain *why* each matches, max one question, concise, never reveal internals.
- The context numbers properties exactly like the cards (#1, #2...), so the text and UI agree.
- The cards themselves are rendered from the retrieved data, not from LLM text - so even if the LLM phrased
  something loosely, the facts on screen are the database facts.

### 3.11 Comparison
- Triggered from chat ("compare the first two") or the sidebar picker. No new retrieval - it uses `last_results`.
- UI renders a side-by-side table (price, ₹/sq.ft, area, locality, type, furnishing, possession, amenities,
  match score); the LLM adds a short verdict tailored to the customer's stated needs.

### 3.12 LLM choice & settings
- Google Gemini via the official `google-genai` Python SDK. Default model `gemini-3.5-flash-lite` (override with
  `GEMINI_MODEL`). Chosen by measurement: in a probe the lite models answered in 1-2 s, while the larger flash
  models were overloaded (503) or took minutes. A lite model is enough for short sales replies and JSON extraction.
- **Model fallback chain:** if a model is overloaded (503), rate-limited (429) or slow (25 s timeout), the call is
  retried on `gemini-3.1-flash-lite`, then `gemini-3.5-flash`. Free-tier quotas
  are per model (5 requests/minute), so the chain also raises the effective limit during a demo.
- Replies are **streamed** (`generate_content_stream` -> `st.write_stream`) for a typing effect.
- Key read from `GEMINI_API_KEY` in `.env` (python-dotenv). `.env` is git-ignored; `.env.example` documents it.

### 3.13 Graceful degradation (offline mode)
- No key => rule-based extraction + templated reply listing top 3 matches and the follow-up question.
- Any API exception => falls back to the same, with a small notice. The demo never crashes.

### 3.14 Stack choices (and what was deliberately avoided)
- Python + Streamlit (UI and app in one process), ChromaDB, Sentence-Transformers, pandas, Google Gemini.
- Avoided: separate React/FastAPI, Postgres/Redis, LangChain/agent frameworks, Docker. Reason: 20-minute MVP;
  each layer adds failure points without improving the demo. The code is split into `rag/` and `agent/` so a
  FastAPI layer could be added later without rewriting logic.
- No LangChain: the pipeline is ~200 lines of plain Python - easier to explain and debug.

## 4. Requirements checklist

| Requirement | Where |
|---|---|
| Delhi-only data, buy + rent, 100-200 listings | `data/generate_data.py` -> 200 listings, 19 localities |
| No fabricated "real" listings | synthetic labels everywhere, UI + prompt disclose it |
| Document creation + separate metadata | `rag/ingestion.py` `to_document`, `to_metadata` |
| Sentence-Transformers embeddings | `rag/embeddings.py` |
| Persistent ChromaDB | `rag/ingestion.py` (`chroma_db/`) |
| Semantic + structured filtering + ranking | `rag/retrieval.py` |
| LLM grounded generation w/ history, prefs, records | `agent/chatbot.py` `build_context`, `generate` |
| Intent extraction (all listed fields) | `agent/chatbot.py` `llm_extract`, `rule_extract` |
| One follow-up at a time, no repeats | `next_followup` + prompt rule 3 |
| Memory: history, prefs, recommended, rejected, latest results | `new_state()` |
| Sales system prompt (14 rules) | `agent/prompts.py` |
| UI: header, chat, spinner, suggestions, cards, sidebar, compare, clear, update reqs, listing link | `app.py` |
| Six test conversations | `test_flow.py` (results in section 5) |

## 5. Test results (offline mode, `python test_flow.py`)

| # | Customer says | Extracted / remembered | What retrieval returned |
|---|---|---|---|
| 1 | "I want a 2 BHK in Delhi under 80 lakhs." | buy (inferred), 2 BHK, max ₹80 L | 5 exact matches (Dwarka ₹74 L, ₹70 L, Rohini ₹65-72 L). Follow-up asked: preferred locality? |
| 2 | "Preferably in Dwarka, and I need parking." | + locality Dwarka, + amenity Parking (BHK, budget kept) | 2 exact Dwarka matches (parking one ranked first, 80% vs 54%), then 2 Dwarka alternatives slightly over budget, labelled as such |
| 3 | "Actually, show me 3 BHK options." | BHK 2 -> 3, Dwarka, ₹80 L, parking kept | No exact match -> honest: Dwarka 3 BHK at ₹93 L / ₹1 Cr (over budget) + Uttam Nagar (same zone) at ₹80 L |
| 4 | "These are too expensive. Find something cheaper." | action=cheaper, budget capped below cheapest shown | Cheaper options only, none of the previous ones: Dwarka ₹74 L, Uttam Nagar ₹56 L / ₹61 L / ₹44 L |
| 5 | "Compare the first two properties." | action=compare, indices [1,2] | Side-by-side table of #1 and #2 from the screen + a short verdict |
| 6 | "I want to rent a furnished apartment in South Delhi." | buy -> rent (old budget cleared), zone South Delhi, Furnished, Apartment | 2 furnished Lajpat Nagar exact matches + Vasant Kunj / Saket / Hauz Khas alternatives; asks for a rent budget next |

UI tested headlessly with Streamlit's `AppTest`: page loads, chat produces cards, compare renders a table,
the sidebar shows the remembered Buy / Dwarka / Parking, and "Clear conversation" resets the session. No exceptions.
The server was started with `streamlit run app.py` and answered HTTP 200 / health `ok`.
**AI mode (Gemini):** the key works and the models are reachable, but during testing Google returned
"model overloaded" (503) and the free-tier limit (5 requests/minute per model) was hit, so the app fell back to
offline replies. That is why the model fallback chain and timeout were added (section 3.12).

Bugs found and fixed during testing (good interview material):
1. Without buy/rent, "under 80 lakhs" also matched rentals (₹18k/month is < 80 L!) -> infer buy/rent from budget size.
2. "Cheaper" could bring back the same listing via budget relaxation -> exclude shown listings and disable budget relaxation.
3. Only 7 Dwarka listings, all over budget -> weighted inventory toward the localities in the brief and made relaxation widen to the zone before dropping BHK.
4. Compare crashed with fewer than 2 results -> guard + "top up with alternatives" so there are usually >= 3 results.

## 6. Limitations & what I'd do next
- Replace synthetic data with a licensed/permitted feed (99acres partner API or broker CRM export).
- Locality knowledge: add a "nearby localities" map so Dwarka can fall back to Janakpuri/Uttam Nagar before all of Delhi.
- Evaluation set: labelled queries -> expected filters / results to measure extraction accuracy and retrieval recall@k.
- Persist sessions (SQLite) and add lead capture (name/phone, site-visit booking) - the real sales goal.
- Cross-encoder re-ranker or BM25 hybrid for better text matching at larger scale.
- Move to FastAPI + a web frontend only when multiple concurrent users need it.

## 7. Likely interview questions (short answers)
- **Why not only vector search?** Embeddings don't respect numeric constraints; filters guarantee budget/BHK correctness, vectors handle fuzzy intent.
- **How do you prevent hallucination?** Only retrieved records go into the prompt, explicit grounding rules, retrieval notes about relaxed constraints, and cards rendered from DB data not LLM text.
- **How is memory handled?** A structured preference profile in session state updated each turn (LLM merges old profile + new message), plus last results for references like "the first two".
- **What if nothing matches?** Progressive constraint relaxation, and the bot is told exactly what was relaxed so it can say so.
- **Why synthetic data?** Scraping 99acres would violate its terms; the pipeline is source-agnostic and clearly labels demo data.
- **How would you scale?** Managed vector DB (or pgvector), FastAPI service, async LLM calls, caching embeddings, real data ingestion job with dedup on listing ID.

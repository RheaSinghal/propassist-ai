# PropAssist AI - Delhi Real Estate Sales Chatbot (RAG MVP)

A conversational real estate sales assistant for **Delhi only**. It understands what the customer wants,
remembers it across the conversation, retrieves matching homes with a hybrid RAG pipeline
(ChromaDB vectors + structured metadata filters) and writes grounded recommendations with Google Gemini.

> **Data note:** `data/delhi_properties.json` holds **200 synthetic listings**, clearly labelled
> (`"is_synthetic": true`, ids `SYN-DEL-xxxx`). They are not real 99acres listings. See `DECISIONS.md`.

## Run

```bash
pip install -r requirements.txt
python data/generate_data.py        # optional: regenerate the dataset
python -m rag.ingestion             # optional: rebuild the vector index (app does it on first start)
# put your key in .env:  GEMINI_API_KEY=...  (see .env.example)
streamlit run app.py
```

Without `GEMINI_API_KEY` the app still works in **offline mode** (rule-based extraction + templated replies),
so retrieval, memory, cards and comparison can be demoed without a key.

`python test_flow.py` runs the six required test conversations end to end in the terminal.

## Structure

```
app.py                  Streamlit UI (chat, property cards, requirements sidebar, compare, clear)
data/generate_data.py   Synthetic Delhi dataset generator -> data/delhi_properties.json
rag/embeddings.py       all-MiniLM-L6-v2 sentence embeddings
rag/ingestion.py        record -> text document + metadata -> ChromaDB (persisted in chroma_db/)
rag/retrieval.py        metadata filters + vector search + re-ranking + progressive relaxation
agent/prompts.py        sales-consultant system prompt + extraction prompt
agent/chatbot.py        intent extraction, memory, follow-up logic, grounded generation
test_flow.py            scripted test of the 6 required conversations
DECISIONS.md            every design decision, for explaining the project
```

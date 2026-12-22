"""End-to-end test of the 6 required conversations (no UI). Run: python test_flow.py"""
from dotenv import load_dotenv
load_dotenv()
from agent.chatbot import chat, new_state, llm_available
from rag.ingestion import ensure_index, format_price

ensure_index()
from agent.chatbot import provider_label; print("LLM mode:", provider_label())
state = new_state()
for q in ["what is best property in delhi?",
      "I want a 2 BHK in Delhi under 80 lakhs.",
          "Preferably in Dwarka, and I need parking.",
          "Actually, show me 3 BHK options.",
          "These are too expensive. Find something cheaper.",
          "Compare the first two properties.",
          "I want to rent a furnished apartment in South Delhi."]:
    reply, turn = chat(q, state)
    p = state["prefs"]
    print("=" * 90, "\nUSER:", q)
    print("PREFS:", {k: v for k, v in p.items() if v not in (None, [], False)})
    print("ACTION:", turn["action"], "| relaxed:", turn["relaxed"])
    for i, r in enumerate(turn["compare"] or turn["results"], 1):
        print(f"  #{i} {r['title']} | {format_price(r['price'], r['transaction_type'])} | {r['furnishing']} | "
              f"parking={'Parking' in r['amenities']} | score={r['match_score']}")
    print("BOT:", reply)

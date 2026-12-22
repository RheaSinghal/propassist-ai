"""PropAssist AI - Delhi real estate sales chatbot (Streamlit + ChromaDB + Sentence-Transformers + Gemini).

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent.chatbot import (ZONES, generate, handle_turn, llm_available,  # noqa: E402
                           new_state, next_followup, provider_label)
from rag.ingestion import ensure_index, format_price  # noqa: E402
from rag.retrieval import LOCALITY_ZONES  # noqa: E402

st.set_page_config(page_title="PropAssist AI", page_icon="🏠", layout="wide")
st.markdown("""
<style>
.pa-title {font-size: 2.1rem; font-weight: 800; margin-bottom: 0;}
.pa-sub {color: #6b7280; margin-top: 0; margin-bottom: 1rem;}
.pa-price {font-size: 1.25rem; font-weight: 700; color: #0f766e;}
.pa-chip {display:inline-block; background:#eef2ff; color:#3730a3; border-radius:999px;
          padding:1px 8px; margin:2px 3px 0 0; font-size:0.75rem;}
.pa-meta {color:#4b5563; font-size:0.9rem;}
.pa-syn {color:#9ca3af; font-size:0.72rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading property index (first run downloads the embedding model)...")
def init_index():
    ensure_index()
    return True


init_index()

if "bot" not in st.session_state:
    st.session_state.bot = new_state()
    st.session_state.messages = []  # UI log: {role, content, results, compare}
bot = st.session_state.bot


# ---------------------------------------------------------------- render helpers
def render_card(i: int, p: dict):
    with st.container(border=True):
        st.markdown(f"**#{i} · {p['title']}**")
        st.markdown(f"<span class='pa-price'>{format_price(p['price'], p['transaction_type'])}</span>",
                    unsafe_allow_html=True)
        st.markdown(f"<div class='pa-meta'>📍 {p['sub_locality']}, {p['locality']} ({p['zone']})<br>"
                    f"🛏 {p['bhk']} BHK · 📐 {p['area_sqft']} sq.ft · 🏢 {p['property_type']}<br>"
                    f"🛋 {p['furnishing']} · 🗓 {p['possession_status']}</div>", unsafe_allow_html=True)
        st.markdown("".join(f"<span class='pa-chip'>{a}</span>" for a in p["amenities"]), unsafe_allow_html=True)
        st.progress(min(p["match_score"], 100) / 100, text=f"Match score: {p['match_score']}%")
        if p.get("listing_url"):
            st.link_button("View original listing", p["listing_url"])
        else:
            st.markdown(f"<span class='pa-syn'>Synthetic demo listing ({p['property_id']}) · no original listing</span>",
                        unsafe_allow_html=True)


def render_results(results: list[dict]):
    for row in range(0, len(results), 3):
        cols = st.columns(3)
        for col, (i, p) in zip(cols, list(enumerate(results, 1))[row:row + 3]):
            with col:
                render_card(i, p)


def compare_table(props: list[dict]) -> pd.DataFrame:
    rows = {
        "Price": lambda p: format_price(p["price"], p["transaction_type"]),
        "Locality": lambda p: f"{p['sub_locality']}, {p['locality']}",
        "BHK": lambda p: p["bhk"], "Area (sq.ft)": lambda p: p["area_sqft"],
        "Price / sq.ft": lambda p: f"₹{p['price'] / p['area_sqft']:,.0f}",
        "Type": lambda p: p["property_type"], "Furnishing": lambda p: p["furnishing"],
        "Possession": lambda p: p["possession_status"], "Amenities": lambda p: ", ".join(p["amenities"]),
        "Match score": lambda p: f"{p['match_score']}%",
    }
    return pd.DataFrame({p["title"]: {k: str(f(p)) for k, f in rows.items()} for p in props})


def render_message(m: dict):
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🏠"):
        st.markdown(m["content"])
        if m.get("compare"):
            st.markdown("**Side-by-side comparison**")
            st.table(compare_table(m["compare"]))
        elif m.get("results"):
            render_results(m["results"])


# ---------------------------------------------------------------- sidebar
def fmt_budget(prefs):
    tx = prefs["transaction_type"] or "buy"
    lo, hi = prefs["min_budget"], prefs["max_budget"]
    if lo and hi:
        return f"{format_price(lo, tx)} – {format_price(hi, tx)}"
    if hi:
        return f"Up to {format_price(hi, tx)}"
    if lo:
        return f"From {format_price(lo, tx)}"
    return "—"


with st.sidebar:
    st.header("🧾 Your Requirements")
    pr = bot["prefs"]
    location = ", ".join(pr["localities"]) or pr["zone"] or ("Anywhere in Delhi" if pr["open_to_all_delhi"] else "—")
    st.markdown(f"""
| | |
|---|---|
| **Purpose** | {(pr['transaction_type'] or '—').title()} |
| **Budget** | {fmt_budget(pr)} |
| **Location** | {location} |
| **BHK** | {pr['bhk'] or '—'} |
| **Property type** | {pr['property_type'] or '—'} |
| **Furnishing** | {pr['furnishing'] or '—'} |
| **Amenities** | {', '.join(pr['amenities']) or '—'} |
| **Other** | {pr['other_preferences'] or '—'} |
""")

    with st.expander("✏️ Update requirements"):
        with st.form("edit_prefs"):
            tx = st.selectbox("Purpose", ["—", "buy", "rent"],
                              index=["—", "buy", "rent"].index(pr["transaction_type"] or "—"))
            budget = st.number_input("Max budget (₹; rent = per month)", min_value=0, step=100000 if tx != "rent" else 5000,
                                     value=int(pr["max_budget"] or 0))
            locs = st.multiselect("Localities", sorted(LOCALITY_ZONES), default=pr["localities"])
            zone = st.selectbox("Or zone", ["—"] + ZONES, index=(["—"] + ZONES).index(pr["zone"] or "—"))
            bhk = st.selectbox("BHK", ["—", 1, 2, 3, 4], index=["—", 1, 2, 3, 4].index(pr["bhk"] or "—"))
            if st.form_submit_button("Save & search"):
                pr["transaction_type"] = None if tx == "—" else tx
                pr["max_budget"] = budget or None
                pr["localities"], pr["zone"] = locs, (None if locs or zone == "—" else zone)
                pr["bhk"] = None if bhk == "—" else bhk
                st.session_state.pending = "Show me properties matching my updated requirements."
                st.rerun()

    if len(bot["last_results"]) >= 2:
        st.subheader("⚖️ Compare two properties")
        labels = [f"#{i} {p['title']}" for i, p in enumerate(bot["last_results"], 1)]
        pick = st.multiselect("Pick two", labels, max_selections=2)
        if len(pick) == 2 and st.button("Compare"):
            a, b = (int(x.split()[0][1:]) for x in pick)
            st.session_state.pending = f"Compare property #{a} and #{b}."
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.bot = new_state()
        st.session_state.messages = []
        st.rerun()
    st.caption((f"🟢 AI mode: {provider_label()}" if llm_available() else
                "🟡 Offline mode: set GEMINI_API_KEY in .env for full AI conversations") +
               f" · {len(bot['shown_ids'])} properties shown · {len(bot['rejected_ids'])} rejected")
    st.caption("Data: synthetic Delhi listings for demo (schema modelled on 99acres). Not real listings.")


# ---------------------------------------------------------------- main
st.markdown("<p class='pa-title'>🏠 PropAssist AI</p>"
            "<p class='pa-sub'>Your intelligent Delhi property discovery assistant</p>", unsafe_allow_html=True)

if not st.session_state.messages:
    with st.chat_message("assistant", avatar="🏠"):
        st.markdown("Namaste! I'm PropAssist, your Delhi property consultant. Tell me what you're looking for - "
                    "buy or rent, budget, area, BHK - and I'll find matching homes.")
    st.markdown("**Try asking:**")
    suggestions = ["I want a 2 BHK in Delhi under 80 lakhs",
                   "Spacious, peaceful family home in South Delhi",
                   "Rent a furnished apartment in South Delhi under 60k",
                   "3 BHK in Dwarka with parking under 1.5 crore"]
    cols = st.columns(len(suggestions))
    for col, s in zip(cols, suggestions):
        if col.button(s, use_container_width=True):
            st.session_state.pending = s
            st.rerun()

for m in st.session_state.messages:
    render_message(m)

prompt = st.chat_input("Describe your ideal home...") or st.session_state.pop("pending", None)
if prompt:
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)
    with st.chat_message("assistant", avatar="🏠"):
        with st.spinner("Understanding your needs and searching Delhi listings..."):
            turn = handle_turn(prompt, bot)
        reply = st.write_stream(generate(prompt, bot, turn))
        if turn["compare"]:
            st.markdown("**Side-by-side comparison**")
            st.table(compare_table(turn["compare"]))
        elif turn["results"]:
            render_results(turn["results"])
    bot["history"] += [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
    st.session_state.messages.append({"role": "assistant", "content": reply, "results": turn["results"],
                                      "compare": turn["compare"]})
    st.rerun()  # refresh sidebar requirements

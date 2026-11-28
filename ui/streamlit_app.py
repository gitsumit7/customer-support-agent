"""Streamlit front-end
 - 💬 Customer chat     : live agent steps, typing effect, sources, feedback, smart suggestions, live notifications
 - 📚 Knowledge base    : Q&A with citations, add/remove help articles (agent uses them instantly)
 - 🛠️ Support console   : auto-refreshing metrics, refund approvals, conversations, tickets, analytics
Run: streamlit run ui/streamlit_app.py   (the API must be running)"""
import json
import os
import time
import uuid

import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="NovaMart Support", page_icon="🛒", layout="wide")

# Older Streamlit without st.fragment: fall back to a normal (non-auto-refreshing) function.
fragment = getattr(st, "fragment", None) or (lambda *a, **k: (lambda f: f))


def _stretch_kwargs() -> dict:
    """Full-width buttons on both new ('width') and older ('use_container_width') Streamlit versions."""
    import inspect
    try:
        params = inspect.signature(st.button).parameters
    except (TypeError, ValueError):
        params = {}
    return {"width": "stretch"} if "width" in params else {"use_container_width": True}


STRETCH = _stretch_kwargs()

st.markdown("""
<style>
.block-container {max-width: 1150px; padding-top: 2rem; padding-bottom: 6rem;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:600;}
.pill-ok {background:rgba(34,197,94,.15); color:#22c55e;}
.pill-bad {background:rgba(239,68,68,.15); color:#ef4444;}
.src {display:inline-block; margin:4px 6px 0 0; padding:2px 9px; border-radius:8px; font-size:0.75rem;
      border:1px solid rgba(128,128,128,.35); opacity:.85;}
.meta {font-size:0.75rem; opacity:.6;}
div[data-testid="stChatMessage"] {border-radius: 14px;}
@media (max-width: 640px) {
  .block-container {padding-left: .6rem; padding-right: .6rem; padding-top: 1rem;}
  h1 {font-size: 1.6rem !important;}
  div[data-testid="stMetricValue"] {font-size: 1.2rem;}
}
</style>""", unsafe_allow_html=True)

STATUS_ICON = {"placed": "🆕", "processing": "⚙️", "shipped": "🚚", "out_for_delivery": "🛵", "delivered": "✅",
               "cancelled": "❌", "return_initiated": "↩️"}


# =============================================================================== API helpers
def api(method: str, path: str, quiet: bool = False, **kw):
    timeout = kw.pop("timeout", 30)
    try:
        r = requests.request(method, f"{API}{path}", timeout=timeout, **kw)
        if r.status_code >= 400:
            detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
            if not quiet:
                st.error(f"{detail}")
            return None
        return r.json()
    except requests.ConnectionError:
        if not quiet:
            st.error(f"Cannot reach the API at {API}. Start it with:  `uvicorn app.api:app --reload`")
        return None
    except requests.RequestException as exc:
        if not quiet:
            st.error(f"API error on {path}: {exc}")
        return None


@st.cache_data(ttl=60, show_spinner=False)
def llm_health(nonce: int = 0):
    return api("GET", "/health/llm", quiet=True, params={"refresh": bool(nonce)}, timeout=60)


def stream_chat(customer_id: str, session_id: str, message: str):
    """Yield NDJSON events from /chat/stream."""
    try:
        with requests.post(f"{API}/chat/stream", json={"customer_id": customer_id, "session_id": session_id,
                                                       "message": message}, stream=True, timeout=180) as r:
            if r.status_code >= 400:
                yield {"type": "error", "message": r.text}
                return
            for line in r.iter_lines(decode_unicode=True):
                if line:
                    yield json.loads(line)
    except requests.RequestException as exc:
        yield {"type": "error", "message": f"Cannot reach the API: {exc}"}


def typing_effect(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.012)


def llm_status_sidebar():
    if "health_nonce" not in st.session_state:
        st.session_state.health_nonce = 0
    h = llm_health(st.session_state.health_nonce)
    if h is None:
        st.sidebar.markdown('<span class="pill pill-bad">● API offline</span>', unsafe_allow_html=True)
    elif h.get("ok"):
        st.sidebar.markdown(f'<span class="pill pill-ok">● AI online</span> <span class="meta">{h["model"]} · '
                            f'{h["latency_ms"]} ms</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="pill pill-bad">● AI offline (limited mode)</span>', unsafe_allow_html=True)
    if st.sidebar.button("↻ Recheck AI"):
        st.session_state.health_nonce += 1
        llm_health.clear()
        st.rerun()
    return h


def llm_problem_banner(h):
    if h and not h.get("ok"):
        with st.container(border=True):
            st.markdown("**⚠️ The AI model is not reachable, so the assistant is in limited mode** "
                        "(it can still show order status and help articles, but cannot take actions).")
            st.code(h.get("error", "unknown error"), language=None)
            st.caption("Fix it in `.env`, restart the API, then click ↻ Recheck AI. "
                       "Step-by-step check: `python -m scripts.check_llm`")


page = st.sidebar.radio("View", ["💬 Customer chat", "📚 Knowledge base", "🛠️ Support console"])
health = llm_status_sidebar()
st.sidebar.divider()


# =============================================================================== customer chat
def suggestions_for(orders: list[dict]) -> list[str]:
    """Suggestions built from the customer's real orders, so every demo login feels different."""
    out = []
    for o in orders:
        item = o["items"].split(" x")[0]
        if o["status"] in ("shipped", "out_for_delivery"):
            out.append(f"Where is my {item}?")
        elif o["status"] in ("placed", "processing"):
            out.append(f"Cancel order {o['order_id']}, I ordered it by mistake")
        elif o["status"] == "delivered":
            out.append(f"My {item} ({o['order_id']}) arrived damaged, I want a refund")
    out += ["How long do UPI refunds take?", "Is delivery free?", "I want to talk to a human"]
    seen, unique = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique[:6]


def send_feedback(idx: int, rating: int):
    msg = st.session_state.history[idx]
    res = api("POST", "/feedback", json={"conversation_id": msg["meta"]["conversation_id"],
                                         "customer_id": st.session_state.customer_id, "rating": rating})
    if res:
        msg["meta"]["rating"] = rating


def render_assistant_meta(idx: int, meta: dict):
    if meta.get("sources"):
        chips = "".join(f'<span class="src">📄 {s["source"].rsplit(".", 1)[0].replace("_", " ")} › {s["section"]}</span>'
                        for s in meta["sources"][:4])
        st.markdown(chips, unsafe_allow_html=True)
    if meta.get("degraded"):
        st.caption("⚠️ Limited mode: answered without the AI model")
    cols = st.columns([1, 1, 10])
    if meta.get("conversation_id"):
        rating = meta.get("rating")
        if rating is None:
            cols[0].button("👍", key=f"up{idx}", on_click=send_feedback, args=(idx, 1), help="Helpful")
            cols[1].button("👎", key=f"down{idx}", on_click=send_feedback, args=(idx, -1), help="Not helpful")
        else:
            cols[0].caption("👍 Thanks!" if rating == 1 else "👎 Noted")
    with cols[2].expander(f"Agent trace · {meta.get('intent') or '-'} · {meta.get('latency_ms', 0)} ms"):
        if meta.get("pii_masked"):
            st.warning(f"Sensitive data hidden: {', '.join(sorted(set(meta['pii_masked'])))}")
        if meta.get("blocked"):
            st.error("Blocked by input guardrail")
        if meta.get("error"):
            st.code(meta["error"], language=None)
        for a in meta.get("actions", []):
            st.markdown(f"{'✅' if a['ok'] else '⚠️'} `{a['tool']}` {a['args']}  \n{a['summary']}")
        if not (meta.get("actions") or meta.get("error") or meta.get("blocked")):
            st.caption("Answered directly, no tools needed.")


@fragment(run_every=10)
def live_notifications(customer_id: str):
    """Polls every 10 s, so an approval in the support console shows up here without refreshing."""
    for note in api("GET", f"/customers/{customer_id}/notifications", quiet=True) or []:
        st.session_state.notes.append(note["message"])
        st.toast(note["message"], icon="🔔")
    for note in st.session_state.notes[-3:]:
        st.success(f"🔔 {note}")


def chat_page():
    customers = api("GET", "/customers") or []
    if not customers:
        st.stop()
    labels = {f"{c['name']} ({c['customer_id']}, {c['tier']})": c for c in customers}
    customer = labels[st.sidebar.selectbox("Logged in as (demo)", list(labels))]
    customer_id = customer["customer_id"]

    new_conversation = st.sidebar.button("➕ New conversation")
    if st.session_state.get("customer_id") != customer_id or new_conversation:
        st.session_state.customer_id = customer_id
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.history = []
        st.session_state.notes = []

    orders = (api("GET", f"/customers/{customer_id}/orders") or {"orders": []})["orders"]
    with st.sidebar.expander("📦 My orders", expanded=True):
        for o in orders:
            st.markdown(f"{STATUS_ICON.get(o['status'], '•')} **{o['order_id']}** · {o['items']}  \n"
                        f"<span class='meta'>₹{o['total_amount']:,.0f} · {o['status'].replace('_', ' ')}</span>",
                        unsafe_allow_html=True)

    st.title("🛒 NovaMart Support")
    st.caption("AI assistant that can track orders, answer policy questions, cancel orders and process refunds. "
               "Large refunds are reviewed by a human.")
    llm_problem_banner(health)
    live_notifications(customer_id)

    if not st.session_state.history:
        with st.chat_message("assistant"):
            st.markdown(f"Hi **{customer['name'].split()[0]}**! 👋 I'm Nova. How can I help you today?")
            sugg = suggestions_for(orders)
            cols = st.columns(2)
            for i, s in enumerate(sugg):
                if cols[i % 2].button(s, key=f"sugg{i}", **STRETCH):
                    st.session_state.pending = s
                    st.rerun()

    for idx, msg in enumerate(st.session_state.history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                render_assistant_meta(idx, msg["meta"])

    prompt = st.chat_input("Ask about an order, refund, delivery…") or st.session_state.pop("pending", None)
    if not prompt:
        return

    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        final, steps = None, 0
        with st.status("Nova is working on it…", expanded=True) as status:
            for ev in stream_chat(customer_id, st.session_state.session_id, prompt):
                if ev["type"] == "status":
                    steps += 1
                    status.write(ev["label"])
                elif ev["type"] == "tool":
                    steps += 1
                    status.write(f"{ev['label']} {'✅' if ev['ok'] else '⚠️'}  \n<span class='meta'>{ev['summary']}</span>",
                                 unsafe_allow_html=True)
                elif ev["type"] == "final":
                    final = ev
                elif ev["type"] == "error":
                    status.update(label="Something went wrong", state="error")
                    st.error(ev["message"])
            if final:
                status.update(label=f"Done · {steps} steps · {final['latency_ms'] / 1000:.1f}s",
                              state="error" if final.get("error") else "complete", expanded=False)
        if final:
            st.write_stream(typing_effect(final["reply"]))
            st.session_state.history.append({"role": "assistant", "content": final["reply"], "meta": final})
            if final.get("error"):
                llm_health.clear()  # refresh the status pill
        else:
            st.session_state.history.append({"role": "assistant",
                                             "content": "⚠️ I couldn't get a reply from the server. Please try again."})
    st.rerun()  # refresh orders in the sidebar (refund/cancel may have changed them) and show feedback buttons


# =============================================================================== knowledge base
def delete_doc(name: str):
    if api("DELETE", f"/kb/documents/{name}"):
        st.toast(f"Deleted {name}", icon="🗑️")


def kb_page():
    st.title("📚 Knowledge base")
    st.caption("Ask questions answered only from NovaMart's help articles, with citations. "
               "Add a new article and the chat assistant can use it immediately.")
    llm_problem_banner(health)

    ask_tab, docs_tab = st.tabs(["❓ Ask a question", "🗂️ Manage articles"])
    with ask_tab:
        examples = ["How long do card refunds take?", "Can I return opened cosmetics?",
                    "What does NovaMart Plus cost?", "EMI kaise milega?"]
        cols = st.columns(len(examples))
        for i, ex in enumerate(examples):
            if cols[i].button(ex, key=f"ex{i}", **STRETCH):
                st.session_state.kb_q = ex
                st.session_state.kb_auto = True
        with st.form("ask", clear_on_submit=False):
            q = st.text_input("Your question", key="kb_q", placeholder="e.g. What happens after 3 failed delivery attempts?")
            submitted = st.form_submit_button("Ask", type="primary")
        submitted = submitted or st.session_state.pop("kb_auto", False)
        if submitted and q.strip():
            with st.spinner("Searching help articles…"):
                res = api("POST", "/kb/ask", json={"question": q}, timeout=90)
            if res:
                if res.get("degraded"):
                    st.warning("AI model unavailable: showing the best matching article instead.")
                with st.container(border=True):
                    st.markdown(res["answer"])
                if res["sources"]:
                    st.markdown("**Sources**")
                    for s in res["sources"]:
                        badge = "✅ cited" if s.get("cited") else ""
                        score = f" · relevance {s['score']}" if s.get("score") is not None else ""
                        with st.expander(f"[{s['n']}] {s['source']} › {s['section']}{score} {badge}"):
                            st.markdown(s["text"])

    with docs_tab:
        docs = api("GET", "/kb/documents") or []
        st.markdown(f"**{len(docs)} articles · {sum(d['chunks'] for d in docs)} searchable sections**")
        for d in docs:
            c1, c2, c3 = st.columns([6, 2, 1])
            c1.markdown(f"📄 **{d['name']}**")
            c2.caption(f"{d['chunks']} sections · {d['size_bytes'] / 1000:.1f} KB")
            c3.button("🗑️", key=f"del_{d['name']}", on_click=delete_doc, args=(d["name"],), help="Delete")

        st.divider()
        st.subheader("Add an article")
        st.caption("Tip: use `# Title` and `## Section` headings in Markdown so each section is searchable on its own.")
        upload = st.file_uploader("Upload a .md or .txt file", type=["md", "txt"])
        with st.expander("…or write one here"):
            name = st.text_input("File name", value="festive_sale_faq.md")
            body = st.text_area("Content", height=220, value=(
                "# Festive Sale FAQ\n\n## Sale dates\nThe NovaMart Festive Sale runs from 1 to 7 December. "
                "Plus members get early access 24 hours before.\n\n## Bank offers\n"
                "10% instant discount up to ₹1,500 on HDFC and ICICI credit cards, on orders above ₹5,000."))
        if st.button("➕ Add to knowledge base", type="primary"):
            payload = ({"filename": upload.name, "content": upload.getvalue().decode("utf-8", errors="ignore")}
                       if upload else {"filename": name, "content": body})
            res = api("POST", "/kb/documents", json=payload, timeout=180)
            if res:
                st.success(f"Added **{res['name']}** ({res['chunks']} sections; {res['index']}). "
                           "Try asking the chat about it now!")


# =============================================================================== support console
def decide(refund_id: int, decision: str):
    note = st.session_state.get(f"note{refund_id}", "")
    reviewer = st.session_state.get("reviewer", "Support Lead")
    if api("POST", f"/admin/refunds/{refund_id}/decision", json={"decision": decision, "reviewer": reviewer, "note": note}):
        st.toast(f"Refund #{refund_id} {decision}d · customer notified", icon="✅" if decision == "approve" else "❌")


def console_body():
    m = api("GET", "/admin/metrics")
    if m:
        row1, row2 = st.columns(4), st.columns(4)
        row1[0].metric("Messages", m["total_messages"])
        row1[1].metric("Automation rate", f"{m['automation_rate']:.0%}")
        row1[2].metric("Satisfaction", f"{m['satisfaction_rate']:.0%}" if m["satisfaction_rate"] is not None else "–",
                       help=f"{m['feedback_count']} ratings")
        row1[3].metric("Avg latency", f"{m['avg_latency_ms'] / 1000:.1f}s")
        row2[0].metric("Auto refunds", m["auto_refunds"])
        row2[1].metric("Pending approvals", m["pending_approvals"])
        row2[2].metric("Open tickets", m["open_tickets"])
        row2[3].metric("Limited-mode replies", m["degraded_replies"], help="Answered without the LLM")

    approvals, convs, tickets_tab, analytics = st.tabs(["💸 Approvals", "💬 Conversations", "🎫 Tickets", "📈 Analytics"])
    with approvals:
        pending = api("GET", "/admin/refunds", params={"status": "pending_approval"}) or []
        if not pending:
            st.info("No refunds waiting. Ask the chat for a refund above ₹2,000 (e.g. smartwatch NM1002) to see one here.")
        for r in pending:
            with st.container(border=True):
                st.markdown(f"**Refund #{r['refund_id']}** · {r['customer_name']} · order `{r['order_id']}` · "
                            f"**₹{r['amount']:,.0f}**  \nReason: {r['reason']}")
                st.text_input("Note to customer (optional)", key=f"note{r['refund_id']}")
                a, b, _ = st.columns([1, 1, 4])
                a.button("✅ Approve", key=f"ap{r['refund_id']}", on_click=decide, args=(r["refund_id"], "approve"),
                         type="primary", **STRETCH)
                b.button("❌ Reject", key=f"rj{r['refund_id']}", on_click=decide, args=(r["refund_id"], "reject"),
                         **STRETCH)
        history = [r for r in (api("GET", "/admin/refunds") or []) if r["status"] != "pending_approval"]
        if history:
            st.caption("Decided refunds")
            st.dataframe(pd.DataFrame(history)[["refund_id", "customer_name", "order_id", "amount", "status",
                                                "decided_by", "reason"]], hide_index=True)

    with convs:
        rows = api("GET", "/admin/conversations", params={"limit": 100}) or []
        if rows:
            df = pd.DataFrame(rows)
            f1, f2 = st.columns(2)
            if f1.toggle("Only 👎 feedback"):
                df = df[df["rating"] == -1]
            if f2.toggle("Only errors / limited mode"):
                df = df[(df["degraded"] == 1) | df["error"].notna()]
            df["rating"] = df["rating"].map({1: "👍", -1: "👎"}).fillna("")
            st.dataframe(df[["id", "created_at", "customer_name", "intent", "sentiment", "user_message", "agent_reply",
                             "rating", "escalated", "degraded", "latency_ms", "error"]], hide_index=True)
        else:
            st.info("No conversations yet.")

    with tickets_tab:
        t = api("GET", "/admin/tickets") or []
        if t:
            st.dataframe(pd.DataFrame(t)[["ticket_id", "customer_name", "order_id", "subject", "priority", "status",
                                          "source", "created_at"]], hide_index=True)
        else:
            st.info("No tickets yet.")

    with analytics:
        if m and m["intents"]:
            c1, c2 = st.columns(2)
            c1.markdown("**Messages by intent**")
            c1.bar_chart(pd.Series(m["intents"], name="messages"))
            if m["tool_usage"]:
                c2.markdown("**Tool calls**")
                c2.bar_chart(pd.Series(m["tool_usage"], name="calls"))
        else:
            st.info("Chat with the assistant to see analytics.")
    st.caption(f"Last updated {time.strftime('%H:%M:%S')}")


console_live = fragment(run_every=15)(console_body)
console_static = fragment()(console_body)


def console_page():
    st.title("🛠️ Support console")
    llm_problem_banner(health)
    c1, c2 = st.columns([3, 1])
    c1.text_input("Reviewer name", value="Support Lead", key="reviewer")
    auto = c2.toggle("Auto-refresh (15s)", value=True)
    (console_live if auto else console_static)()


if page == "💬 Customer chat":
    chat_page()
elif page == "📚 Knowledge base":
    kb_page()
else:
    console_page()

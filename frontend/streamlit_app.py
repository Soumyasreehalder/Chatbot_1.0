
# frontend/streamlit_app.py

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

import os
import requests
import streamlit as st

st.set_page_config(page_title="Proactive Issue Assistant", page_icon="🧭", layout="centered")

# --------------------------------------
# Environment defaults (override via .env or system env)
# --------------------------------------
DEFAULT_INCIDENT_URL = os.getenv("FLASK_PROCESS_URL", "http://localhost:5000/process-incident")
DEFAULT_SOP_CHAT_URL = os.getenv("FASTAPI_CHAT_URL", "http://localhost:8000/chat")

# --------------------------------------
# Session state init (safe defaults)
# --------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "initialized" not in st.session_state:
    st.session_state.initialized = False
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "selected_service" not in st.session_state:
    st.session_state.selected_service = "Incident Solution"
if "sop_session_id" not in st.session_state:
    st.session_state.sop_session_id = None

# --------------------------------------
# Header
# --------------------------------------
st.title("🧭 Proactive Issue Assistant")
st.caption("Choose a backend and describe your issue. I’ll search incidents or SOP and try to give you ans accordingly.")

# --------------------------------------
# Sidebar: Backend selector and endpoints (with explicit keys)
# --------------------------------------
with st.sidebar:
    st.header("Backend Selection")

    service = st.selectbox(
        "Choose backend service",
        ["Incident Solution", "SOP-based Solution"],
        index=0 if st.session_state.selected_service == "Incident Solution" else 1,
        help="Select which backend will handle your next operation.",
        key="service_choice",
    )

    # If user changes selection, reset chat/session to avoid mixing contexts
    if service != st.session_state.selected_service:
        st.session_state.selected_service = service
        st.session_state.messages = []
        st.session_state.last_result = None
        st.session_state.initialized = False
        st.session_state.sop_session_id = None
        st.rerun()

    st.divider()
    if service == "Incident Solution":
        st.text_input(
            "Incident matcher endpoint",
            value=DEFAULT_INCIDENT_URL,
            key="incident_url",
            help="Flask endpoint: /process-incident"
        )
        st.write("Ensure your Flask service (incident_service.py) is running (default port 5000).")
    else:
        st.text_input(
            "SOP chat endpoint",
            value=DEFAULT_SOP_CHAT_URL,
            key="sop_chat_url",
            help="FastAPI endpoint: /chat"
        )
        st.write("Ensure your FastAPI RAG (rag_api.py) is running (default port 8000).")

    st.divider()
    st.markdown("**Tip:** Be specific—include device/app version, location, time, exact errors, and steps tried.")

# --------------------------------------
# Structured result renderer (Incident Solution response)
# --------------------------------------
def render_incident_result_block(data: dict):
    action = data.get("action", "unknown")
    sim = data.get("similarity_score", None)

    st.markdown(f"**Action:** `{action}`" + (f" • **Similarity:** `{sim}`" if sim is not None else ""))

    # Strong match – show resolution and closest match details
    if action == "close":
        rn = data.get("resolution_note", "")
        if rn:
            st.markdown("**Suggested resolution (from known incident):**")
            st.code(rn)

        cands = data.get("top_similar_incidents", []) or []
        if cands:
            st.markdown("**Closest match details:**")
            for i, inc in enumerate(cands, start=1):
                st.markdown(
                    f"**#{i}** • Incident ID: `{inc.get('Incident ID', 'Unknown')}` • "
                    f"Similarity: `{inc.get('Similarity Score', 'N/A')}`"
                )
                with st.expander(f"Details #{i}"):
                    st.write({
                        "Historical Short Description": inc.get("Historical Short Description", ""),
                        "Historical Description": inc.get("Historical Description", ""),
                        "Historical Worknote": inc.get("Historical Worknote", ""),
                        "Resolution Note": inc.get("Resolution Note", "")
                    })

    # Medium match – top candidate + other similar cases
    if action == "close_with_candidates":
        rn = data.get("resolution_note", "")
        if rn:
            st.markdown("**Top candidate resolution:**")
            st.code(rn)

        cands = data.get("top_similar_incidents", []) or []
        if cands:
            st.markdown("**Other similar cases:**")
            for i, inc in enumerate(cands, start=1):
                st.markdown(
                    f"**#{i}** • Incident ID: `{inc.get('Incident ID','Unknown')}` • "
                    f"Similarity: `{inc.get('Similarity Score','N/A')}`"
                )
                with st.expander(f"Details #{i}"):
                    st.write({
                        "Historical Short Description": inc.get("Historical Short Description", ""),
                        "Historical Description": inc.get("Historical Description", ""),
                        "Historical Worknote": inc.get("Historical Worknote", ""),
                        "Resolution Note": inc.get("Resolution Note", "")
                    })

    # Low match – guidance
    if action == "create_ticket":
        st.info(data.get("reason", "No strong match found in the historical dump."))
        st.markdown(
            "Try adding more details like **device/app version**, **location**, **time window**, "
            "**error codes/messages**, and **steps already tried**."
        )

def compose_incident_reply(data: dict) -> str:
    if "error" in data:
        return f"Oops! I couldn’t process your request.\n\n**Error:** {data['error']}"
    action = data.get("action", "")
    sim = data.get("similarity_score")
    if action == "close":
        msg = "I found a strong match in historical incidents."
        if sim is not None:
            msg += f" (similarity **{sim}**)"
        msg += " Check the resolution below."
        return msg
    if action == "close_with_candidates":
        msg = "I found some similar cases."
        if sim is not None:
            msg += f" (similarity **{sim}**)"
        msg += " Here’s the top candidate and other options."
        return msg
    if action == "create_ticket":
        return "I couldn’t find a close match. Try adding device, location, time, error codes, and steps tried."
    return "Here’s what I found based on your input."

# --------------------------------------
# SOP-based Solution renderer
# --------------------------------------
def render_sop_result_block(resp: dict):
    """
    Expected SOP response shape:
      {
        "answer": str,
        "session_id": str,
        "history": List[{"role": "...", "content": "..."}]
      }
    """
    answer = resp.get("answer", "")
    sess = resp.get("session_id", "")
    history = resp.get("history", []) or []

    if answer:
        st.markdown("**Assistant answer:**")
        st.write(answer)

    if sess:
        st.caption(f"Session ID: `{sess}`")

    if history:
        st.markdown("**Conversation (latest first):**")
        for i, m in enumerate(reversed(history[-10:]), start=1):
            st.markdown(f"- **{m.get('role','unknown')}:** {m.get('content','')}")

# --------------------------------------
# Welcome message
# --------------------------------------
if not st.session_state.initialized:
    intro = (
        "Hi! I’m your Proactive Issue Assistant. "
        "Choose **Incident Solution** to search historical incidents, or **SOP-based Solution** to use RAG over SOP PDFs."
    )
    st.session_state.messages.append({"role": "assistant", "content": intro})
    st.session_state.initialized = True

# --------------------------------------
# Show chat history
# --------------------------------------
st.subheader("Chat")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        # Structured blocks
        if msg["role"] == "assistant" and isinstance(msg["content"], dict):
            # Detect which structured data this is
            if "action" in msg["content"]:
                render_incident_result_block(msg["content"])
            elif "answer" in msg["content"] and "session_id" in msg["content"]:
                render_sop_result_block(msg["content"])
            else:
                st.write(msg["content"])
        else:
            st.write(msg["content"])

# --------------------------------------
# Chat input
# --------------------------------------
user_prompt = st.chat_input("Describe your issue or ask a SOP question...")
if user_prompt is not None:
    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    text = (user_prompt or "").strip()

    # Handle greetings locally
    if text.lower() in {"hi", "hello", "hey"}:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "Hello! 👋 Choose a backend in the sidebar and tell me what’s going on."
        })
        st.rerun()
    elif not text:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "Looks like the message is empty. Please describe the issue in plain text."
        })
        st.rerun()
    else:
        # Branch by backend selection
        try:
            if st.session_state.selected_service == "Incident Solution":
                # Incident backend expects concatenated text fields; keep short_description/work_notes empty
                body = {
                    "short_description": "",
                    "description": text,
                    "work_notes": ""
                }
                incident_url = st.session_state.get("incident_url") or DEFAULT_INCIDENT_URL

                resp = requests.post(incident_url, json=body, timeout=60)
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except ValueError:
                        data = {"error": "Invalid JSON from matcher."}
                else:
                    data = {"error": f"{resp.status_code}: {resp.text}"}

                st.session_state.last_result = data
                # Conversational reply
                st.session_state.messages.append({"role": "assistant", "content": compose_incident_reply(data)})
                # Structured block
                if isinstance(data, dict):
                    st.session_state.messages.append({"role": "assistant", "content": data})
                st.rerun()

            else:
                # SOP-based backend: FastAPI /chat expects {"session_id": Optional[str], "message": str}
                payload = {"session_id": st.session_state.get("sop_session_id"), "message": text}
                sop_chat_url = st.session_state.get("sop_chat_url") or DEFAULT_SOP_CHAT_URL

                resp = requests.post(sop_chat_url, json=payload, timeout=360)
                if resp.status_code == 200:
                    try:
                        data = resp.json()  # {"answer":..., "session_id":..., "history":[...]}
                    except ValueError:
                        data = {"error": "Invalid JSON from SOP chat."}
                else:
                    data = {"error": f"{resp.status_code}: {resp.text}"}

                st.session_state.last_result = data
                 
                # Track SOP session id for continuity
                if isinstance(data, dict) and "session_id" in data:
                    st.session_state.sop_session_id = data["session_id"]

                # Show assistant text and structured block
                if isinstance(data, dict):
                    ans = data.get("answer", "")
                    if ans:
                        st.session_state.messages.append({"role": "assistant", "content": ans})
                    st.session_state.messages.append({"role": "assistant", "content": data})

                st.rerun()

        except requests.exceptions.RequestException as e:
            err = {"error": str(e)}
            st.session_state.last_result = err
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Couldn’t reach the selected backend. Details: {e}"
            })
            st.rerun()

# --------------------------------------
# Utilities
# --------------------------------------
st.divider()
if st.button("Clear chat"):
    st.session_state.messages = []
    st.session_state.last_result = None
    st.session_state.initialized = False
    st.session_state.sop_session_id = None
    st.rerun()

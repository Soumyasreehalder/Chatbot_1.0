
# frontend/streamlit_app.py

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

import os
import json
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
st.caption("Describe your issue and get a structured, trimmed assistant answer.")

# --------------------------------------
# Sidebar: Backend selector and endpoints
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
        st.write("Ensure your Incident CSV matcher is running (default port 5000).")
    else:
        st.text_input(
            "SOP chat endpoint",
            value=DEFAULT_SOP_CHAT_URL,
            key="sop_chat_url",
            help="Flask RAG endpoint: /chat"
        )
        st.write("Ensure your SOP RAG backend (rag_api.py) is running (default port 8000).")

    st.divider()
    st.markdown("**Tip:** Include device/app version, location, time window, exact errors, and steps tried.")

# --------------------------------------
# Structured result renderers
# --------------------------------------
def render_incident_result_block(data: dict):
    action = data.get("action", "unknown")
    sim = data.get("similarity_score", None)
    st.markdown(f"**Action:** `{action}`" + (f" • **Similarity:** `{sim}`" if sim is not None else ""))

    if action == "close":
        rn = data.get("resolution_note", "")
        if rn:
            st.markdown("**Suggested resolution:**")
            st.code(rn)

        cands = data.get("top_similar_incidents", []) or []
        if cands:
            st.markdown("**Closest match details:**")
            for i, inc in enumerate(cands, start=1):
                st.markdown(
                    f"**#{i}** • Incident ID: `{inc.get('Incident ID', 'Unknown')}` • Similarity: `{inc.get('Similarity Score', 'N/A')}`"
                )
                with st.expander(f"Details #{i}"):
                    st.write({
                        "Historical Short Description": inc.get("Historical Short Description", ""),
                        "Historical Description": inc.get("Historical Description", ""),
                        "Historical Worknote": inc.get("Historical Worknote", ""),
                        "Resolution Note": inc.get("Resolution Note", "")
                    })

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
                    f"**#{i}** • Incident ID: `{inc.get('Incident ID','Unknown')}` • Similarity: `{inc.get('Similarity Score','N/A')}`"
                )
                with st.expander(f"Details #{i}"):
                    st.write({
                        "Historical Short Description": inc.get("Historical Short Description", ""),
                        "Historical Description": inc.get("Historical Description", ""),
                        "Historical Worknote": inc.get("Historical Worknote", ""),
                        "Resolution Note": inc.get("Resolution Note", "")
                    })

    if action == "create_ticket":
        st.info(data.get("reason", "No strong match found in the historical dump."))
        st.markdown("Try adding device/app version, location, time, error codes, and steps already tried.")

def render_sop_answer_only(resp: dict):
    """
    Trimmed SOP response shape:
      { "answer": { "issue_category": str, "symptom": str, "root_cause": str, "solution_steps": [str] } }
    """
    answer = resp.get("answer", {})
    if not isinstance(answer, dict):
        try:
            answer = json.loads(answer)
        except Exception:
            answer = {"issue_category": "unknown", "symptom": "unknown", "root_cause": "unknown", "solution_steps": ["unknown"]}

    st.markdown("**Assistant answer (trimmed):**")
    st.json({
        "issue_category": answer.get("issue_category", "unknown"),
        "symptom": answer.get("symptom", "unknown"),
        "root_cause": answer.get("root_cause", "unknown"),
        "solution_steps": answer.get("solution_steps", ["unknown"]),
    })

# --------------------------------------
# No intro message (trimmed UI)
# --------------------------------------
if not st.session_state.initialized:
    st.session_state.initialized = True  # start clean

# --------------------------------------
# Show chat history
# --------------------------------------
st.subheader("Chat")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and isinstance(msg["content"], dict):
            if "action" in msg["content"]:
                render_incident_result_block(msg["content"])
            elif "answer" in msg["content"]:
                render_sop_answer_only(msg["content"])
            else:
                st.write(msg["content"])
        else:
            st.write(msg["content"])

# --------------------------------------
# Chat input
# --------------------------------------
user_prompt = st.chat_input("Describe your issue...")
if user_prompt is not None:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    text = (user_prompt or "").strip()

    if text.lower() in {"hi", "hello", "hey"}:
        st.session_state.messages.append({"role": "assistant", "content": "Hi! Tell me your issue."})
        st.rerun()
    elif not text:
        st.session_state.messages.append({"role": "assistant", "content": "Please describe the issue."})
        st.rerun()
    else:
        try:
            if st.session_state.selected_service == "Incident Solution":
                body = {"short_description": "", "description": text, "work_notes": ""}
                incident_url = st.session_state.get("incident_url") or DEFAULT_INCIDENT_URL
                resp = requests.post(incident_url, json=body, timeout=60)
                data = resp.json() if resp.status_code == 200 else {"error": f"{resp.status_code}: {resp.text}"}
                st.session_state.last_result = data
                st.session_state.messages.append({"role": "assistant", "content": data})
                st.rerun()
            else:
                payload = {"session_id": st.session_state.get("sop_session_id"), "message": text}
                sop_chat_url = st.session_state.get("sop_chat_url") or DEFAULT_SOP_CHAT_URL
                resp = requests.post(sop_chat_url, json=payload, timeout=360)
                data = resp.json() if resp.status_code == 200 else {"error": f"{resp.status_code}: {resp.text}"}
                st.session_state.last_result = data
                # Track SOP session id (not shown in UI)
                if isinstance(data, dict) and "session_id" in data:
                    st.session_state.sop_session_id = data["session_id"]
                # Append only trimmed structured block
                if isinstance(data, dict):
                    st.session_state.messages.append({"role": "assistant", "content": data})
                st.rerun()
        except requests.exceptions.RequestException as e:
            err = {"error": str(e)}
            st.session_state.last_result = err
            st.session_state.messages.append({"role": "assistant", "content": f"Couldn’t reach backend. Details: {e}"})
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

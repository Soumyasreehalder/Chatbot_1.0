
"""
Flask wrapper for the RAG chat implementation (Mini LLM only).

Exposes:
 - POST /chat -> send message with optional session_id; returns assistant reply + history + top_similar_incidents
 - GET /history/<session_id> -> serialized chat history
 - POST /reset/<session_id> -> returns a new session_id (does not delete old session)

Adds:
 - Retrieval improvements (MMR + wider fetch then re-rank)
 - Context logging (preview)
 - JSON enforcement (escaped braces + post-processing)
 - Clean renderer for T5 (no anchor) + anti-repetition decoding
 - Top_k=3 similar incidents (cosine similarity + robust page parsing with normalization)
"""

from pathlib import Path
import os
import uuid
import logging
from typing import List, Tuple, Dict

from dotenv import load_dotenv, find_dotenv

from flask import Flask, request, jsonify
from flask_cors import CORS

# LangChain / LC imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    MessagesPlaceholder,
    HumanMessagePromptTemplate,
    ChatPromptTemplate,
)

# Mini LLM + embeddings (Hugging Face + ST)
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from sentence_transformers import SentenceTransformer

# Prefer new langchain-huggingface package; fallback to community if not installed
try:
    from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
except ImportError:
    from langchain_community.llms import HuggingFacePipeline
    from langchain_community.embeddings import HuggingFaceEmbeddings

import chromadb
import json
import re

# OCR & PDF (fallbacks)
OCR_AVAILABLE = False
try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
    tess_cmd = os.getenv("TESSERACT_CMD")
    if tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd
except Exception:
    OCR_AVAILABLE = False

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except Exception:
    PYMUPDF_AVAILABLE = False

# ----------------------------------------------------------------
# Load a SINGLE .env: prefer project root .env if present.
# ----------------------------------------------------------------
load_dotenv(find_dotenv())

# Resolve file-relative base (backend/sop)
BASE_DIR = Path(__file__).resolve().parent

# --- Flask app + logging ---
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s :: %(message)s")
logger = logging.getLogger("rag_api")

# --- Session store ---
chat_sessions: Dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str):
    if session_id not in chat_sessions:
        chat_sessions[session_id] = InMemoryChatMessageHistory()
    return chat_sessions.get(session_id)

def serialize_history(history_obj) -> List[dict]:
    msgs = []
    if history_obj is None:
        return msgs
    history_list = getattr(history_obj, "messages", history_obj)
    try:
        for m in history_list:
            role = getattr(m, "type", None) or getattr(m, "role", None) or getattr(m, "role_type", None)
            content = getattr(m, "content", None) or getattr(m, "text", None) or str(m)
            msgs.append({"role": role, "content": content})
    except Exception:
        return [{"role": "unknown", "content": str(history_obj)}]
    return msgs

# ----------------------------------------------------------------
# Paths: use env if provided; else defaults relative to backend/sop
# ----------------------------------------------------------------
raw_data_dir = os.environ.get("RAG_DATA_DIR")
if raw_data_dir:
    p = Path(raw_data_dir)
    DATA_DIR = (p if p.is_absolute() else (BASE_DIR / p)).resolve()
else:
    DATA_DIR = (BASE_DIR / "data" / "pdf_files").resolve()

raw_persist_dir = os.environ.get("CHROMA_PERSIST_DIR")
if raw_persist_dir:
    pp = Path(raw_persist_dir)
    PERSIST_DIR = (pp if pp.is_absolute() else (BASE_DIR / pp)).resolve()
else:
    PERSIST_DIR = (BASE_DIR / "chroma_db").resolve()

COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION", "kedb_pdf_collection")
RESET_CHROMADB = (os.environ.get("RESET_CHROMADB", "false").strip().lower() == "true")
TOP_K = int(os.getenv("TOP_K", "3"))

# Diagnostics
logger.info(f".env loaded from: {find_dotenv() or 'N/A'}")
logger.info(f"DATA_DIR resolved to: {DATA_DIR} (exists: {DATA_DIR.exists()})")
logger.info(f"PERSIST_DIR resolved to: {PERSIST_DIR} (exists: {PERSIST_DIR.exists()})")
logger.info(f"RESET_CHROMADB: {RESET_CHROMADB} | COLLECTION_NAME: {COLLECTION_NAME}")
logger.info(f"OCR_AVAILABLE: {OCR_AVAILABLE}, PYMUPDF_AVAILABLE: {PYMUPDF_AVAILABLE}")

# ----------------------------------------------------------------
# PDF loader with OCR fallback
# ----------------------------------------------------------------
def load_pdfs_with_ocr(data_dir: Path, min_text_chars: int = 40, ocr_dpi: int = 200) -> List[Document]:
    docs: List[Document] = []
    if not PYMUPDF_AVAILABLE:
        logger.warning("PyMuPDF is not available; cannot load PDFs.")
        return docs

    pdf_files = list(Path(data_dir).glob("**/*.pdf"))
    if not pdf_files:
        logger.warning(f"No PDFs found under: {data_dir}")
        return docs

    for pdf_path in pdf_files:
        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            logger.warning(f"Failed to open PDF {pdf_path}: {e}")
            continue

        for page_idx in range(len(doc)):
            try:
                page = doc.load_page(page_idx)
                text = page.get_text("text") or ""
                used_ocr = False

                if len(text.strip()) < min_text_chars and OCR_AVAILABLE:
                    try:
                        pix = page.get_pixmap(dpi=ocr_dpi)
                        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        ocr_text = pytesseract.image_to_string(img)
                        if ocr_text and len(ocr_text.strip()) >= min_text_chars:
                            text = ocr_text
                            used_ocr = True
                    except Exception as ocr_err:
                        logger.debug(f"OCR failed on {pdf_path.name} page {page_idx+1}: {ocr_err}")

                text = (text or "").strip()
                if not text:
                    continue

                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(pdf_path),
                            "page": page_idx + 1,
                            "ocr_used": used_ocr,
                        },
                    )
                )
            except Exception as e:
                logger.debug(f"Error processing {pdf_path.name} page {page_idx+1}: {e}")

        doc.close()
        logger.info(f"Loaded {sum(1 for d in docs if d.metadata.get('source') == str(pdf_path))} pages from {pdf_path.name}")

    logger.info(f"Total pages loaded into documents: {len(docs)}")
    return docs

# ----------------------------------------------------------------
# Load documents (with OCR fallback)
# ----------------------------------------------------------------
documents: List[Document] = []
try:
    documents = load_pdfs_with_ocr(DATA_DIR)
    logger.info(f"Loaded {len(documents)} document pages (with OCR fallback if needed).")
except Exception as e:
    logger.exception(f"Error during PDF load with OCR fallback: {e}")
    documents = []

# Page-level lookup for full-page parsing
PAGE_TEXT_BY_KEY: Dict[Tuple[str, int], str] = {}
for d in documents:
    src = d.metadata.get("source", "")
    page = d.metadata.get("page", 0)
    if src and page:
        PAGE_TEXT_BY_KEY[(src, page)] = d.page_content

# ----------------------------------------------------------------
# Mini LLM + Embeddings
# ----------------------------------------------------------------
MINI_LLM_MODEL = os.getenv("MINI_LLM_MODEL", "google/flan-t5-base")
MINI_LLM_MAX_LENGTH = int(os.getenv("MINI_LLM_MAX_LENGTH", "256"))
CONTEXT_MAX_CHARS = int(os.getenv("CONTEXT_MAX_CHARS", "1200"))

try:
    tokenizer = AutoTokenizer.from_pretrained(MINI_LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MINI_LLM_MODEL)
    gen_pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_length=MINI_LLM_MAX_LENGTH,
        num_beams=4,
        do_sample=False,
        clean_up_tokenization_spaces=True,
        no_repeat_ngram_size=3,
        early_stopping=True,
    )
    llm = HuggingFacePipeline(pipeline=gen_pipe)
    logger.info(f"Initialized Mini LLM: {MINI_LLM_MODEL}")
except Exception as e:
    logger.exception(f"Failed to initialize Mini LLM '{MINI_LLM_MODEL}': {e}")
    raise

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
try:
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    logger.info(f"Initialized embeddings: {EMBED_MODEL}")
except Exception as e:
    logger.exception(f"Failed to initialize embeddings '{EMBED_MODEL}': {e}")
    raise

# ----------------------------------------------------------------
# Split docs + Chroma (vector store)
# ----------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    separators=[" "],
)
text_chunks = text_splitter.split_documents(documents) if documents else []
logger.info(f"Text chunks created: {len(text_chunks)}")

# Initialize Chroma
try:
    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
except Exception as e:
    logger.exception(f"Chroma PersistentClient init failed: {e}")
    client = None

if client is not None:
    existing = []
    try:
        for c in client.list_collections():
            name = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
            if name:
                existing.append(name)
    except Exception as e:
        logger.warning(f"Could not list collections: {e}")

    if COLLECTION_NAME in existing and RESET_CHROMADB:
        try:
            client.delete_collection(name=COLLECTION_NAME)
            logger.info(f"Deleted existing collection: {COLLECTION_NAME}")
        except Exception as e:
            logger.warning(f"Failed to delete collection {COLLECTION_NAME}: {e}")

vector_store = None
if text_chunks:
    if RESET_CHROMADB:
        vector_store = Chroma.from_documents(
            documents=text_chunks,
            embedding=embeddings,
            persist_directory=str(PERSIST_DIR),
            collection_name=COLLECTION_NAME,
        )
    else:
        vector_store = Chroma(
            persist_directory=str(PERSIST_DIR),
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )

    try:
        count = getattr(vector_store._collection, "count", lambda: None)()
    except Exception:
        count = None

    logger.info(f"Vector store ready at: {PERSIST_DIR} with {count} vectors.")
else:
    logger.warning("No text chunks found; vector_store is None.")

retriever = None
if vector_store is not None:
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 2, "fetch_k": 8, "lambda_mult": 0.5})
else:
    logger.warning("Vector store not available; retriever is None.")

# ----------------------------------------------------------------
# Prompting chain (LCEL) — escape braces & stringify for HF pipeline
# ----------------------------------------------------------------
qa_lcel_system_prompt = """You are a helpful AI assistant.
Use ONLY the provided context to answer the user's question accurately.

Return ONLY one valid JSON object with these exact keys and types:

{{
  "issue_category": "string",
  "symptom": "string",
  "root_cause": "string",
  "solution_steps": ["string"]
}}

Strict rules:
- Output MUST be a single JSON object (no preface text, no suffix text, no comments).
- Do NOT include angle brackets (< or >) anywhere.
- Do NOT repeat any keys.
- If the context does not contain the answer, set all fields to "unknown".
- Begin immediately with '{{' and end with '}}'.

CONTEXT:
{context}

QUESTION:
{input}
"""

qa_lcel_prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(qa_lcel_system_prompt),
    MessagesPlaceholder("chat_history"),
    HumanMessagePromptTemplate.from_template("{input}")
])

def format_documents(documents: List[Document]) -> str:
    lines = []
    for doc in documents:
        src = doc.metadata.get("source", "")
        page = doc.metadata.get("page", "")
        ocr = doc.metadata.get("ocr_used", False)
        header = f"[Source: {Path(src).name} p.{page}{' OCR' if ocr else ''}]"
        lines.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(lines)

def _trim_text(text: str, max_chars: int) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    return text[:max_chars]

def _token_count(text: str) -> int:
    try:
        return len(tokenizer.encode(text))
    except Exception:
        return len(text.split())

def _rerank_with_embeddings(query: str, docs: List[Document], top_n: int = 4) -> List[Document]:
    try:
        q_emb = embeddings.embed_query(query)
        d_embs = embeddings.embed_documents([d.page_content for d in docs])
        import numpy as np
        sims = []
        for i, de in enumerate(d_embs):
            qn = np.linalg.norm(q_emb) or 1e-9
            dn = np.linalg.norm(de) or 1e-9
            sim = float(np.dot(q_emb, de) / (qn * dn))
            sims.append((sim, i))
        sims.sort(reverse=True, key=lambda x: x[0])
        selected = [docs[i] for _, i in sims[:top_n]]
        return selected
    except Exception as e:
        logger.debug(f"Re-rank failed, using original docs: {e}")
        return docs[:top_n]

class BuildPromptInputs(Runnable):
    def invoke(self, input, config=None, **kwargs):
        if isinstance(input, dict):
            user_text = input.get("input") or input.get("user") or ""
            chat_history = input.get("chat_history", None)
        else:
            user_text = input
            chat_history = None

        history_list = None
        if chat_history is not None:
            if hasattr(chat_history, "messages"):
                history_list = getattr(chat_history, "messages")
            else:
                history_list = chat_history
            if not isinstance(history_list, list):
                history_list = list(history_list)

        context = ""
        selected_docs: List[Document] = []
        if vector_store is not None:
            try:
                docs = vector_store.max_marginal_relevance_search(user_text, k=2, fetch_k=8, lambda_mult=0.5)
            except Exception:
                try:
                    docs = vector_store.similarity_search(user_text, k=4)
                except Exception:
                    docs = []

            if docs:
                selected_docs = _rerank_with_embeddings(user_text, docs, top_n=3)

        if selected_docs:
            context = format_documents(selected_docs)
            context = _trim_text(context, CONTEXT_MAX_CHARS)
        else:
            context = ""

        preview_len = min(len(context), 400)
        logger.info("Context preview:\n" + (context[:preview_len] + ("..." if len(context) > preview_len else "")))
        logger.info(f"Context tokens (approx): { _token_count(context) }")

        out = {"context": context, "input": user_text}
        if history_list is not None:
            out["chat_history"] = history_list
        return out

def _render_for_t5(chat_prompt_value):
    try:
        msgs = chat_prompt_value.to_messages()
    except Exception:
        msgs = getattr(chat_prompt_value, "messages", [])
    parts = [getattr(m, "content", str(m)) for m in msgs]
    rendered = "\n".join(parts).strip()
    logger.info(f"Final prompt tokens (approx): { _token_count(rendered) }")
    short = rendered[:400]
    logger.debug("Final prompt preview:\n" + short + ("..." if len(rendered) > 400 else ""))
    return rendered

to_string = RunnableLambda(_render_for_t5)

context_runnable = (
    BuildPromptInputs()
    | qa_lcel_prompt_template
    | to_string
    | llm
)

conversational_rag_chain_with_lcel = RunnableWithMessageHistory(
    context_runnable,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# ----------------------------------------------------------------
# Post-process: hardened JSON extraction + normalization
# ----------------------------------------------------------------
def _dedupe_json_keys(text: str) -> str:
    try:
        parts = re.split(r'(\{|\}|,)', text)
        buffer = []
        seen = set()
        for p in parts:
            if not p or p.isspace() or p in "{},":  # keep braces & commas
                buffer.append(p)
                continue
            m = re.match(r'\s*"(.*?)"\s*:\s*(.*)', p)
            if m:
                key = m.group(1)
                if key in seen:
                    continue
                seen.add(key)
                buffer.append(p)
            else:
                buffer.append(p)
        return "".join(buffer)
    except Exception:
        return text

def ensure_json_answer(text: str) -> str:
    default = {
        "issue_category": "unknown",
        "symptom": "unknown",
        "root_cause": "unknown",
        "solution_steps": ["unknown"]
    }
    s = (text or "").strip()
    if not s:
        return json.dumps(default, ensure_ascii=False)

    matches = list(re.finditer(r'\{.*\}', s, flags=re.DOTALL))
    candidate = matches[-1].group(0) if matches else None
    if not candidate:
        m = re.search(r'\{.*\}', s, flags=re.DOTALL)
        if m:
            candidate = m.group(0)
    if not candidate and "{" in s and "}" in s:
        try:
            candidate = s[s.index("{"):s.rindex("}") + 1]
        except Exception:
            candidate = None

    if not candidate:
        return json.dumps(default, ensure_ascii=False)

    candidate = _dedupe_json_keys(candidate)

    try:
        obj = json.loads(candidate)
        for k in ["issue_category", "symptom", "root_cause", "solution_steps"]:
            if k not in obj:
                obj[k] = "unknown" if k != "solution_steps" else ["unknown"]
        if isinstance(obj.get("solution_steps"), str):
            obj["solution_steps"] = [obj["solution_steps"]]
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return json.dumps(default, ensure_ascii=False)

# ----------------------------------------------------------------
# Parsing helpers for SOP PDF pages
# ----------------------------------------------------------------
def _normalize_pdf_text(text: str) -> str:
    if not text:
        return ""
    t = text
    t = re.sub(r"\n\s*•\s*\n", "\n• ", t)
    t = re.sub(r"(?im)^(Symptom|Root\s*Cause|Solution)\s*:\s*(.+)\n(?!\s*(Symptom|Root\s*Cause|Solution)\s*:)", r"\1: \2 ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()

def _extract_label_block(text: str, label: str) -> str:
    if not text:
        return ""
    start_pat = rf'(?im)^\s*[\u2022\-]*\s*{re.escape(label)}\s*:\s*(.*)$'
    start = re.search(start_pat, text)
    if not start:
        return ""
    start_idx = start.end()
    rest = text[start_idx:]
    stop_pat = r'(?im)^\s*(Symptom|Root\s*Cause|Solution)\s*:|^\s*\d+\.\s+'
    stop = re.search(stop_pat, rest)
    block = rest[: stop.start()] if stop else rest
    first_line = start.group(1).strip()
    block = (first_line + "\n" + block).strip()
    return block.strip()

def _extract_after_label_single(text: str, label: str) -> str:
    block = _extract_label_block(text, label)
    if not block:
        return ""
    first = block.splitlines()[0].strip()
    first = re.sub(r'^[\u2022\-\*]+\s*', "", first)
    return first

def parse_incident_from_text(text: str) -> Dict:
    t = _normalize_pdf_text(text)
    title_match = re.search(r'(?m)^\s*\d+\.\s*(.+)$', t)
    title = (title_match.group(1).strip() if title_match else "")
    symptom = _extract_after_label_single(t, "Symptom")
    root_cause = _extract_after_label_single(t, "Root Cause")
    sol_block = _extract_label_block(t, "Solution")
    solution_steps: List[str] = []
    for line in sol_block.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r'^[\u2022\-\*]+\s*', "", line)
        if not line:
            continue
        solution_steps.append(line)
    worknote = "; ".join(solution_steps)
    return {
        "title": title,
        "symptom": symptom,
        "root_cause": root_cause,
        "solution_steps": solution_steps,
        "worknote": worknote
    }

def _first_non_empty_step(steps: List[str]) -> str:
    """Return the first non-empty solution step; otherwise empty string."""
    if not steps:
        return ""
    for s in steps:
        if isinstance(s, str) and s.strip():
            return s.strip()
    return ""

# ----------------------------------------------------------------
# Build parsed pages + ST embeddings for matching (parallel to LC chunks)
# ----------------------------------------------------------------
logger.info("[INFO] Loading SOP PDFs...")
PAGES: List[Dict] = []
for (src, page), text in PAGE_TEXT_BY_KEY.items():
    PAGES.append({"source": src, "page": page, "text": text})
logger.info(f"[INFO] Loaded {len(PAGES)} PDF pages.")

PARSED_PAGES: List[Dict] = []
for rec in PAGES:
    parsed = parse_incident_from_text(rec["text"])
    inc_id = f"{Path(rec['source']).name}-p{rec['page']}"
    combined_for_embed = " ".join([
        parsed.get("title", ""),
        parsed.get("symptom", ""),
        parsed.get("root_cause", ""),
        " ".join(parsed.get("solution_steps", [])),
        rec["text"]
    ]).strip()
    first_step = _first_non_empty_step(parsed.get("solution_steps", []))
    PARSED_PAGES.append({
        "Incident ID": inc_id,
        "Historical Short Description": parsed.get("title", ""),
        "Historical Description": (
            f"Symptom: {parsed.get('symptom','')}\nRoot Cause: {parsed.get('root_cause','')}"
            if parsed.get("symptom") or parsed.get("root_cause") else ""
        ),
        "Historical Worknote": parsed.get("worknote", ""),
        "Resolution Note": first_step or parsed.get("root_cause", "") or "",
        "Combined_text": combined_for_embed
    })

logger.info("[INFO] Building embeddings (all-MiniLM-L6-v2) for parsed pages...")
ST_EMBED = SentenceTransformer("all-MiniLM-L6-v2")
SOP_EMBEDDINGS = ST_EMBED.encode(
    [p["Combined_text"] for p in PARSED_PAGES],
    convert_to_numpy=True
)
logger.info(f"[INFO] Embeddings ready for {len(SOP_EMBEDDINGS)} pages.")

# ----------------------------------------------------------------
# Similar incidents builders
# ----------------------------------------------------------------
def build_top_similar_incidents_from_chunks(query: str, docs: List[Document], top_k: int = 3):
    if not docs:
        return []
    try:
        import numpy as np
    except Exception:
        incidents = []
        for doc in docs[:top_k]:
            md = doc.metadata or {}
            src = md.get("source", "")
            page = md.get("page", 0)
            full_text = PAGE_TEXT_BY_KEY.get((src, page), doc.page_content or "")
            parsed = parse_incident_from_text(full_text)
            inc_id = f"{Path(src).name}-p{page}" if src and page else "Unknown"
            resolution_note = _first_non_empty_step(parsed.get("solution_steps", [])) or parsed.get("root_cause", "") or "Unknown"
            incidents.append({
                "Incident ID": inc_id,
                "Similarity Score": 0.0,
                "Resolution Note": resolution_note,
                "Historical Short Description": parsed.get("title", "") or (parsed.get("symptom", "")[:120] if parsed.get("symptom") else ""),
                "Historical Description": (
                    f"Symptom: {parsed.get('symptom','')}\nRoot Cause: {parsed.get('root_cause','')}"
                    if parsed.get("symptom") or parsed.get("root_cause") else ""
                ),
                "Historical Worknote": parsed.get("worknote", "")
            })
        return incidents

    q_emb = embeddings.embed_query(query)
    d_embs = embeddings.embed_documents([d.page_content for d in docs])

    scored = []
    for doc, de in zip(docs, d_embs):
        import numpy as np
        qn = np.linalg.norm(q_emb) or 1e-9
        dn = np.linalg.norm(de) or 1e-9
        sim = float(np.dot(q_emb, de) / (qn * dn))

        md = doc.metadata or {}
        src = md.get("source", "")
        page = md.get("page", 0)
        full_text = PAGE_TEXT_BY_KEY.get((src, page), doc.page_content or "")
        parsed = parse_incident_from_text(full_text)

        inc_id = f"{Path(src).name}-p{page}" if src and page else "Unknown"
        resolution_note = _first_non_empty_step(parsed.get("solution_steps", [])) or parsed.get("root_cause", "") or "Unknown"

        incident_obj = {
            "Incident ID": inc_id,
            "Similarity Score": round(sim, 3),
            "Resolution Note": resolution_note,
            "Historical Short Description": parsed.get("title", "") or (parsed.get("symptom", "")[:120] if parsed.get("symptom") else ""),
            "Historical Description": (
                f"Symptom: {parsed.get('symptom','')}\nRoot Cause: {parsed.get('root_cause','')}"
                if parsed.get("symptom") or parsed.get("root_cause") else ""
            ),
            "Historical Worknote": parsed.get("worknote", "")
        }
        scored.append(incident_obj)

    scored.sort(key=lambda x: x["Similarity Score"], reverse=True)
    return scored[:top_k]

def build_top_similar_incidents_from_parsed(query: str, top_k: int = 3):
    if not PARSED_PAGES:
        return []
    new_text = (query or "").lower()
    new_text = re.sub(r'[^0-9a-zA-Z\s]', ' ', new_text)
    new_text = re.sub(r'\s+', ' ', new_text).strip()
    q_emb = ST_EMBED.encode([new_text], convert_to_numpy=True)
    from sklearn.metrics.pairwise import cosine_similarity
    sims = cosine_similarity(q_emb, SOP_EMBEDDINGS)[0]
    top_indices = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
    return [
        {
            "Incident ID": PARSED_PAGES[i].get("Incident ID", "Unknown"),
            "Similarity Score": round(float(sims[i]), 3),
            "Resolution Note": PARSED_PAGES[i].get("Resolution Note", "") or "Unknown",
            "Historical Short Description": PARSED_PAGES[i].get("Historical Short Description", ""),
            "Historical Description": PARSED_PAGES[i].get("Historical Description", ""),
            "Historical Worknote": PARSED_PAGES[i].get("Historical Worknote", "")
        }
        for i in top_indices
    ]

# ----------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------
@app.route("/chat", methods=["POST"])
def chat_endpoint():
    req = request.get_json(silent=True) or {}
    session_id = req.get("session_id") or str(uuid.uuid4())
    message = req.get("message", "")

    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Message must be a non-empty string.", "session_id": session_id}), 400

    history_obj = get_session_history(session_id)
    logger.info(f"Session {session_id} - Received message: {message}")

    # Retrieve candidate docs
    docs = []
    try:
        if vector_store is not None:
            docs = vector_store.max_marginal_relevance_search(message, k=12, fetch_k=30, lambda_mult=0.5)
        else:
            docs = []
    except Exception as e:
        logger.debug(f"Retrieval failed: {e}")
        docs = []

    # Build top similar incidents (merge chunks + parsed)
    top_similar_incidents = build_top_similar_incidents_from_chunks(query=message, docs=docs, top_k=TOP_K)
    from_parsed = build_top_similar_incidents_from_parsed(query=message, top_k=TOP_K)
    seen_ids = set(i["Incident ID"] for i in top_similar_incidents)
    for item in from_parsed:
        if item["Incident ID"] not in seen_ids:
            top_similar_incidents.append(item)
            seen_ids.add(item["Incident ID"])
    top_similar_incidents.sort(key=lambda x: x.get("Similarity Score", 0.0), reverse=True)
    top_similar_incidents = top_similar_incidents[:TOP_K]

    # Run LLM chain
    try:
        result = conversational_rag_chain_with_lcel.invoke({"input": message}, config={"session_id": session_id})
        raw_answer = getattr(result, "content", str(result))
        logger.debug(f"RAW MODEL OUTPUT (trimmed): { (raw_answer or '')[:400] }")
        answer = ensure_json_answer(raw_answer)
    except Exception as e:
        logger.exception(f"Model invocation failed: {e}")
        answer = ensure_json_answer("")

    # Fallback synth if unknown
    try:
        parsed_answer = json.loads(answer)
    except Exception:
        parsed_answer = {"issue_category": "unknown", "symptom": "unknown", "root_cause": "unknown", "solution_steps": ["unknown"]}

    def _looks_unknown(obj: dict) -> bool:
        return (
            not obj
            or obj.get("issue_category") == "unknown"
            or obj.get("symptom") == "unknown"
            or obj.get("root_cause") == "unknown"
        )

    if _looks_unknown(parsed_answer) and top_similar_incidents:
        best = top_similar_incidents[0]
        synthesized = {
            "issue_category": best.get("Historical Short Description") or "unknown",
            "symptom": (best.get("Historical Description") or "").split("\n")[0].replace("Symptom: ", "") or "unknown",
            "root_cause": (best.get("Historical Description") or "").split("\n")[-1].replace("Root Cause: ", "") or "unknown",
            "solution_steps": [s.strip() for s in (best.get("Historical Worknote") or "").split(";") if s.strip()] or ["unknown"],
        }
        answer = json.dumps(synthesized, ensure_ascii=False)

    serialized = serialize_history(history_obj)

    logger.info(f"Session {session_id} - Top {TOP_K} incidents: {top_similar_incidents} | history: {serialized}")

    return jsonify({
        "top_similar_incidents": top_similar_incidents,
        "answer": answer,
        "session_id": session_id,
        "history": serialized
    }), 200

@app.route("/history/<session_id>", methods=["GET"])
def get_history(session_id: str):
    history_obj = chat_sessions.get(session_id)
    if history_obj is None:
        return jsonify({"session_id": session_id, "history": []}), 200
    return jsonify({"session_id": session_id, "history": serialize_history(history_obj)}), 200

@app.route("/reset/<session_id>", methods=["POST"])
def reset_session(session_id: str):
    new_session_id = str(uuid.uuid4())
    return jsonify({"session_id": new_session_id, "status": "reset"}), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

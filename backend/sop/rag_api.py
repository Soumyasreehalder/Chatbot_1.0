"""FastAPI wrapper for the RAG chat implementation.

This module wraps the original notebook-style script into a FastAPI
app exposing endpoints:
 - POST /chat -> send message with optional session_id, get assistant reply and history
 - GET /history/{session_id} -> get serialized chat history
 - POST /reset/{session_id} -> clear the in-memory session

It retains your original LCEL + Chroma logic but accepts a session id from
the client instead of using a constant "session_1".
"""

from typing import List, Optional
import os
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging

# langchain / lc-related imports (kept the same logic as original script)
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from langchain_chroma import Chroma
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import Runnable
from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    MessagesPlaceholder,
    HumanMessagePromptTemplate,
    ChatPromptTemplate,
)
from langchain_community.document_loaders import DirectoryLoader
from langchain.chat_models.base import init_chat_model

import chromadb


# --- Configuration / global state ---
app = FastAPI(title="RAG Chat API")

# configure logging so messages appear in uvicorn output
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_api")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: Optional[str]
    message: str


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    history: List[dict]


# Keep session histories in-memory (InMemoryChatMessageHistory objects)
chat_sessions = {}


def get_session_history(session_id: str):
    if session_id not in chat_sessions:
        chat_sessions[session_id] = InMemoryChatMessageHistory()
    return chat_sessions.get(session_id)


# helper to serialize history objects to JSON-friendly list
def serialize_history(history_obj) -> List[dict]:
    msgs = []
    if history_obj is None:
        return msgs
    # InMemoryChatMessageHistory has .messages list
    history_list = getattr(history_obj, "messages", history_obj)
    try:
        for m in history_list:
            role = getattr(m, "type", None) or getattr(m, "role", None) or getattr(m, "role_type", None)
            content = getattr(m, "content", None) or getattr(m, "text", None) or str(m)
            msgs.append({"role": role, "content": content})
    except Exception:
        # fallback: return stringified history
        return [{"role": "unknown", "content": str(history_obj)}]
    return msgs


# --- Initialization: load documents, embeddings, vector store, retriever, llm ---
# These are executed at import time like your original script. Keep base logic the same.
DATA_DIR = os.environ.get("RAG_DATA_DIR", "./backend/data/pdf_files")
PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", "./backend/chroma_db")
COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION", "kedb_pdf_collection")

logger.info(f"Loading documents from: {DATA_DIR}")
try:
    loader = DirectoryLoader(DATA_DIR, glob="**/*.pdf", loader_cls=PyMuPDFLoader)
    documents = loader.load()
    logger.info(f"Loaded {len(documents)} documents using PyMuPDFLoader.")
except Exception as e:
    logger.exception(f"Error loading documents with PyMuPDFLoader: {e}")
    documents = []

# Initialize model and embeddings
llm = init_chat_model("ollama:llama3:8b-instruct-q5_K_M", temperature=0.1)
embeddings = OllamaEmbeddings(model="llama3")

# Split documents
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, length_function=len, separators=[" "])
if documents:
    text_chunks = text_splitter.split_documents(documents)
else:
    text_chunks = []

try:
    client = chromadb.PersistentClient(path=PERSIST_DIR)
except Exception:
    client = None

# recreate collection to ensure fresh index build (similar to original script)
if client is not None:
    existing = []
    for c in client.list_collections():
        name = c.get("name") if isinstance(c, dict) else getattr(c, "name", None)
        if name:
            existing.append(name)
    if COLLECTION_NAME in existing:
        try:
            if os.environ.get("RESET_CHROMADB", "false").lower() == "true":
                client.delete_collection(name=COLLECTION_NAME)
                print(f"Deleted existing collection: {COLLECTION_NAME}")
        except Exception:
            pass

if text_chunks:
    if os.environ.get("RESET_CHROMADB", "false").lower() == "true":
        vector_store = Chroma.from_documents(documents=text_chunks, embedding=embeddings, persist_directory=PERSIST_DIR, collection_name=COLLECTION_NAME)
    else:
        vector_store = Chroma(persist_directory=PERSIST_DIR, collection_name=COLLECTION_NAME, embedding_function=embeddings)
    try:
        vector_store.persist()
    except Exception:
        pass
    try:
        count = getattr(vector_store._collection, "count", lambda: None)()
    except Exception:
        count = None
    logger.info(f"Vector store created and persisted at: {PERSIST_DIR} with {count} vectors.")
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":5})
else:
    retriever = None


qa_lcel_system_prompt = """ You are a helpful AI assistant. 
    Use the provided context to answer the user's question accurately and concisely.
    If you don't know the answer, just say you don't know. Do not try to make up an answer.

    Context: {context}
    User Question: {input} """

qa_lcel_prompt_template = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(qa_lcel_system_prompt),
    MessagesPlaceholder("chat_history"),
    HumanMessagePromptTemplate.from_template("{input}")
])


def format_documents(documents):
    return "\n\n".join([doc.page_content for doc in documents])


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

        # retrieval + format
        context = ""
        if retriever is not None:
            try:
                docs = retriever.invoke(user_text)
                context = format_documents(docs)
            except Exception:
                try:
                    # some retrievers implement get_relevant_documents
                    docs = retriever.get_relevant_documents(user_text)
                    context = format_documents(docs)
                except Exception:
                    context = ""

        out = {"context": context, "input": user_text}
        if history_list is not None:
            out["chat_history"] = history_list
        return out


context_runnable = (
    BuildPromptInputs()
    | qa_lcel_prompt_template
    | llm
)

conversational_rag_chain_with_lcel = RunnableWithMessageHistory(
    context_runnable,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    # ensure session id
    session_id = req.session_id or str(uuid.uuid4())
    history_obj = get_session_history(session_id)

    logger.info(f"Session {session_id} - Received message: {req.message}")

    try:
        result = conversational_rag_chain_with_lcel.invoke({"input": req.message}, config={"session_id": session_id})
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model invocation failed: {e}")

    answer = getattr(result, "content", str(result))
    # serialize history to return to client
    serialized = serialize_history(history_obj)
    logger.info(f"Session {session_id} - User: {req.message} | Answer: {answer} | history: {serialized}")
    return ChatResponse(answer=answer, session_id=session_id, history=serialized)


@app.get("/history/{session_id}")
def get_history(session_id: str):
    history_obj = chat_sessions.get(session_id)
    if history_obj is None:
        return {"session_id": session_id, "history": []}
    return {"session_id": session_id, "history": serialize_history(history_obj)}


@app.post("/reset/{session_id}")
def reset_session(session_id: str):
    new_session_id = uuid.uuid4()

    # if session_id in chat_sessions:
    #     chat_sessions.pop(session_id)
    return {"session_id": new_session_id, "status": "reset"}
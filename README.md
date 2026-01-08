🧭 Proactive Issue Assistant
A Streamlit-based frontend that connects to two Python backends:

Incident Solution (Flask) → Matches user issues against historical incidents from a CSV file.
SOP-based Solution (FastAPI) → Uses RAG (Retrieval-Augmented Generation) over SOP PDFs for conversational answers.


✅ Project Structure
your-project/
├─ frontend/
│  ├─ streamlit_app.py       # Streamlit UI
│  └─ .env                   # Optional environment config
│
├─ backend/
│  ├─ incidents/
│  │  ├─ incident_service.py # Flask backend
│  │  └─ retail_incidents.csv# Historical incidents data
│  │
│  └─ sop/
│     ├─ rag_api.py          # FastAPI RAG backend
│     ├─ data/pdf_files/     # SOP PDFs
│     │  └─ your_sop.pdf
│     ├─ chroma_db/          # Chroma persistence (auto-created)
│     └─ sop_index.csv       # SOP CSV (optional)
│
├─ requirements.txt
└─ README.md


⚙️ Installation

Clone the repo and navigate to the project root.
Create a virtual environment:
Shellpython -m venv .venvsource .venv/bin/activate   # On Windows: .venv\Scripts\activateShow more lines

Install dependencies:
Shellpip install -r requirements.txtShow more lines



▶️ How to Run
1. Start Incident Backend (Flask)
Shellcd backend/incidentspython incident_service.py# Runs at http://localhost:5000Show more lines
Ensure retail_incidents.csv is present in this folder.

2. Start SOP Backend (FastAPI)
Shellcd backend/sopuvicorn rag_api:app --host 0.0.0.0 --port 8000# Runs at http://localhost:8000Show more lines
Make sure:

Your SOP PDF is in backend/sop/data/pdf_files/.
Ollama is installed and running:
Shellollama serveollama pull llama3:8b-instruct-q5_K_MShow more lines



3. Start Frontend (Streamlit)
Shellcd frontendstreamlit run streamlit_app.pyShow more lines
Open the app in your browser (usually at http://localhost:8501).

🔧 Configuration
You can override backend URLs via environment variables or .env file in frontend/:
ShellFLASK_PROCESS_URL=http://localhost:5000/process-incidentFASTAPI_CHAT_URL=http://localhost:8000/chatShow more lines

🖥️ Usage

Select Incident Solution or SOP-based Solution from the sidebar.
Enter your issue or question in the chat input.
View suggested resolutions or SOP-based answers.
Use Clear chat button to reset the conversation.


✅ Requirements
See requirements.txt for full list:

Frontend: streamlit, requests
Incident Backend: flask, pandas, sentence-transformers
SOP Backend: fastapi, uvicorn, langchain, chromadb, pymupdf, ollama


📂 Data Files

retail_incidents.csv → Historical incidents for Flask backend.
your_sop.pdf → SOP document for FastAPI backend.
sop_index.csv → Optional SOP metadata (future use).


🚀 Features

Dropdown to switch between backends.
Maintains SOP session continuity.
Renders structured results for both backends.
Fully decoupled: no backend code changes required.
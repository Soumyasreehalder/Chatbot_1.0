
# incident_service.py

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import re
from nltk.corpus import stopwords
import nltk
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
import os
import uuid

# -----------------------------
# NLTK setup
# -----------------------------
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

STOPWORDS = set(stopwords.words("english"))

# -----------------------------
# Config (env-overridable)
# -----------------------------
HISTORICAL_FILE = os.getenv("HISTORICAL_FILE", "retail_incidents.csv")
LOG_FILE = os.getenv("LOG_FILE", "auto_close_log.csv")
NEW_TICKETS_FILE = os.getenv("NEW_TICKETS_FILE", "new_tickets.csv")
LOW_THRESHOLD = float(os.getenv("LOW_THRESHOLD", 0.45))   # below => create_ticket
HIGH_THRESHOLD = float(os.getenv("HIGH_THRESHOLD", 0.60)) # above => close

# -----------------------------
# Load and preprocess historical data
# -----------------------------
if not os.path.exists(HISTORICAL_FILE):
    raise FileNotFoundError(
        f"Historical file '{HISTORICAL_FILE}' not found. "
        "Place 'retail_incidents.csv' in the working directory."
    )

df = pd.read_csv(HISTORICAL_FILE).fillna("")

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^0-9a-zA-Z\s]', '', text)       # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()         # normalize spaces
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)

def combine_fields(row):
    # Expecting columns: Short Description, Description, Worknote
    return clean_text(
        f"{row.get('Short Description', '')} "
        f"{row.get('Description', '')} "
        f"{row.get('Worknote', '')}"
    )

# Filter to rows that have a resolution to suggest
if "Resolution Note" not in df.columns:
    raise ValueError("Historical CSV must have a 'Resolution Note' column with known resolutions.")

df["Combined_text"] = df.apply(combine_fields, axis=1)
df = df[df["Resolution Note"].astype(str).str.strip() != ""].reset_index(drop=True)

# -----------------------------
# Embedding model + vectorize
# -----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")
historical_embeddings = model.encode(df["Combined_text"].tolist(), convert_to_numpy=True)

# -----------------------------
# Flask app
# -----------------------------
app = Flask(__name__)

@app.route("/process-incident", methods=["POST"])
def process_incident():
    """
    Proactive matcher: users describe the issue; we search known historical issues.
    Input JSON:
      - short_description (optional)
      - description (optional; free-form if not structured)
      - work_notes (optional)
    Output JSON:
      - action: "close" | "close_with_candidates" | "create_ticket"
      - resolution_note (if close or close_with_candidates)
      - similarity_score
      - top_similar_incidents (list for mid-band)
    """
    data = request.json or {}
    short_desc = data.get("short_description", "")
    description = data.get("description", "")
    work_notes = data.get("work_notes", "")

    new_text = clean_text(f"{short_desc} {description} {work_notes}")
    if not new_text.strip():
        return jsonify({"error": "No input text provided."}), 400

    new_embedding = model.encode([new_text], convert_to_numpy=True)
    similarities = cosine_similarity(new_embedding, historical_embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:3]

    best_match_index = int(top_indices[0])
    best_similarity = round(float(similarities[best_match_index]), 3)
    best_match = df.iloc[best_match_index]

    # ---- Decision logic: proactive
    if best_similarity < LOW_THRESHOLD:
        # Propose to create a ticket (do not auto-create)
        log_entry = pd.DataFrame([{
            "Message": "No strong matches → propose create_ticket",
            "Similarity Score": best_similarity,
            "New Incident Short Description": short_desc,
            "New Incident Description": description,
            "New Incident Worknote": work_notes,
            "Timestamp": datetime.now().isoformat()
        }])
        log_entry.to_csv(LOG_FILE, index=False)
        return jsonify({
            "action": "create_ticket",
            "reason": "No known issue match found in historical dump.",
            "similarity_score": best_similarity
        }), 200

    if best_similarity >= HIGH_THRESHOLD:
        # Strong match → suggest resolution directly (proactive self-help)
        log_entry = pd.DataFrame([{
            "Incident ID": best_match.get("Incident ID", "Unknown"),
            "Similarity Score": best_similarity,
            "Resolution Note": best_match["Resolution Note"],
            "Historical Short Description": best_match.get("Short Description", ""),
            "Historical Description": best_match.get("Description", ""),
            "Historical Worknote": best_match.get("Worknote", ""),
            "New Incident Short Description": short_desc,
            "New Incident Description": description,
            "New Incident Worknote": work_notes,
            "Timestamp": datetime.now().isoformat()
        }])
        log_entry.to_csv(LOG_FILE, index=False)
        return jsonify({
            "action": "close",
            "resolution_note": best_match["Resolution Note"],
            "similarity_score": best_similarity,
            "top_similar_incidents": [log_entry.to_dict(orient="records")[0]]
        }), 200

    # Mid band: provide top-3 similar cases for user to self-serve
    top_similar_incidents = []
    for idx in top_indices:
        row = df.iloc[idx]
        top_similar_incidents.append({
            "Incident ID": row.get("Incident ID", "Unknown"),
            "Similarity Score": round(float(similarities[idx]), 3),
            "Resolution Note": row["Resolution Note"],
            "Historical Short Description": row.get("Short Description", ""),
            "Historical Description": row.get("Description", ""),
            "Historical Worknote": row.get("Worknote", "")
        })

    # Keep a record (overwrite for simplicity)
    log_entry = pd.DataFrame(top_similar_incidents)
    log_entry["New Incident Short Description"] = short_desc
    log_entry["New Incident Description"] = description
    log_entry["New Incident Worknote"] = work_notes
    log_entry["Timestamp"] = datetime.now().isoformat()
    log_entry.to_csv(LOG_FILE, index=False)

    return jsonify({
        "action": "close_with_candidates",
        "resolution_note": best_match["Resolution Note"],  # show best candidate's resolution
        "similarity_score": best_similarity,
        "top_similar_incidents": top_similar_incidents
    }), 200


@app.route("/create-ticket", methods=["POST"])
def create_ticket():
    """
    Simulate ticket creation. Replace with ServiceNow API in production.
    Input JSON: short_description, description, work_notes, plus optional metadata
    Output JSON: ticket_id
    """
    data = request.json or {}
    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"

    # Minimal stored fields; add/ignore extra metadata as needed
    row = {
        "Ticket ID": ticket_id,
        "Short Description": data.get("short_description", ""),
        "Description": data.get("description", ""),
        "Worknote": data.get("work_notes", ""),
        "Category": data.get("category", ""),
        "Impact": data.get("impact", ""),
        "Urgency": data.get("urgency", ""),
        "Reporter": data.get("reporter", ""),
        "Location": data.get("location", ""),
        "Created At": datetime.now().isoformat()
    }

    if os.path.exists(NEW_TICKETS_FILE):
        existing = pd.read_csv(NEW_TICKETS_FILE).fillna("")
        existing = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
        existing.to_csv(NEW_TICKETS_FILE, index=False)
    else:
        pd.DataFrame([row]).to_csv(NEW_TICKETS_FILE, index=False)

    return jsonify({"ticket_id": ticket_id}), 200


if __name__ == "__main__":
    # Run backend
    app.run(host="0.0.0.0", port=5000)

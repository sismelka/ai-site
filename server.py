import requests
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import sqlite3
import requests
from pypdf import PdfReader
import os

app = FastAPI(title="Homework AI Helper")

# CORS - be careful in production (restrict origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# SQLite setup
DB_PATH = "feedback.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS reliability (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    ai_answer TEXT NOT NULL,
    confidence REAL,
    flagged INTEGER DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
)
""")
conn.commit()

# Pydantic model
class Question(BaseModel):
    text: str

# ────────────────────────────────────────────────
#  Ollama helper (using HTTP API - recommended way)
# ────────────────────────────────────────────────
OLLAMA_URL = "PUT_NGROK_LINK_HERE"

@app.post("/ask")
async def ask(data: dict):
    question = data.get("question")

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": "llama3",
            "prompt": question,
            "stream": False
        }
    )

    return {"answer": response.json()["response"]}


# Very basic confidence heuristic (you can improve this later)
def simple_confidence_score(text: str) -> float:
    score = 1.0
    text_lower = text.lower()
    if any(word in text_lower for word in ["maybe", "perhaps", "possibly", "not sure"]):
        score -= 0.25
    if any(word in text_lower for word in ["i think", "probably", "might"]):
        score -= 0.20
    if len(text) < 30:
        score -= 0.35
    if "sorry" in text_lower or "don't know" in text_lower:
        score -= 0.40
    return round(max(score, 0.1), 2)


# ────────────────────────────────────────────────
#  Endpoints
# ────────────────────────────────────────────────

@app.post("/ask")
async def ask_question(q: Question):
    if not q.text.strip():
        raise HTTPException(400, "Question cannot be empty")

    # Try very simple symbolic math (very limited usefulness)
    try:
        import sympy as sp
        expr = sp.sympify(q.text)
        result = sp.solve(expr)
        if result:
            answer = f"Math solution: {result}"
            return {"answer": answer, "confidence": 1.0, "flagged": 0}
    except:
        pass

    # Main LLM call
    try:
        answer = call_ollama(q.text.strip())
    except HTTPException as exc:
        return {"answer": str(exc.detail), "confidence": 0.0, "flagged": 1}

    confidence = simple_confidence_score(answer)

    # Quick self-check (cheap version)
    check_prompt = f"""Question: {q.text}
Answer: {answer[:800]}…

Is this answer correct, helpful and reasonably complete? Reply only with YES or NO."""
    try:
        check = call_ollama(check_prompt)
        self_ok = "YES" in check.upper()
    except:
        self_ok = False

    flagged = 1 if (confidence < 0.55 or not self_ok) else 0

    # Save to DB
    cursor.execute(
        "INSERT INTO reliability (question, ai_answer, confidence, flagged) VALUES (?, ?, ?, ?)",
        (q.text, answer, confidence, flagged)
    )
    conn.commit()

    return {
        "answer": answer,
        "confidence": confidence,
        "flagged": flagged
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are allowed")

    try:
        reader = PdfReader(file.file)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text() or ""
            text += page_text + "\n\n"

        if len(text.strip()) < 20:
            raise ValueError("Could not extract meaningful text from PDF")

        prompt = (
            "You are a friendly and patient tutor.\n"
            "Explain the content of this homework / exercise clearly, step by step.\n"
            "Use simple language when possible.\n\n"
            f"Document content:\n\n{text[:14000]}"   # rough safety limit
        )

        answer = call_ollama(prompt)
        return {"answer": answer}

    except Exception as e:
        raise HTTPException(422, f"Could not process PDF: {str(e)}")


@app.get("/")
async def serve_frontend():
    if not os.path.exists("index.html"):
        return {"error": "index.html not found in current directory"}
    return FileResponse("index.html", media_type="text/html")


# Optional: serve other static files if you add css/js later
# app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
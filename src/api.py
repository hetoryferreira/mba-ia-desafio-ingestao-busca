from fastapi import FastAPI, Query
from pydantic import BaseModel
from typing import Optional
from ingest import ingest_pdf
from search import search_prompt

app = FastAPI()

class QuestionRequest(BaseModel):
    question: str

@app.post("/ingest")
def ingest_endpoint():
    try:
        ingest_pdf()
        return {"status": "success", "message": "PDF ingerido com sucesso."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/search")
def search_endpoint(req: QuestionRequest):
    try:
        resposta = search_prompt(req.question)
        return {"resposta": resposta}
    except Exception as e:
        return {"resposta": None, "error": str(e)}

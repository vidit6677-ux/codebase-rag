"""
Gateway Service

The single entry point for the frontend. Receives a question, orchestrates
calls to the Embedding, Retrieval, and Generation services in sequence,
and returns the final answer + sources to the browser.

Run with: uvicorn main:app --port 8000
"""

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import os

EMBEDDING_URL = os.environ.get("EMBEDDING_URL", "http://127.0.0.1:8001")
RETRIEVAL_URL = os.environ.get("RETRIEVAL_URL", "http://127.0.0.1:8002")
GENERATION_URL = os.environ.get("GENERATION_URL", "http://127.0.0.1:8003")

app = FastAPI(title="Gateway Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


TOP_K = 5


class QueryRequest(BaseModel):
    question: str = Field(..., max_length=1000)


class SourceChunk(BaseModel):
    file_path: str
    start_line: int
    end_line: int
    kind: str
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


def call_service(name: str, url: str, payload: dict, timeout: int) -> dict:
    """POST to a downstream service and turn any failure into a clean 502/504."""
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
    except requests.Timeout:
        raise HTTPException(status_code=504, detail=f"{name} service timed out.")
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"{name} service unreachable: {e.__class__.__name__}")
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"{name} service error: {resp.text[:300]}")
    try:
        return resp.json()
    except ValueError:
        raise HTTPException(status_code=502, detail=f"{name} service returned invalid JSON.")


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    embedding = call_service("Embedding", f"{EMBEDDING_URL}/embed",
                             {"text": req.question}, timeout=30)["embedding"]
    sources = call_service("Retrieval", f"{RETRIEVAL_URL}/retrieve",
                           {"embedding": embedding, "k": TOP_K}, timeout=30)["sources"]
    answer = call_service("Generation", f"{GENERATION_URL}/generate",
                          {"question": req.question, "sources": sources}, timeout=60)["answer"]

    return QueryResponse(answer=answer, sources=[SourceChunk(**s) for s in sources])


@app.get("/health")
def health():
    return {"status": "ok", "service": "gateway"}


app.mount("/", StaticFiles(directory="./frontend", html=True), name="frontend")
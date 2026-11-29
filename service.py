"""HTTP service around the shared pipeline.

Run from the project root (Ollama running for /ask):
    uvicorn service:app --port 8000

    GET  /health     settings, number of chunks, cache fingerprint
    POST /retrieve   {"question": "...", "k": 3}   -> top chunks, no LLM call
    POST /ask        {"question": "...", "k": 3, "temperature": 0}   -> answer + sources
"""
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from generation import ask_llm
from pipeline import Pipeline, K
from prompting import build_prompt


@asynccontextmanager
async def lifespan(app):
    app.state.pipeline = Pipeline()          # models load ONCE here, not per request
    yield


app = FastAPI(title="RAG from scratch", lifespan=lifespan)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=K, ge=1, le=20)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)   # only used by /ask


def _sources(results):
    return [{"id": r["id"], "rerank_score": r.get("rerank_score"), "text": r["text"]} for r in results]


@app.get("/health")
def health(request: Request):
    return request.app.state.pipeline.settings()


@app.post("/retrieve")
def retrieve(q: Query, request: Request):
    return {"question": q.question, "sources": _sources(request.app.state.pipeline.retrieve(q.question, q.k))}


@app.post("/ask")
def ask(q: Query, request: Request):
    results = request.app.state.pipeline.retrieve(q.question, q.k)
    answer = ask_llm(build_prompt(q.question, results), temperature=q.temperature)
    return {"question": q.question, "answer": answer, "sources": _sources(results)}

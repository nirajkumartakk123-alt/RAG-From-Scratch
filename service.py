"""HTTP service around the shared pipeline.

Run from the project root (Ollama running for /ask):
    uvicorn service:app --port 8000

    GET  /health     settings, number of chunks, cache fingerprint
    POST /retrieve   {"question": "...", "k": 3}   -> top chunks, no LLM call
    POST /ask        {"question": "...", "k": 3, "temperature": 0}   -> answer + sources
"""
from contextlib import asynccontextmanager
from typing import Optional

import logging

import requests
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from generation import ask_llm
from pipeline import Pipeline, K
from prompting import build_prompt


@asynccontextmanager
async def lifespan(app):
    app.state.pipeline = Pipeline()          # models load ONCE here, not per request
    yield


log = logging.getLogger("service")
# Largest k allowed. Measured here (llama3.2:3b, 4096-token context): prompt tokens / seconds per call were
# k=3: 378 / 8.7, k=5: 562 / 11.4, k=10: 999 / 21.1, k=20: 1843 / 47.2. k=20 sits at the 60 s read timeout, k=10 is 2.8x under it.
MAX_K = 10
# Cap on generated tokens per answer. The 60 s read timeout covers loading the model, reading the prompt AND
# generating the answer. Measured here (CPU only, llama3.2:3b, k=10, prompt about 850 tokens, answer cut at the cap):
# model load 7.7 s (after Ollama had unloaded the model), prompt read 19.4 s (44 tokens/s), generation 7.4 tokens/s
# (slowest rate seen: 6.4). With a cap of 200 that call took 54.4 s, so a long question would pass 60 s. With 150 the
# worst case (load + prompt + 150 tokens at 6.4/s) is about 51 s, and about 56 s with a 1000-character question
# (about 250 more prompt tokens, an assumption). Saved answers are at most 492 characters (about 100 tokens), so the
# cap only matters for long answers. A cut-off answer ends mid-sentence and the service does not report it
# (Ollama's done_reason is 'length' in that case).
MAX_ANSWER_TOKENS = 150
app = FastAPI(title="RAG from scratch", lifespan=lifespan)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=K, ge=1, le=MAX_K)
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
    try:
        answer = ask_llm(build_prompt(q.question, results), temperature=q.temperature, max_tokens=MAX_ANSWER_TOKENS)
    except requests.ReadTimeout:                      # Ollama accepted the call but did not answer in time
        log.warning("Ollama timed out")
        raise HTTPException(504, "The language model did not answer in time. /retrieve still works.")
    except requests.ConnectionError:                  # includes connect timeouts: nobody is listening
        log.warning("Ollama not reachable")
        raise HTTPException(503, "The language model server (Ollama) is not reachable. /retrieve still works.")
    except requests.RequestException as e:            # e.g. Ollama answered with an error status
        log.warning("Ollama error: %s", e)
        raise HTTPException(502, "The language model server returned an error.")
    return {"question": q.question, "answer": answer, "sources": _sources(results)}
# rag-from-scratch

A question-answering assistant over a small set of text files, built step by step
without LangChain to understand each stage of a RAG pipeline and to measure what
each stage does. Everything runs locally: embeddings with `all-MiniLM-L6-v2`,
generation with `llama3.2:3b` through Ollama.

## What it does

1. **Chunking.** Sentence-aware chunks of at most 500 characters, with the last
   whole sentences carried over as overlap (a fixed-size chunker is kept for comparison).
2. **First-stage retrieval.** Dense search (normalised embeddings) and BM25 (own
   implementation, `bm25.py`), fused with reciprocal rank fusion.
3. **Reranking.** A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-12-v2`) re-scores
   the top 20 candidates; its order is final. The top 3 go into the prompt.
4. **Generation.** A grounded prompt ("answer only from the context, say you don't
   know otherwise, cite the [id]") sent to the local LLM.
5. **Service.** A FastAPI app with `/health`, `/retrieve` (no LLM) and `/ask`.
   Models load once at startup; vectors are cached by a hash of the chunk texts.
   Ollama failures map to 503 / 504 / 502, and `/ask` caps answers at 150 tokens.

The reference configuration lives in one place, `pipeline.py`. The evaluation
script and the service both import it.

## Run it

```
pip install -r requirements.txt   # Python 3.13
ollama pull llama3.2:3b          # Ollama must be running for /ask and for generation runs

uvicorn service:app --port 8000  # from the project root
python check_service.py          # service retrieves exactly what a saved run retrieved (no Ollama needed)

python evaluate.py --eval eval_set_wide.json --no-llm      # retrieval metrics only
python evaluate.py --eval eval_set_wide.json --rerank-pool 0   # same without reranking
```

`evaluate.py` defaults to the reference configuration, so a bare command is the
reference run. Check the header line of every run (chunker and chunk count: 82 =
sentence, 84 = fixed) before reading any number. `run_matrix.py` runs a fixed grid
and stops if a run used the wrong chunker.

## How it was evaluated

48 questions over 5 short documents: 38 answerable and 10 unanswerable. Each
answerable question has a labelled evidence phrase, so retrieval is scored on whether
a chunk containing that phrase is in the top 3 (hit@3) and where it ranks (MRR).
There is a direct wording and a paraphrased wording of every question; the
paraphrases share few words with the evidence, which is what makes retrieval hard.
Generation is scored by keyword match (answerable) and by refusal (unanswerable).

## Results (one machine, one embedding model, one reranker, one 3B generator)

Retrieval, 82 sentence chunks, k=3:

| question wording | hybrid, no rerank | hybrid + rerank 20 |
|---|---|---|
| direct | hit@3 37/38, MRR 0.900 | hit@3 38/38, MRR 0.956 |
| paraphrased | hit@3 24/38, MRR 0.602 | hit@3 32/38, MRR 0.769 |

Generation at default sampling, 5 runs per question, paraphrased wording: correct
runs rose from 109/190 (57%) to 134/190 (71%) with reranking. On direct wording
there was no net effect (179 vs 176 of 190). All 10 unanswerable questions were
refused in every run.

Latency on this CPU-only machine:

- Retrieval, median: about 20 ms without reranking, about 1.1 s with a pool of 20
  (the cross-encoder is almost all of it; the first stage is cheap only at this size).
- Generation: a new prompt is read at about 45 to 51 tokens/s and answers are
  generated at about 7 to 8 tokens/s. A fresh `/ask` at k=3 with a ~50-token answer
  took 13 to 16 s. An identical prompt is read in about 0.15 s, so repeated
  questions look much faster than new ones.

## Known limits (measured, not fixed)

- **Reranking is not free.** On the 24 paraphrased questions that already had the
  evidence in the prompt, correct runs fell from 109/120 to 100/120.
- **Six paraphrased questions miss in every configuration.** Two look like a real
  vocabulary gap; four miss at the reranker by a small margin. Query rewriting was
  not tried.
- **Refusal by reranker score does not work:** scores are only comparable within one
  question, and the answerable and unanswerable ranges overlap.
- **Prompt injection works.** A planted instruction in a retrieved document was
  obeyed under five prompt variants. The controls that remain are outside the prompt
  (who can write to the corpus, checks at ingestion, permissions enforced in code).
  The service has no authentication or rate limit.
- **A 3B model has errors of its own:** a few false refusals and ungrounded
  additions with the evidence in the prompt. The keyword scorer rewards longer
  answers and cannot see grounding slips.
- **Temperature 0 is not deterministic here:** identical prompts sometimes gave
  different answers, so single-run differences of one question mean nothing.
- **A truncated answer is not flagged.** At the 150-token cap the answer can end
  mid-sentence; Ollama reports `done_reason = length` but the service does not use it.
- **The agent demo (`agent_step.py`) is a small experiment, not a feature:** on one
  unanswerable question the model answered from its own memory while attributing it
  to the search results, and after a tool error it did not retry.
- **Chunk order depends on the operating system.** Windows sorts file names
  case-insensitively, Linux does not, so the chunk list (and therefore the cache
  fingerprint and the tie-breaking order, which prefers the lower chunk index) differs
  between them. Chunk ids do not change. All results here come from Windows.
- The questions were written from the same five documents, with no independent
  question writer. Nothing here says how the pipeline behaves on other documents,
  models or hardware.

## Files

| file | role |
|---|---|
| `chunking.py`, `embedding.py`, `bm25.py`, `retrieval.py`, `rerank.py` | the retrieval stages |
| `pipeline.py` | the reference configuration, the vector cache, `Pipeline.rank()` |
| `prompting.py`, `generation.py` | prompt construction and the Ollama call |
| `service.py`, `check_service.py` | the HTTP service and the check that it matches a saved run |
| `evaluate.py`, `run_matrix.py`, `labels.py`, `rescore.py` | evaluation and content-based evidence labels |
| `eval_set_wide*.json` | the 48-question sets (direct, paraphrased, paraphrased with extra keywords) |
| `probe_wide.py` | traces where a question's evidence is lost: first stage or reranker |
| `agent_step.py` | a one-question tool-calling loop on top of `/retrieve` |
| `data/` | the five source documents |

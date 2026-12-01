import requests
from retrieval import build_index, retrieve
from prompting import build_prompt

# 127.0.0.1, not "localhost": on Windows "localhost" tries ::1 first, which Ollama refuses after ~2 s,
# and that delay was measured on every call (0.04 s vs 2.06 s).
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
LLM_MODEL = "llama3.2:3b"
# (connect, read) seconds. Measured on this machine: warm /ask ~8 s, cold start ~21-24 s, slowest LLM call 20 s.
# 60 s read = 2.5x the worst cold case seen; the old 300 s let a hung Ollama hold a worker for 5 minutes.
LLM_TIMEOUT = (5, 60)

def ask_llm(prompt, model=LLM_MODEL, temperature=None):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    if temperature is not None:          # None = keep Ollama's default sampling
        payload["options"] = {"temperature": temperature}
    resp = requests.post(OLLAMA_URL, json=payload, timeout=LLM_TIMEOUT)
    resp.raise_for_status()
    return resp.json()["message"]["content"]

def answer(question, embed_model, chunks, vectors, k=3):
    results = retrieve(question, embed_model, chunks, vectors, k=k)
    return ask_llm(build_prompt(question, results)), results

if __name__ == "__main__":
    embed_model, chunks, vectors = build_index()
    for q in [
        "What is an agent loop and who controls it?",
        "Who won the 2022 FIFA World Cup?",
        "How does LoRA fine-tuning work?",
    ]:
        reply, results = answer(q, embed_model, chunks, vectors)
        print("\nQ:", q)
        print("Sources:", [r["id"] for r in results])
        print("A:", reply)
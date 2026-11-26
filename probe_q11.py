from sentence_transformers import SentenceTransformer
from embedding import MODEL_NAME, embed_texts
from chunking import load_documents, build_chunks

model = SentenceTransformer(MODEL_NAME)
chunks = {c["id"]: c["text"] for c in build_chunks(load_documents("data"))}
evidence = ("The model proposes actions, while the application manages state, "
            "enforces permissions, executes tools, and determines whether execution should continue.")
texts = {"evidence sentence alone": evidence,
         "::4 (evidence chunk)": chunks["agents.txt::4"],
         "::9 (winner)": chunks["agents.txt::9"]}
queries = ["In an LLM agent, what is responsible for deciding whether execution should continue?",
           "Who decides whether an agent keeps running?",
           "The application determines whether execution should continue."]

T = embed_texts(model, list(texts.values()))
Q = embed_texts(model, queries)
for q, qv in zip(queries, Q):
    print("\nQ:", q)
    for name, tv in zip(texts, T):
        print(f"  {float(qv @ tv):.3f}  {name}")
"""How long does 'Ollama is down' take to detect? Run with Ollama STOPPED.

    python time_refused.py
"""
import socket
import time

import requests

for host in ("localhost", "127.0.0.1"):
    t0 = time.perf_counter()
    try:
        requests.get(f"http://{host}:11434/api/tags", timeout=30)
        outcome = "connected (Ollama is running)"
    except requests.RequestException as e:
        outcome = type(e).__name__
    print(f"{host:<10} -> {outcome} after {time.perf_counter() - t0:.2f}s")

print("localhost resolves to:", sorted({a[4][0] for a in socket.getaddrinfo("localhost", 11434)}))

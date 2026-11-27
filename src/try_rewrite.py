# scripts/try_rewrite.py   (run: python -m scripts.try_rewrite)
from src.nodes import rewrite, retrieve, generate

state = {"query": "How are payments to GAMOT facilities made?", "retries": 0}
state |= rewrite(state)                         # rewritten_query, retries = 1
print("REWRITE:", state["rewritten_query"])

state |= retrieve(state)                        # uses rewritten_query, since retries > 0
print("CHUNKS:", [d.id for d in state["chunks"]])

state |= generate(state)
print("ANSWER:", state["answer"])
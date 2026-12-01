"""Диалог из трёх реплик (§3.6 П5) и дамп build_messages() для третьей реплики."""
import logging
logging.basicConfig(level=logging.INFO)

import uuid
import prompts
from orchestrator import Orchestrator

original = prompts.build_messages
captured = {}

def spy(role, question, chunks, history):
    msgs = original(role, question, chunks, history)
    captured["messages"] = msgs
    return msgs

prompts.build_messages = spy

o = Orchestrator()
sid = f"demo:{uuid.uuid4()}"

questions = [
    "How to change the line color in Matplotlib?",
    "What about the line width?",
    "Can I use these parameters together in one function call?",
]

for q in questions:
    print(f"– {q}")
    print(o.handle(sid, q), "\n")

print("--- Дамп build_messages() для третьей реплики ---")
if "messages" in captured:
    for i, m in enumerate(captured["messages"], 1):
        print(f"{i}. [{m['role']}] {m['content'][:100]}...")
else:
    print("Ошибка: build_messages не был вызван.")

o.close()
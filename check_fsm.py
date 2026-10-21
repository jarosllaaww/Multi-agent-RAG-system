import logging
logging.basicConfig(level=logging.INFO)

from orchestrator import Orchestrator

o = Orchestrator()
phrases = [
    "How to build a line plot?",
    "What API changes happened in 3.10?",
    "verify this answer",
    "what's new in matplotlib",
    "asdf qwerty",
]
for p in phrases:
    intent = o.detect_intent(p)
    role = o.route("test", intent)
    print(f"{p[:40]:<42} интент {intent:<12} роль {role}")
o.close()
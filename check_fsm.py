import logging
logging.basicConfig(level=logging.INFO)

from orchestrator import Orchestrator

o = Orchestrator()
phrases = [
    # --- question (роль analyst) ---
    "How to build a line plot?",
    "What API changes happened in 3.10?",
    "How to save a plot to a file?",

    # --- verify (роль verifier) ---
    "Are you sure about that?",
    "Double-check your answer.",

    # --- clarify (роль clarifier) ---
    "What's new in matplotlib",
    "Tell me about plotting",

    # --- непонятная фраза (fallback, роль analyst, не падает) ---
    "asdf qwerty",

    # --- ПРОВЕРКА ОТКАТА ---
    # Текущая роль: analyst (после asdf qwerty).
    # Verify -> переводит в verifier.
    "Verify the answer again.",
    # Второй verify подряд: пытается verifier -> verifier.
    # В твоем TRANSITIONS этого нет, будет откат в analyst!
    "Is that correct?",
]
for p in phrases:
    intent = o.detect_intent(p)
    role = o.route("test", intent)
    print(f"{p[:40]:<42} интент {intent:<12} роль {role}")
o.close()
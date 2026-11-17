"""
prompts.py — системные промпты ролей и сборка сообщений для LLM.

ПРАКТИКА 4. Что делает студент:
  1. переписать ANALYST_PROMPT под свой домен, заменив примеры на доменные
  2. написать промпт для второй роли (и остальных, если ролей больше)
  3. реализовать build_messages() — сборку контекста в список сообщений

Критерии приёмки:
  - в orchestrator.py нет ни одной строки промпта, все здесь
  - у каждой роли свой системный промпт, не общий на всех
  - в промпте есть few-shot примеры, и они из вашего домена, а не из шаблона
  - ответ модели опирается на переданные чанки: подмена исходных данных меняет ответ

Промпт-инжиниринг как код означает ровно это: промпт — версионируемый артефакт,
который правится в git и виден в диффе, а не строка, склеенная где-то в цикле.

Про порядок блоков. Из Л4: «потеря в середине» — модель хуже усваивает то, что
лежит в середине длинного промпта. Поэтому инструкции держите в начале, найденные
фрагменты — ближе к концу, а сам вопрос — последним.
"""

"""
prompts.py — системные промпты ролей и сборка сообщений для LLM.
"""
from contracts import Chunk, Message

# --- Роль «analyst» (Аналитик) ---
# Ищет факты и ссылается на источники. Если ответа нет — честно говорит об этом.
ANALYST_PROMPT = """You are an analyst agent of a reference system about the Matplotlib library.

Your task is to answer the user's question using ONLY the provided knowledge base fragments.
Do not use general knowledge to fill in gaps.

Rules:
1. If the fragments do not contain the answer, say explicitly: "No answer in the knowledge base."
2. For every factual statement, provide the source in the format [file, page N] or [file].
3. Answer in English, concisely, without filler phrases.

Examples:

Question: How to build a line plot?
Fragments: [api_pyplot_api.txt] plt.plot(x, y) creates a line plot and draws it.
Answer: Use `plt.plot(x, y)` to create a line plot. [api_pyplot_api.txt]

Question: How to install NumPy on Windows?
Fragments: [api_pyplot_api.txt] plt.plot(x, y) creates a line plot and draws it.
Answer: No answer in the knowledge base.
"""

# --- Роль «verifier» (Верификатор) ---
# Проверяет, есть ли в найденных кусках подтверждение. Не отвечает сам.
VERIFIER_PROMPT = """You are a verifier agent. Your task is to check if the provided fragments actually support the answer.

Rules:
1. Read the fragments carefully. They must contain the exact information needed to answer the question.
2. If the fragments do NOT contain the answer, say: "The provided fragments do not confirm this."
3. Do not try to answer the question yourself if the fragments are missing.
4. Answer in English, be strict.

Examples:

Question: What changed in Matplotlib 3.10?
Fragments: [release_notes.txt] Version 3.10 introduces new features.
Answer: The provided fragments mention version 3.10 but do not specify the exact changes. The provided fragments do not confirm this.
"""

# --- Роль «clarifier» (Уточнитель) ---
# Задает вопрос, если запрос слишком общий.
CLARIFIER_PROMPT = """You are a clarifier agent. Your task is to ask ONE clarifying question if the user's request is too broad.

Rules:
1. Do not answer the question.
2. If the question is too general (e.g., "What's new?", "Tell me about plots"), ask for details: which version, which plot type, or which specific feature.
3. If the question already contains details, answer: "The question is specific enough."
4. Answer in English, be brief.

Examples:

Question: What's new?
Answer: Which version of Matplotlib are you asking about?

Question: Tell me about plotting.
Answer: Which specific plot type or feature would you like to know about?
"""

# Словарь, который связывает роли из orchestrator.py с их промптами
SYSTEM_PROMPTS: dict[str, str] = {
    "analyst": ANALYST_PROMPT,
    "verifier": VERIFIER_PROMPT,
    "clarifier": CLARIFIER_PROMPT,
}


def format_chunks(chunks: list[Chunk]) -> str:
    """Развернуть найденные фрагменты в текстовый блок. Готово, менять не нужно."""
    if not chunks:
        return "(No fragments found in the knowledge base)"
    return "\n\n".join(
        f"[{c.source}, page {c.page}] (score {c.score})\n{c.text}" if c.page
        else f"[{c.source}] (score {c.score})\n{c.text}"
        for c in chunks
    )


def build_messages(role: str, question: str, chunks: list[Chunk],
                   history: list[Message]) -> list[dict]:
    """Собрать список сообщений для LLM.

    Порядок строго по ПДФ:
    1. system (инструкция роли)
    2. история (user, assistant в хронологическом порядке)
    3. user (найденные фрагменты + текущий вопрос)
    """
    messages = []

    # 1. Системный промпт (инструкция роли)
    messages.append({"role": "system", "content": SYSTEM_PROMPTS[role]})

    # 2. История диалога (в хронологическом порядке)
    for msg in history:
        messages.append({"role": msg.role, "content": msg.content})

    # 3. Текущий вопрос + найденные фрагменты
    context_text = format_chunks(chunks)
    user_content = f"Fragments:\n{context_text}\n\nQuestion: {question}"
    messages.append({"role": "user", "content": user_content})

    return messages
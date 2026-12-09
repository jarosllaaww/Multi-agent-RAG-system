"""
test_suite.py — прогон Gold Dataset и оценка ответов промптом-судьёй.

ПРАКТИКА 6. Что делает студент:
  1. расширить gold_dataset.json с пяти вопросов, написанных на П2, до десяти,
     добавив к каждому эталонный ответ в поле expected
  2. написать JUDGE_PROMPT — промпт-судью по триаде RAG-метрик
  3. реализовать judge() — вызов судьи и разбор его вердикта

Готово: загрузка датасета, прогон через ядро, сводный отчёт.

Критерии приёмки:
  - в gold_dataset.json ровно 10 вопросов, среди них есть заведомо сложные:
    вне исходных данных, на стыке разделов, с неоднозначной формулировкой
  - пять вопросов с П2 сохранены; замена вопроса допускается только с письменным
    объяснением, чем он оказался негоден
  - прогон проходит все 10 без падений
  - судья возвращает три оценки триады на каждый вопрос, а не одну общую
  - в отчёте зафиксирована хотя бы одна пойманная галлюцинация
    (или обоснованно показано, что их нет)
  - обе метрики измерены и разведены: hit-rate@5 (механически, ingest.py, с П2)
    и Context Precision из триады (судьёй, здесь). В отчёте видно, что это
    разные числа, а не одно под двумя именами

Почему судьёй выступает LLM. Классические Accuracy и F1 на свободном тексте
не работают: верный ответ можно сформулировать десятком способов, и посимвольное
сравнение забракует их все. Сильная модель в роли эксперта-оценщика сравнивает
смысл — это и есть LLM-as-a-judge (Л6).

Запуск:
    python test_suite.py
"""

import json
import statistics
import uuid
from pathlib import Path
from contracts import Chunk
from llm_client import build_client
from orchestrator import Orchestrator

DATASET = Path(__file__).parent / "gold_dataset.json"

# TODO (П6): промпт-судья.
# Он должен вернуть СТРОГО JSON с тремя оценками от 0 до 1 и коротким обоснованием:
#   faithfulness     — ответ не противоречит найденным фрагментам и ничего не выдумывает
#   answer_relevance — ответ отвечает именно на заданный вопрос
#   context_precision— найденные фрагменты действительно относятся к вопросу
# Требуйте JSON явно и покажите пример вывода — иначе разбирать будет нечего.
JUDGE_PROMPT = """Ты — эксперт-судья, оценивающий систему RAG (поиск + генерация ответа).

Тебе будут даны:
- Вопрос: запрос пользователя.
- Ответ: сгенерированный системой ответ.
- Эталон: правильный (ожидаемый) ответ.
- Тип вопроса: direct, cross_section, ambiguous или out_of_scope.
- Фрагменты: контекст, который система нашла в базе знаний.

Оцени систему по трем метрикам от 0.0 до 1.0:

1. Faithfulness (Верность источнику, 0.0–1.0): Опирается ли Ответ ТОЛЬКО на предоставленные Фрагменты?
   - 1.0: Каждое утверждение в ответе подтверждается фрагментами.
   - 0.0: В ответе есть галлюцинации (выдумки) или он противоречит фрагментам.

2. Answer Relevance (Релевантность ответа, 0.0–1.0): Отвечает ли Ответ прямо на Вопрос?
   - 1.0: Ответ полностью решает вопрос пользователя.
   - 0.0: Ответ не по теме или уходит от вопроса.

3. Context Precision (Точность контекста, 0.0–1.0): Относятся ли предоставленные Фрагменты к Вопросу?
   - 1.0: Все фрагменты высоко релевантны вопросу.
   - 0.0: Фрагменты совершенно не связаны с вопросом.

ОСОБОЕ ПРАВИЛО ДЛЯ out_of_scope (вне базы знаний):
Если Тип вопроса — "out_of_scope", то Эталонный ответ: "В базе знаний нет ответа на этот вопрос".
- Context Precision должна быть 0.0 (отметь это в комментарии).
- Faithfulness должна быть 1.0, если Ответ корректно отказывается отвечать (не выдумывает), и 0.0, если он галлюцинирует.

Верни ТОЛЬКО валидный JSON-объект ровно с такой структурой, без markdown-разметки вокруг него:
{
  "faithfulness": 1.0,
  "answer_relevance": 1.0,
  "context_precision": 1.0,
  "comment": "Краткое объяснение здесь"
}
"""


def judge(llm, question: str, answer: str, expected: str, case_type: str, chunks: list[Chunk]) -> dict:
    """Оценить один ответ. Возвращает три метрики и комментарий."""
    from prompts import format_chunks

    context_text = format_chunks(chunks)

    user_prompt = f"""Вопрос: {question}
Ответ: {answer}
Эталон: {expected}
Тип вопроса: {case_type}
Фрагменты:
{context_text}
"""

    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": user_prompt}
    ]

    raw = llm.generate(messages, temperature=0.0)

    raw = raw.strip()
    if raw.startswith("```json"):
        raw = raw[7:]
    if raw.startswith("```"):
        raw = raw[3:]
    if raw.endswith("```"):
        raw = raw[:-3]

    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "context_precision": 0.0,
            "comment": f"Ошибка разбора JSON: {raw[:100]}"
        }


def run() -> None:
    """Прогнать датасет и напечатать отчёт. """
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) < 10:
        print(f"ВНИМАНИЕ: в датасете {len(cases)} вопросов, по критериям П6 нужно 10.\n")

    orchestrator = Orchestrator()
    judge_llm = build_client()
    scores: dict[str, list[float]] = {
        "faithfulness": [], "answer_relevance": [], "context_precision": []
    }

    fail_ids = []

    try:
        for case in cases:
            # Своя сессия на вопрос
            session_id = f"test:{uuid.uuid4()}"
            answer = orchestrator.handle(session_id, case["question"])

            # Достаем чанки, которые ушли в контекст для этого вопроса
            chunks = orchestrator._context.get(session_id, [])

            # Вызываем судью с новыми параметрами
            verdict = judge(
                judge_llm,
                case["question"],
                answer,
                case.get("expected", ""),
                case.get("type", "direct"),
                chunks
            )

            # Если судья вернул нули из-за сбоя разбора
            if verdict.get("comment", "").startswith("Ошибка разбора"):
                fail_ids.append(case["id"])
                print(f"[{case['id']:>2}] СБОЙ РАЗБОРА: {verdict.get('comment')}")
                continue

            for metric in scores:
                scores[metric].append(float(verdict.get(metric, 0.0)))

            flag = "ГАЛЛЮЦИНАЦИЯ" if float(verdict.get("faithfulness", 1)) < 0.5 else "ok"
            print(f"[{case['id']:>2}] {flag:<13} "
                  f"F={verdict.get('faithfulness')} "
                  f"AR={verdict.get('answer_relevance')} "
                  f"CP={verdict.get('context_precision')}")
            print(f"     вопрос: {case['question']}")
            print(f"     ответ:  {answer[:160]}...")
            print(f"     судья:  {verdict.get('comment', '')}\n")
    finally:
        orchestrator.close()

    print("--- Сводка ---")
    for metric, values in scores.items():
        if values:
            print(f"{metric:<18} {statistics.mean(values):.2f}")
    hallucinations = sum(1 for v in scores["faithfulness"] if v < 0.5)
    print(f"Галлюцинаций: {hallucinations} из {len(cases)}")
    if fail_ids:
        print(f"Сбоев разбора: {len(fail_ids)} (id: {fail_ids})")


if __name__ == "__main__":
    run()

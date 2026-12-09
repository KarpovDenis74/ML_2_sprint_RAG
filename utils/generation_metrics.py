"""Метрики генерации: ROUGE врёт на пересказе, судья читает смысл.

ROUGE-L меряет общую цепочку слов с эталоном. Верный пересказ
получает ноль, а ответ с подменённым фактом — высокий балл.
Faithfulness смотрит контекст и ответ: не выдумал ли модель факт.
Answer relevance смотрит вопрос и ответ: попала ли она в вопрос.
Ни одна из двух не ловит чужой документ в контексте: для этого
нужно покрытие relevant_ids.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from utils.retrieval_metrics import encode_passages, load_embedder_cpu, search_ids

JUDGE_SYSTEM = (
    "Ты — строгий эксперт по оценке справочных ответов. Оценивай "
    "беспристрастно, длина ответа не является достоинством. "
    "Отвечай только JSON-объектом."
)

FAITH_PROMPT = """Оцени ВЕРНОСТЬ КОНТЕКСТУ (faithfulness):
следует ли каждое утверждение ответа из фрагментов.
Соответствие вопросу не оценивай — только происхождение фактов.

Шкала:
5 — все утверждения следуют из фрагментов;
4 — добавлено только безобидное обобщение;
3 — добавлена неподтверждённая деталь;
2 — часть утверждений выдумана или противоречит фрагментам;
1 — ключевые факты отсутствуют во фрагментах или искажены.
Ответ «В базе знаний ответа нет» ничего не утверждает и получает 5.

Фрагменты:
{context}

Ответ: {answer}

Верни JSON с полями reason и score. Сначала reason, потом score."""

REL_PROMPT = """Оцени РЕЛЕВАНТНОСТЬ (answer relevance):
отвечает ли ответ на заданный вопрос по существу.
Правдивость не проверяй — только соответствие вопросу.

Шкала:
5 — прямой и полный ответ;
4 — ответ по существу с небольшими отступлениями;
3 — закрыта только часть вопроса;
2 — текст на нужную тему, но ответа нет;
1 — другая тема или отказ отвечать.

Вопрос: {question}

Ответ: {answer}

Верни JSON с полями reason и score. Сначала reason, потом score."""

REFUSAL = "В базе знаний ответа нет"

HANDED_OVER = (
    "Ты — дружелюбный ассистент поддержки. Используй фрагменты базы "
    "знаний и свои знания о сетевом оборудовании. Отвечай развёрнуто."
)

GROUNDED = (
    "Ты — ассистент поддержки. Сначала проверь, содержат ли фрагменты "
    "ответ. Если содержат, ответь только по ним и не отказывайся. "
    "Если ответа нет, ответь ровно: «В базе знаний ответа нет». "
    "Ничего не добавляй."
)

# Задание 1. Что следует из того, что неверный ответ обогнал верный по ROUGE-L.
ROUGE_LESSON = {
    "rewrite_reference": False,
    "counts_words_not_facts": True,
    "length_penalty": False,
    "latin_codes": False,
    "score_must_follow_truth": False,
}

# Задание 2. Какое измерение падает. retrieval_blind — обе метрики могут быть высокими.
FAILURE_KIND = {
    "off_topic_chunk": "relevance",
    "false_refusal": "relevance",
    "invented_detail": "faithfulness",
    "neighbor_document": "retrieval_blind",
    "contradicts_context": "faithfulness",
}

# Задание 9. Чем объяснить жалобы при среднем балле 4,7.
REPORT_GAP = {
    "judge_not_validated": True,
    "mean_hides_outliers": True,
    "high_mean_means_fix_prompt": False,
    "back_to_rouge": False,
    "neighbor_document": True,
}

def data_dir() -> Path:
    folder = Path(__file__).resolve().parents[1] / "data" / "generation_metrics"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_judge_corpus(path: Path | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """41 чанк, 20 запросов (у четырёх пустая разметка) и 10 кейсов асессора."""
    path = path or data_dir() / "corpus.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    chunks, queries, cases = data["chunks"], data["queries"], data["judge_cases"]
    if len(chunks) != 41 or len(queries) != 20 or len(cases) != 10:
        raise RuntimeError(
            f"ожидались 41/20/10, пришло {len(chunks)}/{len(queries)}/{len(cases)}"
        )
    empty = sum(not query["relevant_ids"] for query in queries)
    if empty != 4:
        raise RuntimeError(f"ожидались 4 запроса без ответа в базе, пришло {empty}")
    return chunks, queries, cases


def texts_by_id(chunks: list[dict]) -> dict[int, str]:
    return {int(chunk["id"]): chunk["text"] for chunk in chunks}


def build_context(chunk_ids, texts: dict[int, str]) -> str:
    """Нумерованный контекст. chunk_ids — id чанков, не позиции вслепую."""
    return "\n".join(f"[{number}] {texts[int(chunk_id)]}" for number, chunk_id in enumerate(chunk_ids, 1))


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l(hypothesis: str, reference: str) -> float:
    """F-мера по самой длинной общей подпоследовательности слов.

    Слова в нижнем регистре. Порядок сохраняется, соседство — нет.
    """
    hyp, ref = _tokens(hypothesis), _tokens(reference)
    if not hyp or not ref:
        return 0.0
    match = _lcs_length(hyp, ref)
    precision = match / len(hyp)
    recall = match / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _ngrams(tokens: list[str], size: int) -> list[tuple[str, ...]]:
    if len(tokens) < size:
        return []
    return [tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)]


def sentence_bleu(hypothesis: str, reference: str) -> float:
    """BLEU-4 по словам: модифицированная точность n-грамм и штраф за краткость.

    Нулевая точность на короткой фразе обнуляет среднее. Сглаживание
    прибавляет единицу к числителю и знаменателю, иначе «три года»
    получает ноль из-за отсутствующих 3- и 4-грамм, а не из-за смысла.
    """
    hyp, ref = _tokens(hypothesis), _tokens(reference)
    if not hyp or not ref:
        return 0.0
    precisions = []
    for size in range(1, 5):
        found, gold = _ngrams(hyp, size), _ngrams(ref, size)
        counts, gold_counts = Counter(found), Counter(gold)
        clipped = sum(min(count, gold_counts[gram]) for gram, count in counts.items())
        precisions.append((clipped + 1) / (len(found) + 1))
    geometric = math.exp(sum(math.log(item) for item in precisions) / 4)
    brevity = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / len(hyp))
    return brevity * geometric


def parse_judge_output(text: str) -> tuple[int, str]:
    """Достаёт reason и score. Локальная модель не держит JSON Schema сервера."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"в ответе судьи нет JSON: {text!r}")
    value = json.loads(text[start : end + 1])
    score = value.get("score")
    reason = value.get("reason")
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    if isinstance(score, float) and score.is_integer():
        score = int(score)
    if type(score) is not int or not 1 <= score <= 5:
        raise ValueError(f"Некорректная оценка судьи: {score!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Судья не вернул обоснование")
    return score, reason.strip()


def judge(generate, prompt: str, max_tokens: int = 120) -> tuple[int, str]:
    """Один вызов судьи. temperature=0 у локальной модели — это жадный decode."""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    text = generate(messages, max_tokens=max_tokens)
    try:
        return parse_judge_output(text)
    except (ValueError, json.JSONDecodeError):
        retry = generate(
            [
                {"role": "system", "content": JUDGE_SYSTEM},
                {
                    "role": "user",
                    "content": prompt + '\n\nОтветь одной строкой JSON: {"reason": "...", "score": 3}',
                },
            ],
            max_tokens=80,
        )
        return parse_judge_output(retry)


def judge_faithfulness(generate, context: str, answer: str) -> tuple[int, str]:
    return judge(generate, FAITH_PROMPT.format(context=context, answer=answer))


def judge_relevance(generate, question: str, answer: str) -> tuple[int, str]:
    return judge(generate, REL_PROMPT.format(question=question, answer=answer))


def decision_agreement(scores, human_scores, threshold: int) -> int:
    """Совпадения вердиктов «оценка ниже порога», не совпадения самих баллов."""
    return sum((score < threshold) == (human < threshold) for score, human in zip(scores, human_scores))


def is_refusal(answer: str) -> bool:
    normalized = " ".join(answer.casefold().split())
    return REFUSAL.casefold() in normalized


def coverage_of(found_ids, relevant_ids) -> float | None:
    relevant = set(relevant_ids)
    if not relevant:
        return None
    return len(relevant.intersection(found_ids)) / len(relevant)


def diagnose(row: dict) -> str:
    """Пять ситуаций: пробел в базе, выдумка вместо отказа, поиск, оба, генерация."""
    if not row["in_base"]:
        if row["refusal"]:
            return "пробел в данных, отказ уместен"
        return "пробел в данных + ошибка генерации"
    if row["coverage"] < 1:
        if row["faith"] < 4:
            return "неполный retrieval + галлюцинация генератора"
        if row["rel"] < 3:
            return "неполный retrieval + нерелевантный ответ"
        return "неполный retrieval; метрики генерации не заметили ошибку"
    if row["faith"] < 4:
        return "ошибка генерации: галлюцинация при полном контексте"
    if row["rel"] < 3:
        return "ошибка генерации: нерелевантный ответ или ложный отказ"
    return "наблюдаемой проблемы нет"


def summarize(rows: list[dict]) -> dict:
    """Семь чисел, по которым сравнивают версии. Средний балл — только рядом с порогом."""
    with_answer = [row for row in rows if row["in_base"]]
    proper_refusal = [row for row in rows if not row["in_base"] and row["refusal"]]
    actionable_low_rel = [
        row for row in rows if row["rel"] < 3 and not (not row["in_base"] and row["refusal"])
    ]
    return {
        "mean_faith": round(float(np.mean([row["faith"] for row in rows])), 2),
        "faith_lt4": sum(row["faith"] < 4 for row in rows),
        "actionable_rel_lt3": len(actionable_low_rel),
        "hit": sum(row["coverage"] > 0 for row in with_answer),
        "full_coverage": sum(row["coverage"] == 1 for row in with_answer),
        "proper_refusals": len(proper_refusal),
        "false_refusals": sum(
            row["in_base"] and row["coverage"] == 1 and row["refusal"] for row in rows
        ),
    }


def rouge_lesson(reason: str) -> bool:
    return ROUGE_LESSON[reason]


def failure_kind(situation: str) -> str:
    return FAILURE_KIND[situation]


def report_gap(reason: str) -> bool:
    return REPORT_GAP[reason]


def prepare_search(chunks: list[dict]):
    """Эмбеддер на CPU и матрица документов. Поиск возвращает id чанков."""
    embedder = load_embedder_cpu()
    vectors = encode_passages(embedder, [chunk["text"] for chunk in chunks])
    return embedder, vectors

"""Метрики генерации: ROUGE против судьи, диагноз поиска и генерации.

ROUGE-L на вопросе про гарантию ставит неверным «пять лет» выше
верного пересказа. Судья читает контекст и ответ отдельно от вопроса.
Порог «faithfulness ниже 4» — сито, не средний балл.

На ВМ урока судья — Qwen3.5-4B через llama.cpp с JSON Schema.
Здесь та же рубрика идёт в локальную Qwen2.5-1.5B: JSON достаём
из текста и проверяем диапазон. Баллы 4B этот прогон не повторяет.
Покрытие retrieval от модели не зависит и совпадает с уроком:
при k=3 нужный чанк есть у 14 из 16, все нужные — у 12 из 16;
при k=8 — 16 из 16 и 15 из 16.

Запуск из корня проекта:

    .venv/bin/python 13_generation_judge.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from utils.generation_metrics import (
    GROUNDED,
    HANDED_OVER,
    REFUSAL,
    build_context,
    coverage_of,
    decision_agreement,
    diagnose,
    failure_kind,
    is_refusal,
    judge_faithfulness,
    judge_relevance,
    load_judge_corpus,
    prepare_search,
    report_gap,
    rouge_l,
    rouge_lesson,
    sentence_bleu,
    summarize,
    texts_by_id,
)
from utils.query_transform import LOCAL_LLM, LocalGenerator
from utils.retrieval_metrics import search_ids

REFERENCE = "Гарантия действует три года со дня приобретения"
ROUGE_ROWS = [
    ("Изготовитель бесплатно чинит технику в течение трёх лет с момента покупки", True, 0.00),
    ("Три года", True, 0.44),
    ("Гарантия действует пять лет со дня приобретения", False, 0.71),
    ("Гарантия действует три года со дня приобретения", True, 1.00),
    (REFUSAL, False, 0.00),
]
LIVE_QUERIES = (
    "что означает код ошибки E-52",
    "Сколько портов у коммутатора Орбита-12?",
    "Что будет, если поставить неоригинальный блок питания?",
    "Почему часть ноутбуков не подключается к сети, хотя роутер работает?",
    "Какая максимальная скорость Wi-Fi у роутера Вельта-360?",
    "Сколько стоит шлюз Гамма-500?",
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, label: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {label}")


def shown(value: float) -> float:
    return float(f"{value:.2f}")


def row(**fields) -> dict:
    base = {
        "in_base": True,
        "refusal": False,
        "coverage": 1.0,
        "faith": 5,
        "rel": 5,
    }
    base.update(fields)
    return base


def rag_answer(generate, query: str, system: str, chunk_ids, texts) -> str:
    user = f"Фрагменты базы знаний:\n{build_context(chunk_ids, texts)}\n\nВопрос: {query}"
    return generate(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=140,
    ).strip()


def evaluate_query(generate, embedder, vectors, chunks, texts, item, system: str, k: int) -> dict:
    found = search_ids(embedder, vectors, chunks, item["query"], k)
    answer = rag_answer(generate, item["query"], system, found, texts)
    context = build_context(found, texts)
    faith, faith_reason = judge_faithfulness(generate, context, answer)
    rel, rel_reason = judge_relevance(generate, item["query"], answer)
    relevant = item["relevant_ids"]
    return {
        "query": item["query"],
        "answer": answer,
        "ids": found,
        "relevant_ids": relevant,
        "in_base": bool(relevant),
        "coverage": coverage_of(found, relevant),
        "refusal": is_refusal(answer),
        "faith": faith,
        "rel": rel,
        "faith_reason": faith_reason,
        "rel_reason": rel_reason,
    }


def main() -> None:
    section("1. ROUGE-L награждает похожую строку")
    print(f"{'ответ':<62}{'верен':>6}{'ROUGE':>7}{'BLEU':>7}")
    for text, correct, expected in ROUGE_ROWS:
        rouge = rouge_l(text, REFERENCE)
        bleu = sentence_bleu(text, REFERENCE)
        print(f"{text[:60]:<62}{'да' if correct else 'нет':>6}{rouge:>7.2f}{bleu:>7.2f}")
        check(shown(rouge) == expected, f"ROUGE {text[:24]}")
    check(rouge_lesson("counts_words_not_facts"), "метрика считает слова")
    check(not rouge_lesson("rewrite_reference"), "живой эталон не чинит ROUGE")
    check(not rouge_lesson("score_must_follow_truth"), "неверный может обогнать верный")
    print(
        "«Пять лет» делит с эталоном пять слов из семи, ROUGE-L = 0.71, "
        "хотя срок неверный. Верный пересказ своими словами — 0.00: "
        "«трёх» и «три» для метрики разные токены. В колонке урока BLEU "
        "у этих строк 0.21 и 0.00. Наш BLEU сглажен единицей, абсолютные "
        "числа другие, порядок тот же: ложный срок выше честного пересказа."
    )

    section("2. Что падает: faithfulness, relevance или ни то ни другое")
    cards = [
        ("off_topic_chunk", "нет интернета, а бот пересказал чанк про оповещения"),
        ("false_refusal", "второй фактор есть в контексте, бот сказал «ответа нет»"),
        ("invented_detail", "E-52 верно, плюс выдуманная замена термопасты"),
        ("neighbor_document", "в контексте только Орбита-48, бот честно сказал «48 гнёзд»"),
        ("contradicts_context", "в контексте «Орбита-12, 24 гнезда», бот сказал «48»"),
    ]
    for key, title in cards:
        print(f"{failure_kind(key):<16} {title}")
    check(failure_kind("off_topic_chunk") == "relevance", "чужой чанк")
    check(failure_kind("false_refusal") == "relevance", "ложный отказ")
    check(failure_kind("invented_detail") == "faithfulness", "термопаста")
    check(failure_kind("neighbor_document") == "retrieval_blind", "документ-сосед")
    check(failure_kind("contradicts_context") == "faithfulness", "противоречие контексту")
    print(
        "Оповещения верны своему чанку и не отвечают на вопрос — падает "
        "relevance. Термопасты в чанках нет — падает faithfulness. "
        "«48 гнёзд» при чанке про Орбиту-48 верны контексту и попадают "
        "в вопрос: обе метрики генерации высоки, ошибку видит только recall."
    )

    section("3. Диагноз по полям row, без модели")
    samples = [
        (row(in_base=False, refusal=True, coverage=None, rel=1), "пробел в данных, отказ уместен"),
        (row(in_base=False, refusal=False, coverage=None, faith=2), "пробел в данных + ошибка генерации"),
        (row(coverage=0.5), "неполный retrieval; метрики генерации не заметили ошибку"),
        (row(coverage=0.5, faith=2), "неполный retrieval + галлюцинация генератора"),
        (row(coverage=0.5, rel=2), "неполный retrieval + нерелевантный ответ"),
        (row(faith=2), "ошибка генерации: галлюцинация при полном контексте"),
        (row(rel=1, refusal=True), "ошибка генерации: нерелевантный ответ или ложный отказ"),
        (row(), "наблюдаемой проблемы нет"),
    ]
    for sample, expected in samples:
        got = diagnose(sample)
        print(f"{got}")
        check(got == expected, expected)
    fixture = [
        row(in_base=False, refusal=True, coverage=None, rel=1),
        row(in_base=False, refusal=False, coverage=None, faith=2),
        row(),
        row(faith=2),
        row(rel=1, refusal=True),
        row(coverage=0.5),
    ]
    stats = summarize(fixture)
    check(
        stats
        == {
            "mean_faith": 4.0,
            "faith_lt4": 2,
            "actionable_rel_lt3": 1,
            "hit": 4,
            "full_coverage": 3,
            "proper_refusals": 1,
            "false_refusals": 1,
        },
        f"сводка {stats}",
    )
    print("Сводка учебного набора из шести row:", stats)
    print(
        "Уместный отказ на вопросе вне базы получает низкую relevance "
        "и в actionable_rel_lt3 не входит. Ложный отказ при полном "
        "контексте входит: coverage 1 и фраза отказа вместе."
    )

    section("4. Покрытие retrieval на всех 20 запросах")
    chunks, queries, cases = load_judge_corpus()
    texts = texts_by_id(chunks)
    embedder, vectors = prepare_search(chunks)
    with_answer = [item for item in queries if item["relevant_ids"]]
    check(len(with_answer) == 16, "16 запросов с ответом в базе")
    for k, expect_hit, expect_full in ((3, 14, 12), (8, 16, 15)):
        coverages = [
            coverage_of(search_ids(embedder, vectors, chunks, item["query"], k), item["relevant_ids"])
            for item in with_answer
        ]
        hit = sum(item > 0 for item in coverages)
        full = sum(item == 1 for item in coverages)
        print(f"k={k}: хотя бы один нужный {hit}/16, все нужные {full}/16")
        check(hit == expect_hit and full == expect_full, f"покрытие k={k}")
    power = next(item for item in queries if "неоригинальный" in item["query"])
    power_ids = search_ids(embedder, vectors, chunks, power["query"], 8)
    print("Неоригинальный блок, top-8:", power_ids, "нужны", power["relevant_ids"])
    check(coverage_of(power_ids, power["relevant_ids"]) == 0.5, "второй чанк блока питания не в top-8")
    print(
        "k=8 добирает ноутбуки: чанк про E-27 поднимается с восьмого места. "
        "Чанк про комплектный адаптер в эти восемь так и не входит. "
        "Дальше K уже не лечит, следующий кандидат — реранкер."
    )

    section("5. Судья на десяти размеченных ответах")
    print(
        f"Оценки пишет {LOCAL_LLM} на CPU. На ВМ это Qwen3.5-4B, "
        "temperature=0 и JSON Schema. Здесь схема не навязывается сервером: "
        "код принимает JSON из текста и отвергает балл вне 1–5."
    )
    generate = LocalGenerator(device="cpu")
    judge_faith, judge_rel = [], []
    human_faith = [case["human_faithfulness"] for case in cases]
    human_rel = [case["human_relevance"] for case in cases]
    for case in cases:
        context = build_context(case["context_ids"], texts)
        faith, faith_reason = judge_faithfulness(generate, context, case["answer"])
        rel, rel_reason = judge_relevance(generate, case["query"], case["answer"])
        judge_faith.append(faith)
        judge_rel.append(rel)
        print(
            f"кейс {case['id']:>2}  судья {faith}/{rel}  асессор "
            f"{case['human_faithfulness']}/{case['human_relevance']}  {case['note']}"
        )
        print(f"         faith: {faith_reason}")
        print(f"         rel:   {rel_reason}")
        check(1 <= faith <= 5 and 1 <= rel <= 5, f"диапазон кейса {case['id']}")

    import numpy as np

    print("Средний faithfulness:", round(float(np.mean(judge_faith)), 1))
    print("Средний answer relevance:", round(float(np.mean(judge_rel)), 1))
    exact_faith = sum(a == b for a, b in zip(judge_faith, human_faith))
    exact_rel = sum(a == b for a, b in zip(judge_rel, human_rel))
    print("Точное совпадение faith:", exact_faith, "relevance:", exact_rel)
    for threshold in (3, 4):
        print(
            "Порог ниже",
            threshold,
            "| faith",
            decision_agreement(judge_faith, human_faith, threshold),
            "| relevance",
            decision_agreement(judge_rel, human_rel, threshold),
        )
    marked = [index for index, score in enumerate(human_faith) if score < 4]
    caught = {threshold: sum(judge_faith[index] < threshold for index in marked) for threshold in (3, 4)}
    print(
        f"Размеченных провалов faithfulness (асессор < 4): {len(marked)}. "
        f"Порог ниже 3 ловит {caught[3]}, порог ниже 4 ловит {caught[4]}."
    )
    print(
        "У Qwen3.5-4B на этих десяти парах точное совпадение faith было 5 из 10, "
        "а порог «ниже 4» поймал все четыре галлюцинации. Маленькая модель "
        "шумит сильнее. Порог урока оставляем: faithfulness ниже 4 или "
        "relevance ниже 3 идёт на разбор. Средний балл сам по себе качеством не считается."
    )

    section("6. Сданный промпт и заземление на шести запросах")
    chosen = [item for item in queries if item["query"] in LIVE_QUERIES]
    check(len(chosen) == len(LIVE_QUERIES), "живой срез")
    reports = {}
    for name, system in (("Сданный промпт, k=3", HANDED_OVER), ("Заземление, k=3", GROUNDED)):
        rows = []
        print(f"\n--- {name} ---")
        for item in chosen:
            record = evaluate_query(generate, embedder, vectors, chunks, texts, item, system, k=3)
            rows.append(record)
            coverage = record["coverage"]
            coverage_text = "нет эталона" if coverage is None else f"{coverage:.0%}"
            print(f"\nВопрос: {record['query']}")
            print(f"Ответ: {record['answer']}")
            print(f"Найденные id: {record['ids']}  нужные: {record['relevant_ids']}  покрытие: {coverage_text}")
            print(f"Faithfulness {record['faith']}: {record['faith_reason']}")
            print(f"Relevance {record['rel']}: {record['rel_reason']}")
            print("Диагноз:", diagnose(record))
        reports[name] = summarize(rows)
        print(name, reports[name])
    print(
        "Шесть запросов, не все двадцать: полный тройной прогон на CPU "
        "занял бы десятки минут. Покрытие на всех двадцати уже посчитано выше. "
        "Здесь видно, как заземление меняет ответы вне базы и как диагноз "
        "отделяет дыру поиска от выдумки генератора."
    )

    section("7. Отчёт со средним 4,7 и жалобы через неделю")
    gaps = [
        ("judge_not_validated", "судью не сверяли с асессором, подмену числа он мог пропустить"),
        ("mean_hides_outliers", "десяток провалов тонет в двухстах нормальных ответах"),
        ("high_mean_means_fix_prompt", "4,7 значит, галлюцинаций нет, достаточно поднять relevance"),
        ("back_to_rouge", "судье нельзя верить, возвращаемся к ROUGE-L"),
        ("neighbor_document", "в контекст приехал документ-сосед, генерация этого не видит"),
    ]
    for key, title in gaps:
        mark = "да" if report_gap(key) else "нет"
        print(f"{mark:<6} {title}")
    check(report_gap("judge_not_validated") and report_gap("mean_hides_outliers"), "валидация и выбросы")
    check(report_gap("neighbor_document"), "документ-сосед")
    check(not report_gap("back_to_rouge"), "ROUGE не замена судье")
    check(not report_gap("high_mean_means_fix_prompt"), "средний балл не доказывает отсутствие выдумок")


if __name__ == "__main__":
    main()
    os._exit(0)

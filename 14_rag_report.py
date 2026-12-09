"""Сводный профиль RAG: поиск и генерация на одних 30 запросах, затем одно улучшение.

Окно в 120 символов режет факты посреди слова. recall@5 при этом остаётся
высоким: метрика смотрит на раздел, а в промпт попадает обрывок. Faithfulness
такой ответ не ловит, если модель честно пересказала обрывок или отказалась.
Ловит бинарная correctness — сверка с эталонным фактом.

На этой машине нет CUDA и llama.cpp. Поиск считает multilingual-e5-base на CPU,
реранкер — BAAI/bge-reranker-v2-m3 на CPU, ответы и судья — Qwen2.5-1.5B.
Метрики поиска совпадают с прогоном урока на всех 30 запросах. Генерацию
урок гонял Qwen3.5-4B по всем 30; здесь живой прогон — срез из восьми
запросов, на которых виден рваный чанк, промах поиска и честный отказ.
Баллы 4B этот срез не повторяет.

Запуск из корня проекта:

    .venv/bin/python 14_rag_report.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

from utils.query_transform import LOCAL_LLM, LocalGenerator
from utils.rag_profile import (
    JUDGE_CORRECT,
    JUDGE_FAITH,
    JUDGE_RELEV,
    SYSTEM,
    beyond_single_rag,
    bootstrap_ci,
    diagnosis_of,
    encode_chunks,
    gold_texts,
    index_docs,
    load_embedder_cpu,
    load_knowledge_base,
    mrr,
    naive_split,
    parse_score,
    precision_at_k,
    precision_ceiling,
    recall_at_k,
    rerank_claim,
    reranked_search,
    search_chunks,
    sentence_split,
)
from utils.rerank import load_reranker

# Срез для локальной модели. Индексы — позиции в knowledge_base.json.
# 0 и 2 — факты, которые окно не разрубило. 5 и 9 — разрубило.
# 16 — нужный раздел не попал в top-5. 20 и 21 — попал один из двух.
# 28 — ответа в базе нет, эталон сам является отказом.
SLICE = (0, 2, 5, 9, 16, 20, 21, 28)

RETRIEVAL = ["precision@5", "recall@5", "MRR"]
KIND_TABLE = pd.DataFrame(
    {
        "precision@5": [0.220, 0.200, 0.300, 0.183],
        "recall@5": [1.000, 1.000, 0.917, 0.875],
        "MRR": [1.000, 1.000, 0.889, 0.708],
    },
    index=pd.Index(["exact", "gap", "multi", "semantic"], name="kind"),
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)


def check(condition: bool, label: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {label}")


def shown(value: float) -> str:
    return f"{value:.3f}"


def retrieval_frame(embedder, vecs, chunks, owners, queries, search_fn) -> pd.DataFrame:
    rows = []
    for query in queries:
        _ctx, got = search_fn(embedder, vecs, chunks, owners, query["query"])
        rows.append(
            {
                "kind": query["kind"],
                "query": query["query"],
                "precision@5": precision_at_k(got, query["relevant_docs"]),
                "recall@5": recall_at_k(got, query["relevant_docs"]),
                "MRR": mrr(got, query["relevant_docs"]),
            }
        )
    return pd.DataFrame(rows)


def dense(embedder, vecs, chunks, owners, query, k=5):
    return search_chunks(embedder, vecs, chunks, owners, query, k)


def numbered(chunks: list[str]) -> str:
    return "\n".join(f"[{index}] {chunk}" for index, chunk in enumerate(chunks, 1))


def answer_messages(query: str, chunks: list[str]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"Фрагменты базы знаний:\n{numbered(chunks)}\n\nВопрос: {query}",
        },
    ]


def judge_messages(kind: str, question: str, context: list[str], answer: str, gold: str) -> list[dict]:
    ctx = numbered(context)
    if kind == "faith":
        system, user = JUDGE_FAITH, f"ФРАГМЕНТЫ:\n{ctx}\n\nОТВЕТ: {answer}"
    elif kind == "relevance":
        system, user = JUDGE_RELEV, f"ВОПРОС: {question}\n\nОТВЕТ: {answer}"
    else:
        system, user = JUDGE_CORRECT, (
            f"ВОПРОС: {question}\nЭТАЛОННЫЙ ФАКТ: {gold}\n\nОТВЕТ: {answer}"
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def read_score(generator, messages, binary: bool) -> int:
    """Цифра из короткого ответа. Повтор добавляет требование, если её нет."""
    text = generator(messages, max_tokens=8)
    try:
        return parse_score(text, binary=binary)
    except ValueError:
        reminder = "Верни только одну цифру: 1 или 0." if binary else "Верни только одну цифру от 1 до 5."
        text = generator(
            messages + [{"role": "user", "content": reminder}],
            max_tokens=4,
        )
        return parse_score(text, binary=binary)


def main() -> None:
    section("1. Матрица диагнозов: две карточки, которые легко положить не туда")
    # Карточка с precision 0.194 при одном релевантном разделе.
    # Потолок precision@5 = 1/5 = 0.2. 0.194 — это потолок, а не поломка.
    check(diagnosis_of("precision_near_ceiling") == "нечего", "precision у потолка")
    # recall 0.41 и низкая relevance, но факт в базе есть.
    # Низкая relevance здесь следствие: чанк не доехал. Чинить поиск.
    check(diagnosis_of("low_recall_fact_in_base") == "поиск", "факт в базе, recall низкий")
    check(diagnosis_of("low_recall_high_faith") == "поиск", "низкий recall, честный отказ")
    check(diagnosis_of("high_recall_low_faith") == "генерация", "чанк был, модель дописала")
    check(diagnosis_of("high_scores_low_relevance") == "данные", "ответ честный и мимо вопроса")
    check(diagnosis_of("truncated_context") == "данные", "обрывки при высоком recall")
    print("precision@5 = 0,194 при одном релевантном разделе и recall@5 = 0,97 → чинить нечего.")
    print("Потолок равен 0,200. Остальные четыре слота релевантными стать не могут.")
    print("recall@5 = 0,41 и relevance = 1,7, когда факт в базе есть → чинить поиск.")
    print("Низкая relevance показывает симптом. Раздел в промпт не попал.")
    print("recall@5 = 0,41 и faithfulness = 4,8 → тоже поиск: генератор честно сказал, что ответа нет.")
    print("recall@5 = 0,95 и faithfulness = 2,6 → генерация: чанк в промпте, модель дописала своё.")
    print("recall@5 = 0,9, faithfulness = 4,9, correctness = 0,9, relevance = 2,1 → данные.")
    print("Ответ опирается на контекст и передаёт эталон, но эталон мимо вопроса.")
    print("recall@5 = 0,93, faithfulness = 4,9, correctness = 0,6, в контексте обрывки → чанкинг.")

    section("2. Реранкер на 30 запросах и одном расхождении")
    check(rerank_claim("one_flip_is_noise"), "один запрос — шум")
    check(not rerank_claim("two_metrics_prove_it"), "две метрики на тех же 30 не доказательство")
    check(rerank_claim("need_a_larger_set"), "набор надо расширять")
    check(rerank_claim("latency_is_a_cost"), "утроенная задержка — цена")
    check(not rerank_claim("mrr_alone_ships"), "рост MRR не релиз")
    print("recall@5 0,867 → 0,900 — это один запрос из 30. Интервал такой разницы накрывает ноль.")
    print("Согласованный рост MRR на тех же запросах — тот же эксперимент, второе измерение.")
    print("Задержка 120 → 380 мс взвешивается вместе с недоказанным приростом.")

    section("3. Задачи, которые одношаговый поиск не приобретает")
    check(beyond_single_rag("count_under_price"), "агрегация по каталогу")
    check(beyond_single_rag("fastest_of_my_orders"), "сравнение заказов пользователя")
    check(beyond_single_rag("delivery_versus_last_year"), "разница версий")
    check(not beyond_single_rag("payment_methods"), "способы оплаты лежат в одном разделе")
    check(not beyond_single_rag("return_without_box"), "возврат без коробки — обычный факт")
    print("«Сколько товаров дешевле 5000» считается по каталогу, а не находится в чанке.")
    print("«Какой из трёх моих заказов пришёл быстрее» требует заказы пользователя.")
    print("«Что изменилось в доставке с прошлого года» требует версии и явное сравнение.")
    print("Способы оплаты и возврат без упаковки — обычные вопросы к базе знаний.")

    section("4. Нарезка и потолок precision")
    docs, queries = load_knowledge_base()
    chunks, owners = index_docs(docs, naive_split)
    sent_chunks, sent_owners = index_docs(docs, sentence_split)
    check(len(chunks) == 108, f"наивных чанков {len(chunks)}")
    check(chunks.count(".") == 1, "окно отрезало точку отдельным чанком")
    check(len(sent_chunks) == 112, f"чанков по предложениям {len(sent_chunks)}")
    ceiling = precision_ceiling(queries, k=5)
    check(shown(ceiling) == "0.240", f"потолок {ceiling}")
    print(f"Фиксированное окно 120 символов: {len(chunks)} чанков, среди них один «.».")
    print(f"Те же 120 символов по границам предложений: {len(sent_chunks)} чанков.")
    print(f"В разметке в среднем {np.mean([len(q['relevant_docs']) for q in queries]):.1f} раздела на запрос.")
    print(f"Потолок precision@5 = 1.2 / 5 = {ceiling:.3f}.")

    section("5. Профиль поиска на 30 запросах")
    print("Эмбеддер multilingual-e5-base, CPU. Префиксы query: и passage:.")
    embedder = load_embedder_cpu()
    vecs = encode_chunks(embedder, chunks)
    sent_vecs = encode_chunks(embedder, sent_chunks)
    report = retrieval_frame(embedder, vecs, chunks, owners, queries, dense)
    means = report[RETRIEVAL].mean()
    check(shown(means["precision@5"]) == "0.220", "precision")
    check(shown(means["recall@5"]) == "0.933", "recall")
    check(shown(means["MRR"]) == "0.861", "MRR")
    by_kind = report.groupby("kind")[RETRIEVAL].mean().round(3).reindex(KIND_TABLE.index)
    for kind in KIND_TABLE.index:
        for column in RETRIEVAL:
            check(
                shown(by_kind.loc[kind, column]) == shown(KIND_TABLE.loc[kind, column]),
                f"{kind} {column}",
            )
    print(report[RETRIEVAL].mean().round(3).to_string())
    print()
    print(by_kind.to_string())
    print()
    print("precision@5 = 0,220 при потолке 0,240. Абсолютно низкое число сидит у потолка.")
    print("Самый слабый срез поиска — semantic: recall@5 0,875 и MRR 0,708.")
    print("exact и gap поиск закрывает полностью. У multi recall@5 0,917: один из двух разделов теряется.")
    missed = report[report["recall@5"] < 1][["kind", "query", "recall@5", "MRR"]]
    print("Запросы, где нужный раздел не доехал целиком:")
    print(missed.to_string(index=False))

    section("6. Что лежит в промпте у двух разрезанных фактов")
    for index in (5, 9):
        query = queries[index]
        ctx, got = search_chunks(embedder, vecs, chunks, owners, query["query"], k=5)
        print(f"\n{query['query']}")
        print(f"эталон: {query['gold']} | разделы в выдаче: {got} | recall@5 = {recall_at_k(got, query['relevant_docs']):.0f}")
        for number, chunk in enumerate(ctx, 1):
            print(f"  [{number}] {chunk}")
    print()
    print("У Орбита-48 название обрывается на «два блока», а «370 ватт» начинается со слова «питания».")
    print("У Пульсара-7 первое слово температуры разрезано: в промпт приходит «ройство сохраняет…».")
    print("Раздел в обоих случаях найден, поэтому recall@5 равен 1. Ломается содержимое слота.")

    section("7. Перенарезка: те же 120 символов, границы предложений")
    sent_report = retrieval_frame(embedder, sent_vecs, sent_chunks, sent_owners, queries, dense)
    sent_means = sent_report[RETRIEVAL].mean()
    check(shown(sent_means["precision@5"]) == "0.220", "sentence precision")
    check(shown(sent_means["recall@5"]) == "0.933", "sentence recall")
    check(shown(sent_means["MRR"]) == "0.846", "sentence MRR")
    delta, low, high = bootstrap_ci(report["recall@5"], sent_report["recall@5"])
    check(shown(delta) == "0.000" and shown(low) == "-0.100" and shown(high) == "0.100", "ДИ recall")
    print(f"precision@5 {shown(sent_means['precision@5'])}  recall@5 {shown(sent_means['recall@5'])}  MRR {shown(sent_means['MRR'])}")
    print(f"recall@5  Δ={delta:+.3f}  95% ДИ [{low:+.3f}; {high:+.3f}]  ноль внутри интервала")
    print("Перенарезка не меняет, какой раздел найден. Она меняет, цела ли фраза внутри чанка.")
    for index in (5, 9):
        query = queries[index]
        ctx, _got = search_chunks(embedder, sent_vecs, sent_chunks, sent_owners, query["query"], k=5)
        print(f"\n{query['query']}")
        for number, chunk in enumerate(ctx[:3], 1):
            print(f"  [{number}] {chunk}")
    print()
    print("Предложение про Пульсар-7 теперь целое и стоит перед предложением про диапазон.")
    print("«370 ватт» тоже целое предложение. Название модели — в соседнем чанке, уже без обрыва слова.")

    section("8. Реранкер поверх старой нарезки: top-20 → top-5")
    print("Cross-encoder BAAI/bge-reranker-v2-m3, CPU.")
    reranker = load_reranker("cpu")

    def search_b(embedder, doc_vecs, chunks, owners, query):
        return reranked_search(embedder, reranker, doc_vecs, chunks, owners, query)

    started = time.perf_counter()
    rerank_report = retrieval_frame(embedder, vecs, chunks, owners, queries, search_b)
    rerank_seconds = time.perf_counter() - started
    rerank_means = rerank_report[RETRIEVAL].mean()
    check(shown(rerank_means["precision@5"]) == "0.233", "rerank precision")
    check(shown(rerank_means["recall@5"]) == "0.967", "rerank recall")
    check(shown(rerank_means["MRR"]) == "0.851", "rerank MRR")
    recall_delta, recall_low, recall_high = bootstrap_ci(report["recall@5"], rerank_report["recall@5"])
    print(f"precision@5 {shown(rerank_means['precision@5'])}  recall@5 {shown(rerank_means['recall@5'])}  MRR {shown(rerank_means['MRR'])}")
    print(
        f"recall@5  Δ={recall_delta:+.3f}  95% ДИ [{recall_low:+.3f}; {recall_high:+.3f}]  "
        "ноль внутри интервала"
    )
    check(recall_low <= 0 <= recall_high, "recall реранкера не доказан")

    sent_times = []
    for query in queries:
        tick = time.perf_counter()
        search_chunks(embedder, sent_vecs, sent_chunks, sent_owners, query["query"], k=5)
        sent_times.append((time.perf_counter() - tick) * 1000)
    rerank_times = []
    for query in queries:
        tick = time.perf_counter()
        reranked_search(embedder, reranker, vecs, chunks, owners, query["query"])
        rerank_times.append((time.perf_counter() - tick) * 1000)
    sent_ms = float(np.median(sent_times))
    rerank_ms = float(np.median(rerank_times))
    print(f"Прогон метрик реранкера занял {rerank_seconds:.0f} с на 30 запросов.")
    print(f"Медиана поиска по перенарезанной базе: {sent_ms:.0f} мс.")
    print(f"Медиана поиска с реранкером: {rerank_ms:.0f} мс.")
    print("На T4 урока те же ступени занимали около 9 мс и 183 мс. Здесь обе ступени на CPU.")
    check(rerank_ms > sent_ms * 10, "реранкер заметно дороже поиска")

    section("9. Генерация на срезе: базовая нарезка, золотой контекст, два кандидата")
    print(f"Модель {LOCAL_LLM}, жадная генерация, CPU.")
    print("Восемь запросов. На каждом — ответ и три оценки судьи для базовой выдачи,")
    print("затем correctness на золотых разделах, на перенарезке и на реранкере.")
    print("Урок на Qwen3.5-4B по всем 30 получил correctness 0,667 → 0,833 у перенарезки")
    print("и 0,867 у реранкера, при faithfulness = 5,0 на каждом запросе. Здесь другие числа.")
    generator = LocalGenerator(LOCAL_LLM, device="cpu")
    rows = []
    for number, index in enumerate(SLICE, 1):
        query = queries[index]
        print(f"\n[{number}/{len(SLICE)}] {query['kind']} | {query['query']}", flush=True)
        print(f"    эталон: {query['gold']}", flush=True)
        contexts = {
            "база": search_chunks(embedder, vecs, chunks, owners, query["query"], k=5)[0],
            "золото": gold_texts(docs, query["relevant_docs"]),
            "предложения": search_chunks(embedder, sent_vecs, sent_chunks, sent_owners, query["query"], k=5)[0],
            "реранкер": reranked_search(embedder, reranker, vecs, chunks, owners, query["query"])[0],
        }
        row = {"kind": query["kind"], "query": query["query"]}
        for name, ctx in contexts.items():
            answer = generator(answer_messages(query["query"], ctx), max_tokens=80)
            correct = read_score(
                generator,
                judge_messages("correct", query["query"], ctx, answer, query["gold"]),
                binary=True,
            )
            row[f"{name}:correct"] = correct
            row[f"{name}:answer"] = answer.replace("\n", " ")
            if name == "база":
                row["faithfulness"] = read_score(
                    generator,
                    judge_messages("faith", query["query"], ctx, answer, query["gold"]),
                    binary=False,
                )
                row["relevance"] = read_score(
                    generator,
                    judge_messages("relevance", query["query"], ctx, answer, query["gold"]),
                    binary=False,
                )
            print(f"    {name:12} correct={correct}  {row[f'{name}:answer'][:180]}", flush=True)
        print(f"    судья базы: faithfulness={row['faithfulness']}  relevance={row['relevance']}", flush=True)
        rows.append(row)

    scored = pd.DataFrame(rows)
    print()
    for column in ("база:correct", "золото:correct", "предложения:correct", "реранкер:correct"):
        print(f"{column:22} {scored[column].mean():.3f}")
    print(f"faithfulness на базе   {scored['faithfulness'].mean():.3f}")
    print(f"relevance на базе      {scored['relevance'].mean():.3f}")
    for title, column in (
        ("перенарезка", "предложения:correct"),
        ("реранкер", "реранкер:correct"),
        ("золотой контекст", "золото:correct"),
    ):
        before = scored["база:correct"]
        after = scored[column]
        delta, low, high = bootstrap_ci(before, after)
        fixed = int(((before == 0) & (after == 1)).sum())
        broken = int(((before == 1) & (after == 0)).sum())
        if low > 0:
            verdict = "на этом срезе нижняя граница выше нуля"
        elif high < 0:
            verdict = "на этом срезе верхняя граница ниже нуля"
        else:
            verdict = "на этом срезе ноль внутри интервала"
        print(f"{title:16} Δ={delta:+.3f}  95% ДИ [{low:+.3f}; {high:+.3f}]  {verdict}")
        print(f"{'':16} починилось {fixed}, сломалось {broken}")
    print()
    print("Срез из восьми запросов ловит только крупный сдвиг. Ноль в интервале")
    print("оставляет решение за механизмом и ценой, как в уроке на полном наборе.")
    print(f"Перенарезка ничего не добавляет к запросу: медиана {sent_ms:.0f} мс, рваных слов больше нет.")
    print(f"Реранкер оставляет старую нарезку и добавляет медиану {rerank_ms:.0f} мс на каждый запрос.")
    print("Порядок урока тот же: сначала данные и чанкинг, реранкер — поверх уже целых чанков.")

    section("10. Что сходится с уроком на полном наборе")
    print("Чанков 108 и 112, одиночная точка, потолок precision 0,240.")
    print("Поиск: precision@5 0,220, recall@5 0,933, MRR 0,861 и та же таблица по типам.")
    print("Перенарезка: recall@5 без изменений, ДИ [−0,100; +0,100], MRR 0,846.")
    print("Реранкер: precision@5 0,233, recall@5 0,967, MRR 0,851, ДИ recall включает ноль.")
    print("Correctness, faithfulness и цена в миллисекундах на CUDA в этом прогоне другие:")
    print("судья и генератор — Qwen2.5-1.5B, реранкер считает на CPU, живых ответов восемь.")


if __name__ == "__main__":
    main()
    os._exit(0)

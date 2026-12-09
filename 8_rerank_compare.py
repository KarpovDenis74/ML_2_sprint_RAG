"""Bi-encoder отбирает top-20, cross-encoder оставляет top-5.

Корпус — замкнутый срез русского MIRACL: 500 документов и 15 запросов,
у каждого размечено не меньше трёх релевантных. Сначала виден порядок
до и после реранкера на трёх запросах. Затем precision@5 и latency
одноступенчатого поиска и связки с bge-reranker-v2-m3.

Запуск из корня проекта:

    .venv/bin/python 8_rerank_compare.py

Первый запуск качает реранкер, около 2 ГБ. Векторы e5 после этого
берутся из data/rerank.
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
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np

from utils.embeddings import E5_QUERY_PREFIX, pick_device
from utils.rerank import (
    FINAL_K,
    N_CANDIDATES,
    ensure_bi_vectors,
    load_rerank_slice,
    load_reranker,
    missed_relevant,
    needs_rerank,
    precision_at_k,
    rerank,
    retrieve,
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {detail}")


def main() -> None:
    section("1. Почему cross-encoder не пускают на весь корпус")
    print(
        "Bi-encoder кодирует документ без запроса. Вектор считается заранее, "
        "на запрос остаётся один прогон и поиск по индексу. Поэтому он "
        "остаётся первой ступенью и на сотнях тысяч страниц."
    )
    print(
        "Cross-encoder смотрит запрос и документ вместе: токены запроса "
        "видят токены документа. Отдельного вектора, который можно положить "
        "в индекс, у него нет. На 800 тысячах страниц один запрос — это "
        "800 тысяч прогонов. В этом цена схемы, а не в том, что оценку "
        "некуда записать между перезапусками."
    )

    section("2. Срез и модели")
    device = pick_device()
    corpus, queries, relevant = load_rerank_slice()
    doc_vecs, query_vecs, bi = ensure_bi_vectors(corpus, queries, device=device)
    print(f"Устройство: {device}")
    print(f"Корпус: {len(corpus)} документов, запросов: {len(queries)}")
    print("Первый запрос:", queries[0])
    check(len(corpus) == 500 and len(queries) == 15, f"{len(corpus)} {len(queries)}")
    check(queries[0].startswith("Как называлась Симбирская губерния"), queries[0])
    check(queries[1].startswith("Погиб польский президент"), queries[1])
    check(queries[2].startswith("Женщины Византии"), queries[2])
    check(all(len(ids) >= 3 for ids in relevant), "у запроса меньше трёх релевантных")

    print("Грузим реранкер BAAI/bge-reranker-v2-m3…")
    reranker = load_reranker(device)

    section("3. Три запроса до и после реранкинга")
    print(
        "Плюс стоит у документа из разметки. Реранкер переставляет только "
        "те 20 кандидатов, которые уже отобрал bi-encoder."
    )
    order_changed = False
    for index in range(3):
        query = queries[index]
        candidates = retrieve(query_vecs[index], doc_vecs, n=N_CANDIDATES)
        reranked = rerank(query, candidates, corpus, reranker, k=FINAL_K)
        gold = relevant[index]
        check(set(reranked) <= {int(item) for item in candidates}, "реранкер добавил документ вне top-20")
        if [int(item) for item in candidates[:FINAL_K]] != reranked:
            order_changed = True
        print(f"\nЗапрос: {query}")
        print("  Биэнкодер top-5 (до реранкинга):")
        _print_hits(candidates[:FINAL_K], corpus, gold)
        print("  После реранкинга top-5:")
        _print_hits(reranked, corpus, gold)
    check(order_changed, "реранкер не сдвинул ни один из трёх списков")

    section("4. Precision@5 и latency")
    print(
        "Сравнивать удобнее precision@5: доля релевантных среди пяти "
        "отданных документов. Recall ответил бы, какую часть всей разметки "
        "мы нашли, а вопрос урока другой — стало ли в итоговой пятёрке "
        "больше верных. Двадцать пар первого запроса прогоняются заранее, "
        "чтобы в таблицу не попала компиляция первого вызова."
    )
    warmup = retrieve(query_vecs[0], doc_vecs, n=N_CANDIDATES)
    rerank(queries[0], warmup, corpus, reranker, k=FINAL_K)
    bi.encode(E5_QUERY_PREFIX + queries[0], normalize_embeddings=True)

    single_scores, two_scores = [], []
    single_seconds = two_seconds = 0.0
    for index, query in enumerate(queries):
        gold = relevant[index]

        started = time.perf_counter()
        query_vec = bi.encode(E5_QUERY_PREFIX + query, normalize_embeddings=True)
        candidates = retrieve(query_vec, doc_vecs, n=N_CANDIDATES)
        single_top = candidates[:FINAL_K]
        single_seconds += time.perf_counter() - started

        started = time.perf_counter()
        query_vec = bi.encode(E5_QUERY_PREFIX + query, normalize_embeddings=True)
        candidates = retrieve(query_vec, doc_vecs, n=N_CANDIDATES)
        two_top = rerank(query, candidates, corpus, reranker, k=FINAL_K)
        two_seconds += time.perf_counter() - started

        single_scores.append(precision_at_k(single_top, gold))
        two_scores.append(precision_at_k(two_top, gold))

    count = len(queries)
    single_p = float(np.mean(single_scores))
    two_p = float(np.mean(two_scores))
    single_ms = single_seconds / count * 1000
    two_ms = two_seconds / count * 1000
    print(f"{'Подход':<30}{'precision@5':>13}{'Латенси/запрос, мс':>22}")
    print(f"{'Биэнкодер (одноэтапный)':<30}{single_p:>13.3f}{single_ms:>22.1f}")
    print(f"{'Биэнкодер + реранкер':<30}{two_p:>13.3f}{two_ms:>22.1f}")
    print(
        f"\nНа учебной видеокарте T4 в уроке было 0.707 → 0.760 и 7.8 → 61.4 мс, "
        f"примерно восьмикратный рост времени. Здесь {single_p:.3f} → {two_p:.3f}, "
        f"время выросло в {two_ms / single_ms:.1f} раза. Абсолютные миллисекунды "
        "зависят от машины: на CPU вторая ступень дорожает сильнее, чем на GPU. "
        "Главный множитель — число пар, то есть N."
    )
    check(two_p + 0.02 >= single_p, f"реранкер уронил precision: {single_p:.3f} -> {two_p:.3f}")

    section("5. Что реранкер починить не может")
    lost_at_20 = 0
    lost_at_50 = 0
    marked = 0
    for index, gold in enumerate(relevant):
        top50 = retrieve(query_vecs[index], doc_vecs, n=50)
        marked += len(gold)
        lost_at_20 += len(missed_relevant(top50[:N_CANDIDATES], gold))
        lost_at_50 += len(missed_relevant(top50, gold))
    print(
        f"В разметке {marked} релевантных документов. Вне top-20 их {lost_at_20}, "
        f"вне top-50 — {lost_at_50}."
    )
    if lost_at_20 == 0:
        print(
            "На этом срезе корпус собран вокруг размеченных документов, и bi-encoder "
            "положил их все в top-20. Прирост precision — перестановка внутри списка, "
            "а не новые находки. Увеличивать N здесь нечего. На полном корпусе "
            "документ за границей top-N реранкер не добавит: более тяжёлая модель "
            "сортирует только то, что уже пришло. Тогда поднимают N или ставят "
            "рядом лексический поиск."
        )
    else:
        print(
            f"Часть разметки до второй ступени не дошла. Из {lost_at_20} пропусков "
            f"top-20 в top-50 остаётся не хватать {lost_at_50}. Эти документы "
            "реранкер не вернёт, пока первая ступень их не отдаст."
        )
    check(lost_at_50 <= lost_at_20, "расширение списка увеличило потери")

    section("6. Когда вторую ступень не ставят")
    scenarios = [
        (
            "Личные заметки, запрос знакомыми словами",
            dict(corpus_is_large=False, error_is_costly=False, latency_is_tight=False),
            False,
        ),
        (
            "Подсказки по ленте, ответ за десятки миллисекунд",
            dict(corpus_is_large=True, error_is_costly=False, latency_is_tight=True),
            False,
        ),
        (
            "FAQ магазина, 200 коротких ответов",
            dict(corpus_is_large=False, error_is_costly=False, latency_is_tight=False),
            False,
        ),
        (
            "Клинические протоколы, формулировки близкие, ждать можно",
            dict(corpus_is_large=True, error_is_costly=True, latency_is_tight=False),
            True,
        ),
        (
            "Судебная практика, миллион документов, ошибка дорогая",
            dict(corpus_is_large=True, error_is_costly=True, latency_is_tight=False),
            True,
        ),
    ]
    for title, kwargs, expected in scenarios:
        use_rerank = needs_rerank(**kwargs)
        label = "bi-encoder + cross-encoder" if use_rerank else "только bi-encoder"
        print(f"{label:<28} {title}")
        check(use_rerank is expected, title)


def _print_hits(indices, corpus: list[str], gold: set[int]) -> None:
    for rank, index in enumerate(indices, 1):
        index = int(index)
        mark = "+" if index in gold else " "
        print(f"    {mark} {rank}. #{index:03d} {corpus[index][:70]}...")


if __name__ == "__main__":
    main()
    os._exit(0)

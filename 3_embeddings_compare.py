"""Две открытые модели эмбеддингов на одном FAQ и одних запросах.

multilingual-e5-base ждёт префиксы ``query:`` и ``passage:`` и выдаёт
768 чисел. BAAI/bge-m3 префиксов не ждёт и выдаёт 1024. Шкалы косинуса
у них разные, поэтому сравнивается порядок чанков и precision@3
на ручной разметке, а не само число сходства.

На ВМ урока модели считают на CUDA. Здесь берётся то, что есть
на машине: Apple GPU, если он доступен, иначе CPU. Формулы те же.

Запуск из корня проекта:

    .venv/bin/python 2_embeddings_compare.py

Первый запуск скачивает веса: e5-base около 1.1 ГБ, bge-m3 около 2.3 ГБ.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.disable(logging.WARNING)

from utils.embeddings import (
    BGE_M3_MODEL,
    E5_MODEL,
    QUERIES,
    RELEVANT,
    cosine_similarity_matrix,
    encode_before_normalize,
    embed_bgem3,
    embed_e5_docs,
    embed_e5_queries,
    evaluate,
    hit_at_k,
    l2_distance_matrix,
    load_embedder,
    load_faq_corpus,
    nearest_by_distance,
    pick_device,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    top_k,
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {detail}")


def show_top(name: str, sim_row: np.ndarray, corpus: list[str], k: int = 3) -> list[int]:
    indices = [int(item) for item in top_k(sim_row, k=k)]
    print(f"  {name} top-{k}:")
    for rank, index in enumerate(indices, start=1):
        preview = corpus[index][:60].replace("\n", " ")
        print(f"    {rank}. #{index:02d} (cos={sim_row[index]:.3f}) {preview}...")
    return indices


def main() -> None:
    corpus = load_faq_corpus()
    device = pick_device()
    section("1. Корпус, устройство и размер вектора")
    print(
        f"Чанков: {len(corpus)}. Запросов: {len(QUERIES)}. "
        f"Считать будем на {device}: CUDA в уроке, на этом Mac — mps или cpu."
    )
    print("E5 кодирует запрос и документ по-разному. BGE-M3 — одинаково.")

    started = time.perf_counter()
    e5 = load_embedder(E5_MODEL, device)
    e5_load = time.perf_counter() - started
    started = time.perf_counter()
    e5_docs = embed_e5_docs(e5, corpus)
    e5_queries = embed_e5_queries(e5, QUERIES)
    e5_encode = time.perf_counter() - started

    started = time.perf_counter()
    bge = load_embedder(BGE_M3_MODEL, device)
    bge_load = time.perf_counter() - started
    started = time.perf_counter()
    bge_docs = embed_bgem3(bge, corpus)
    bge_queries = embed_bgem3(bge, QUERIES)
    bge_encode = time.perf_counter() - started

    print(f"e5-base: docs {e5_docs.shape}, queries {e5_queries.shape}")
    print(f"bge-m3 : docs {bge_docs.shape}, queries {bge_queries.shape}")
    print(
        f"Загрузка e5 {e5_load:.1f} с, расчёт векторов {e5_encode * 1000:.0f} мс. "
        f"Загрузка bge {bge_load:.1f} с, расчёт векторов {bge_encode * 1000:.0f} мс."
    )
    check(e5_docs.shape == (50, 768), str(e5_docs.shape))
    check(bge_docs.shape == (50, 1024), str(bge_docs.shape))
    check(np.allclose(np.linalg.norm(e5_docs, axis=1), 1.0, atol=1e-3), "e5 не единичной длины")
    check(np.allclose(np.linalg.norm(bge_docs, axis=1), 1.0, atol=1e-3), "bge не единичной длины")

    section("2. После нормализации косинус — это скалярное произведение")
    # У этого чекпоинта Normalize — модуль модели, поэтому encode
    # уже отдаёт единичные векторы. Формулу показываем на растянутой
    # копии: так выглядит вектор, у которого длина ещё не убрана.
    unit_doc = embed_e5_docs(e5, corpus[:1])[0]
    unit_query = embed_e5_queries(e5, QUERIES[:1])[0]
    long_doc = unit_doc * 2.4
    short_query = unit_query * 0.6
    raw_dot = float(short_query @ long_doc)
    raw_cos = raw_dot / (float(np.linalg.norm(short_query)) * float(np.linalg.norm(long_doc)))
    unit_dot = float(unit_query @ unit_doc)
    print(
        f"Норма вектора из encode: {np.linalg.norm(unit_doc):.4f}. "
        "Слой Normalize уже стоит внутри модели, флаг encode её не отменяет."
    )
    print(
        f"Если тот же вектор растянуть, скалярное произведение становится {raw_dot:.3f}, "
        f"а косинус остаётся {raw_cos:.3f}."
    )
    print(
        f"После приведения к длине 1 произведение снова равно косинусу: {unit_dot:.3f}. "
        "Индекс считает одно умножение и не хранит нормы."
    )
    check(abs(np.linalg.norm(unit_doc) - 1) < 1e-3, "encode не вернул единичный вектор")
    check(abs(raw_dot - raw_cos) > 0.1, "растяжение не развело произведение и косинус")
    check(abs(unit_dot - raw_cos) < 1e-3, f"нормализация сдвинула угол: {unit_dot} vs {raw_cos}")

    section("3. Почему для фраз берут косинус, а не L2")
    # До слоя Normalize длина — свойство mean pooling, не смысла.
    pooled_docs = encode_before_normalize(e5, ["passage: " + text for text in corpus])
    pooled_query = encode_before_normalize(e5, ["query: " + QUERIES[3]])
    lengths = np.linalg.norm(pooled_docs, axis=1)
    print(
        f"Длины 50 векторов до нормализации: "
        f"min {lengths.min():.2f}, медиана {np.median(lengths):.2f}, max {lengths.max():.2f}."
    )
    pooled_cos = (pooled_query @ pooled_docs.T)[0] / (
        np.linalg.norm(pooled_query, axis=1) * lengths
    )
    pooled_l2 = l2_distance_matrix(pooled_query, pooled_docs)[0]
    cos_top = [int(item) for item in top_k(pooled_cos, k=5)]
    l2_top = [int(item) for item in nearest_by_distance(pooled_l2, k=5)]
    print(f"Запрос «{QUERIES[3]}»")
    print(f"  косинус: {cos_top}")
    print(f"  L2:      {l2_top}")
    for index in sorted(set(cos_top) | set(l2_top)):
        print(
            f"  #{index:02d}  cos={pooled_cos[index]:.3f}  L2={pooled_l2[index]:.3f}  "
            f"длина={lengths[index]:.2f}  {corpus[index][:68]}"
        )
    if cos_top != l2_top:
        print(
            "Порядок разный. L2 штрафует вектор за длину, хотя направление "
            "уже близко к запросу. Косинус на длину не смотрит."
        )
    else:
        print(
            "На этом запросе топ совпал: длины чанков оказались близки, "
            "и L2 не успел переставить соседей. На корпусе с разным "
            "разбросом длин перестановка появляется."
        )

    section("4. Топ-3 двух моделей")
    sim_e5 = cosine_similarity_matrix(e5_queries, e5_docs)
    sim_bge = cosine_similarity_matrix(bge_queries, bge_docs)
    found = {"e5-base": [], "bge-m3 ": []}
    for index, query in enumerate(QUERIES):
        print(f"Запрос: {query}")
        found["e5-base"].append(show_top("e5-base", sim_e5[index], corpus))
        found["bge-m3 "].append(show_top("bge-m3 ", sim_bge[index], corpus))
        print()
    # На очевидных запросах обе модели ставят верный чанк первым.
    check(found["e5-base"][0][0] == 22 and found["bge-m3 "][0][0] == 22, "пароль")
    check(found["e5-base"][1] == [8, 10, 9] and found["bge-m3 "][1] == [8, 10, 9], "доставка")
    check(found["e5-base"][2][0] == 17 and found["bge-m3 "][2][0] == 17, "возврат")
    check(found["e5-base"][3][0] == 0 and found["bge-m3 "][3][0] == 0, "гарантия")
    # Криптовалюта: bge находит единственный верный чанк, e5 в топ-3 его нет.
    check(29 in found["bge-m3 "][4], "bge не нашёл чанк про криптовалюту")
    check(29 not in found["e5-base"][4], "e5 неожиданно нашёл криптовалюту")
    print(
        "Шкалы несравнимы. У e5 топ-1 обычно 0.85–0.90, у bge 0.65–0.75. "
        "Это не «bge хуже»: он сильнее разводит близкие и далёкие тексты. "
        "Смотреть нужно на порядок, не на абсолютный косинус."
    )
    e5_flat = sim_e5.ravel()
    bge_flat = sim_bge.ravel()
    print(
        f"Все пары запрос–чанк. e5 min/median/max: "
        f"{e5_flat.min():.3f} / {np.median(e5_flat):.3f} / {e5_flat.max():.3f}. "
        f"bge: {bge_flat.min():.3f} / {np.median(bge_flat):.3f} / {bge_flat.max():.3f}."
    )

    section("5. Префикс query: у E5 — не украшение")
    bare = e5.encode(QUERIES, normalize_embeddings=True, show_progress_bar=False)
    bare = np.asarray(bare)
    sim_bare = cosine_similarity_matrix(bare, e5_docs)
    print("Тот же e5, но запросы без «query:». Документы по-прежнему с «passage:».")
    for index, query in enumerate(QUERIES):
        with_prefix = found["e5-base"][index]
        without = [int(item) for item in top_k(sim_bare[index], k=3)]
        mark = "тот же порядок" if with_prefix == without else "порядок сменился"
        print(f"  {query}")
        print(f"    с префиксом:    {with_prefix}")
        print(f"    без префикса:   {without}  — {mark}")
    mean_with = evaluate("e5 с query:", sim_e5, QUERIES, RELEVANT)
    mean_without = evaluate("e5 без query:", sim_bare, QUERIES, RELEVANT)
    print(
        f"\nСреднее precision@3 стоит на месте: {mean_with:.3f} и {mean_without:.3f}. "
        "Меняется состав ошибок. Без «query:» чанк про криптовалюту поднимается "
        "в топ-3, а из ответа про возврат выпадает один из трёх верных чанков. "
        "Префикс двигает геометрию запроса, даже когда среднее по пяти запросам то же."
    )

    section("6. Precision@3 на разметке, и почему не recall")
    print(
        "Разметка: пароль {22, 23}, Петербург {8}, возврат {14, 15, 17}, "
        "холодильник {0, 6}, криптовалюта {29}."
    )
    mean_e5 = evaluate("multilingual-e5-base", sim_e5, QUERIES, RELEVANT)
    mean_bge = evaluate("BAAI/bge-m3", sim_bge, QUERIES, RELEVANT)
    print(f"\nИтог: e5-base {mean_e5:.3f} vs bge-m3 {mean_bge:.3f}")
    check(abs(mean_e5 - 0.4) < 1e-9 and abs(mean_bge - 0.4) < 1e-9, f"{mean_e5} vs {mean_bge}")

    print("\nРядом recall@3, hit@3 и MRR. Precision их не заменяет, но на этом корпусе он ровнее.")
    print(f"{'запрос':<42} {'P e5':>6} {'R e5':>6} {'P bge':>6} {'R bge':>6} {'MRR e5':>7} {'MRR bge':>8}")
    for index, query in enumerate(QUERIES):
        e5_top = top_k(sim_e5[index], k=3)
        bge_top = top_k(sim_bge[index], k=3)
        relevant = RELEVANT[index]
        print(
            f"{query[:42]:<42} "
            f"{precision_at_k(e5_top, relevant):6.2f} "
            f"{recall_at_k(e5_top, relevant):6.2f} "
            f"{precision_at_k(bge_top, relevant):6.2f} "
            f"{recall_at_k(bge_top, relevant):6.2f} "
            f"{reciprocal_rank(sim_e5[index], relevant):7.2f} "
            f"{reciprocal_rank(sim_bge[index], relevant):8.2f}"
        )
    hits_e5 = sum(hit_at_k(top_k(sim_e5[i]), RELEVANT[i]) for i in range(len(QUERIES)))
    hits_bge = sum(hit_at_k(top_k(sim_bge[i]), RELEVANT[i]) for i in range(len(QUERIES)))
    print(
        f"hit@3: e5 нашёл хоть один верный чанк в {hits_e5:.0f} запросах из 5, "
        f"bge — в {hits_bge:.0f}. Hit не видит, что e5 на возврате собрал все три "
        "релевантных, а на криптовалюте не собрал ни одного."
    )
    print(
        "Ничья 0.400 складывается по-разному. На возврате e5 забирает все три "
        "соседних чанка (P@3 = 1), bge на третье место кладёт соседний, но не "
        "размеченный. На криптовалюте наоборот: bge ставит #29 первым, e5 отдаёт "
        "топ трём почти равным чанкам про оплату вообще. Где релевантных меньше, "
        "чем k, потолок precision@3 — 0.33, даже если первый ответ верный."
    )
    print(
        "bge-m3 примерно вдвое тяжелее (568M против 278M) и пишет вектор длиннее "
        "(1024 против 768). На 50 чанках это незаметно. На миллионе — память "
        "индекса и время прохода. При равном precision@3 легче оставить e5-base."
    )


if __name__ == "__main__":
    main()
    # Отчёт уже напечатан. На MPS фоновые потоки torch иногда не отпускают
    # интерпретатор, и процесс остаётся висеть после main.
    os._exit(0)

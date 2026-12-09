"""Flat, IVF и HNSW на одном корпусе: скорость, память, recall.

Корпус — 100 000 русских пассажей MIRACL, векторы — multilingual-e5-base,
768 координат, уже нормализованные. Запросы — следующие 100 пассажей
того же потока, не пользовательские вопросы: так видно, совпадает ли
выдача приближённого индекса с точным перебором.

IndexFlatIP — эталон, recall = 1, время растёт как N.
IVFFlat смотрит nprobe ячеек из nlist. HNSW ходит по графу с шириной
efSearch. Оба быстрее перебора на большом N и иногда теряют соседа.

Запуск из корня проекта:

    .venv/bin/python 4_faiss_compare.py

Первый запуск качает срез MIRACL и считает эмбеддинги. Дальше читает
data/faiss/*.npy. Файлы индексов тоже остаются там.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from utils.faiss_index import (
    build_flat,
    build_hnsw,
    build_ivf,
    cache_dir,
    index_size_mb,
    load_or_build_vectors,
    nlist_for,
    recall_at_k,
    search_time,
    topk_overlap,
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {detail}")


def main() -> None:
    section("1. Корпус и векторы")
    print(
        "100 000 пассажей — корпус, ещё 100 — запросы. Длина текста от 100 "
        "до 1000 символов, как в уроке. Эмбеддер e5-base, префиксы passage: "
        "и query:. FAISS ищет по скалярному произведению, оно равно косинусу."
    )
    started = time.perf_counter()
    corpus_vecs, query_vecs, corpus_texts, query_texts = load_or_build_vectors()
    print(
        f"Корпус: {corpus_vecs.shape}, запросы: {query_vecs.shape}, "
        f"тип {corpus_vecs.dtype}. Подготовка заняла {time.perf_counter() - started:.1f} с."
    )
    check(corpus_vecs.shape == (100_000, 768), str(corpus_vecs.shape))
    check(query_vecs.shape == (100, 768), str(query_vecs.shape))
    norms = np.linalg.norm(corpus_vecs[:32], axis=1)
    check(np.allclose(norms, 1.0, atol=1e-3), f"нормы {norms[:3]}")
    print(f"Пример пассажа-запроса: {query_texts[0][:140]}…")

    section("2. Десять тысяч векторов: перебор ещё дешёвый")
    small = corpus_vecs[:10_000]
    few_queries = query_vecs[:10]
    flat_small = build_flat(small)
    ivf_small = build_ivf(small, nlist=100, nprobe=16)
    _, flat_ids = flat_small.search(few_queries, 5)
    _, ivf_ids = ivf_small.search(few_queries, 5)
    overlap = topk_overlap(flat_ids, ivf_ids)
    flat_secs = search_time(flat_small, few_queries, k=5)
    ivf_secs = search_time(ivf_small, few_queries, k=5)
    print(f"{'Индекс':<16}{'Поиск 10 зпр., с':>20}")
    print(f"{'IndexFlatIP':<16}{flat_secs:>20.5f}")
    print(f"{'IndexIVFFlat':<16}{ivf_secs:>20.5f}")
    print(f"\nСовпадение top-5 IVF (nlist=100, nprobe=16) с точным поиском: {overlap:.2f}")
    print(
        "На 10 000 перебор укладывается в миллисекунды. IVF быстрее, но "
        "выигрыш в абсолютных цифрах маленький. Совпадение ниже 1 — это "
        "граница ячейки: сосед лежал в списке, который не вошёл в 16 ближайших."
    )
    print(
        "Урок на ВМ получил overlap 0.96 и 0.00155 с против 0.00031 с. "
        "Абсолютное время зависит от BLAS и числа ядер. Доля совпадения "
        "плавает вместе с эмбеддингами: другой прогон модели — другие соседи."
    )
    check(0.5 <= overlap <= 1.0, f"overlap {overlap}")

    section("3. Два размера корпуса: Flat, IVF, HNSW")
    print(
        "recall@10 считается относительно IndexFlat на том же срезе. "
        "nprobe=16 и efSearch=64 взяты из урока и специально не подогнаны "
        "друг к другу: сравнивать скорость честно только при близком recall."
    )
    print(
        f"{'Размер':>8}{'Индекс':<16}{'Build, с':>10}"
        f"{'Размер, МБ':>12}{'Поиск, с':>10}{'recall@10':>12}"
    )
    rows: dict[tuple[int, str], dict] = {}
    held: dict[str, object] = {}
    flat_ref_large = None
    folder = cache_dir()
    for n_vectors in (10_000, 100_000):
        vecs = np.ascontiguousarray(corpus_vecs[:n_vectors])
        nlist = nlist_for(n_vectors)
        flat_ref = build_flat(vecs)
        if n_vectors == 100_000:
            flat_ref_large = flat_ref
        builders = [
            ("IndexFlat", lambda v: build_flat(v)),
            ("IVFFlat", lambda v, nlist=nlist: build_ivf(v, nlist, nprobe=16)),
            ("HNSW", lambda v: build_hnsw(v)),
        ]
        for name, build in builders:
            started = time.perf_counter()
            index = build(vecs)
            build_s = time.perf_counter() - started
            size = index_size_mb(index, folder / f"{name}_{n_vectors}.faiss")
            secs = search_time(index, query_vecs)
            rec = recall_at_k(index, flat_ref, query_vecs)
            rows[(n_vectors, name)] = {"build": build_s, "size": size, "search": secs, "recall": rec}
            print(
                f"{n_vectors:>8}{name:<16}{build_s:>10.2f}"
                f"{size:>12.2f}{secs:>10.5f}{rec:>12.3f}"
            )
            if n_vectors == 100_000:
                held[name] = index

    flat_10 = rows[(10_000, "IndexFlat")]
    flat_100 = rows[(100_000, "IndexFlat")]
    ivf_100 = rows[(100_000, "IVFFlat")]
    hnsw_100 = rows[(100_000, "HNSW")]
    hnsw_10 = rows[(10_000, "HNSW")]
    ivf_10 = rows[(10_000, "IVFFlat")]
    gap_10 = flat_10["search"] / max(min(ivf_10["search"], hnsw_10["search"]), 1e-9)
    gap_100 = flat_100["search"] / max(min(ivf_100["search"], hnsw_100["search"]), 1e-9)
    growth = flat_100["search"] / max(flat_10["search"], 1e-9)
    print(
        f"\nПеребор подорожал в {growth:.1f} раза при росте корпуса в 10 раз. "
        f"Его отрыв от более быстрого из ANN: на 10 тысячах ×{gap_10:.1f}, "
        f"на 100 тысячах ×{gap_100:.1f}."
    )
    print(
        f"Память на 100 тысячах: Flat {flat_100['size']:.1f} МБ, "
        f"IVF {ivf_100['size']:.1f} МБ, HNSW {hnsw_100['size']:.1f} МБ. "
        "Лишние мегабайты HNSW — рёбра графа, M·2·4 байта на вектор. "
        "IVF добавляет центроиды и номера списков, почти ничего сверх векторов."
    )
    print(
        f"recall@10 на 100 тысячах: IVF {ivf_100['recall']:.3f} при nprobe=16 "
        f"из {nlist_for(100_000)} ячеек (это {16 / nlist_for(100_000):.1%} пространства), "
        f"HNSW {hnsw_100['recall']:.3f} при efSearch=64. "
        "На 10 тысячах те же 16 ячеек — уже 16% пространства, поэтому recall IVF там выше."
    )
    check(abs(flat_10["recall"] - 1.0) < 1e-9 and abs(flat_100["recall"] - 1.0) < 1e-9, "flat recall")
    check(growth > 3, f"перебор почти не вырос: {growth}")
    check(gap_100 > gap_10, f"разрыв не вырос: {gap_10} -> {gap_100}")
    check(hnsw_100["size"] > flat_100["size"] > 300, "размер HNSW")
    check(hnsw_100["recall"] > ivf_100["recall"], "HNSW должен держать recall выше IVF при этих параметрах")

    section("4. Кривая nprobe и efSearch на 100 тысячах")
    print(
        "Рычаги крутятся на уже построенном индексе. nlist и M при этом "
        "не меняются: комнаты в доме те же, меняется только число комнат "
        "и ширина обхода."
    )
    ivf_large = held["IVFFlat"]
    hnsw_large = held["HNSW"]
    print(f"{'параметр':<22}{'поиск, с':>12}{'recall@10':>12}")
    previous = 0.0
    for nprobe in (1, 4, 16, 32, 64):
        ivf_large.nprobe = nprobe
        secs = search_time(ivf_large, query_vecs)
        rec = recall_at_k(ivf_large, flat_ref_large, query_vecs)
        print(f"{'IVF nprobe=' + str(nprobe):<22}{secs:>12.5f}{rec:>12.3f}")
        check(rec + 1e-9 >= previous, f"recall упал при nprobe={nprobe}")
        previous = rec
    previous = 0.0
    for ef_search in (16, 32, 64, 128, 256):
        hnsw_large.hnsw.efSearch = ef_search
        secs = search_time(hnsw_large, query_vecs)
        rec = recall_at_k(hnsw_large, flat_ref_large, query_vecs)
        print(f"{'HNSW efSearch=' + str(ef_search):<22}{secs:>12.5f}{rec:>12.3f}")
        check(rec + 1e-9 >= previous, f"recall упал при efSearch={ef_search}")
        previous = rec
    print(
        "Если перед моделью стоит реранкер, индексу достаточно положить "
        "нужный пассаж в широкую корзину: порядок поправит вторая ступень. "
        "Тогда recall@10 около 0.9 ещё приемлем. Без реранкера топ уходит "
        "в промпт как есть, и планку поднимают хотя бы к 0.95. "
        "На этой таблице видно, какой nprobe или efSearch эту планку берёт, "
        "а какой уже нет."
    )

    section("5. Что выбрать")
    print(
        "До десятков тысяч и когда нужен recall ровно 1 — IndexFlat. "
        "Приближённый индекс там почти ничего не экономит в абсолютных миллисекундах."
    )
    print(
        "Сотни тысяч и больше, память есть, корпус пересобирают целиком — HNSW. "
        "Он дороже по памяти и по сборке графа, зато recall держится при росте N."
    )
    print(
        "Десятки миллионов и жёсткий лимит RAM — IVF, дальше со сжатием IVFPQ. "
        "Граф HNSW на таком объёме перестаёт влезать. Удалять из HNSW тоже плохо: "
        "рвётся связность, поэтому частые точечные правки проще переживать пересборкой."
    )
    print(
        "Две карточки, которые легко перепутать. «Даёт точный ответ и служит "
        "эталоном» — это IndexFlat, не IVF. «Качество регулируют числом "
        "проверяемых ячеек» — это IVF, параметр nprobe, а не Flat: у Flat "
        "ячеек нет."
    )
    preview = corpus_texts[int(flat_ids[0][0])][:160].replace("\n", " ")
    print(f"\nПервый точный сосед первого короткого запроса: {preview}…")


if __name__ == "__main__":
    main()
    # На MPS процесс иногда не завершается после эмбеддера. Отчёт уже напечатан.
    os._exit(0)

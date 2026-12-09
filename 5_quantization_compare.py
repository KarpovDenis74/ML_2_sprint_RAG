"""Сжатие одного и того же корпуса: float32, int8 и PQ.

10 000 русских пассажей MIRACL, векторы multilingual-e5-base, 768 чисел.
Запросы — следующие 50 пассажей с префиксом query:. Эталон — IndexFlatIP.
int8 режет 4 байта до 1. PQ заменяет подвекторы номерами центроидов.
Recall@5 — доля точной пятёрки, которую сжатый индекс сумел повторить.

Запуск из корня проекта:

    .venv/bin/python 5_quantization_compare.py

Нужны векторы из 4_faiss_compare.py. Пятьдесят запросов докодируются один раз.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from utils.faiss_index import build_flat, cache_dir, index_size_mb, recall_at_k, search_time
from utils.quantization import (
    N_CORPUS,
    build_pq,
    build_scalar_quantizer,
    bytes_for,
    load_lesson_vectors,
    pq_overhead_bytes,
    recall_from_ids,
    rescore_ids,
    truncate_normalize,
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {detail}")


def main() -> None:
    section("1. Когда сжатие вообще нужно")
    scenarios = [
        ("10 тысяч × 384, ноутбук", 10_000, 384),
        ("2 миллиона × 1024, 128 ГБ RAM", 2_000_000, 1024),
        ("10 миллионов × 1536, одна GPU", 10_000_000, 1536),
        ("30 миллионов × 1024, GPU 24 ГБ", 30_000_000, 1024),
    ]
    print(f"{'сценарий':<36}{'float32, ГБ':>14}")
    for name, count, dim in scenarios:
        gib = bytes_for(count, dim) / 1024**3
        print(f"{name:<36}{gib:>14.2f}")
    print(
        "10 тысяч коротких векторов — около 15 МБ, сжатие не нужно. "
        "2 миллиона × 1024 — около 8 ГБ: в 128 ГБ влезает, но задержку "
        "уже имеет смысл снижать. 10 и 30 миллионов рядом с языковой "
        "моделью на одной видеокарте не помещаются: там сжатие критично."
    )

    section("2. Три индекса на 10 тысячах")
    corpus, queries, query_texts = load_lesson_vectors()
    dim = corpus.shape[1]
    print(f"Корпус: {corpus.shape}, запросы: {queries.shape}. Пример запроса: {query_texts[0][:120]}…")
    check(corpus.shape == (N_CORPUS, 768), str(corpus.shape))
    check(np.allclose(np.linalg.norm(corpus[:8], axis=1), 1.0, atol=1e-2), "корпус не единичной длины")

    folder = cache_dir() / "quant"
    folder.mkdir(parents=True, exist_ok=True)
    flat = build_flat(corpus)
    sq = build_scalar_quantizer(corpus)
    pq96 = build_pq(corpus, M=96)

    print(f"\n{'Индекс':<24}{'Размер, МБ':>12}{'Поиск 50 зпр., с':>20}{'сжатие':>10}")
    measured = {}
    for name, index in (
        ("IndexFlatIP", flat),
        ("IndexScalarQuantizer", sq),
        ("IndexPQ (M=96)", pq96),
    ):
        size = index_size_mb(index, folder / f"{name}.faiss")
        secs = search_time(index, queries, k=5)
        measured[name] = size
        ratio = measured["IndexFlatIP"] / size if name != "IndexFlatIP" else 1.0
        print(f"{name:<24}{size:>12.2f}{secs:>20.4f}{ratio:>9.1f}x")

    flat_mb = measured["IndexFlatIP"]
    sq_mb = measured["IndexScalarQuantizer"]
    pq_mb = measured["IndexPQ (M=96)"]
    codes = N_CORPUS * 96 / 1e6
    books = pq_overhead_bytes(dim, 96) / 1e6
    print(
        f"\nint8: {flat_mb:.2f} → {sq_mb:.2f} МБ, около {flat_mb / sq_mb:.1f}×. "
        "Каждая из 768 координат стала одним байтом вместо четырёх."
    )
    print(
        f"Коды PQ M=96 сами по себе {codes:.2f} МБ — это честные 32× к "
        f"{flat_mb:.2f} МБ. Кодовые книги добавляют ещё {books:.2f} МБ "
        f"(96 книг × 256 центроидов × 8 чисел float32). На диске вышло {pq_mb:.2f} МБ, "
        "около 18×, а не 32×. На десяти миллионах книги те же, и доля накладных расходов тает."
    )
    print(
        "Поиск int8 на CPU не обязан быть быстрее Flat: Flat считает скалярное "
        "произведение через BLAS, а int8 ещё декодирует уровни. Надёжный выигрыш "
        "int8 — память. Ускорение смотрят отдельным замером."
    )
    check(abs(flat_mb - 30.72) < 0.05, f"flat {flat_mb}")
    check(abs(sq_mb - 7.69) < 0.15, f"sq {sq_mb}")
    check(abs(pq_mb - 1.75) < 0.15, f"pq {pq_mb}")

    section("3. Recall@5: где сжатие перестаёт быть допустимым")
    print(
        "Порог зависит от пайплайна. С реранкером первой ступени хватает "
        "recall@5 около 0.90: порядок поправит вторая. Без реранкера топ-5 "
        "уходит в промпт как есть, и разумная планка — хотя бы 0.95."
    )
    print(f"{'Метод':<26}{'Сжатие':>8}{'Размер, МБ':>12}{'recall@5':>12}")
    sq_recall = recall_at_k(sq, flat, queries, k=5)
    print(f"{'IndexScalarQuantizer':<26}{'4x':>8}{sq_mb:>12.2f}{sq_recall:>12.3f}")

    pq_recalls = []
    pq_by_m = {96: pq96}
    for subspaces in (384, 192, 96, 48):
        index = pq_by_m.get(subspaces) or build_pq(corpus, M=subspaces)
        ratio = (dim * 4) // subspaces
        size = index_size_mb(index, folder / f"pq_{subspaces}.faiss")
        score = recall_at_k(index, flat, queries, k=5)
        pq_recalls.append(score)
        print(f"{'IndexPQ (M=' + str(subspaces) + ')':<26}{str(ratio) + 'x':>8}{size:>12.2f}{score:>12.3f}")

    print(
        f"\nint8 держит recall@5 = {sq_recall:.3f}: потеря в несколько процентов, "
        "порог 0.95 ещё взят. У PQ падение нелинейное. Мягкий M=384 (8× по кодам) "
        "ещё может удержаться около 0.9. Дальше, к M=192 и ниже, подвектор становится "
        "слишком длинным, центроид перестаёт быть похож на исходный кусок, и recall рушится."
    )
    check(sq_recall > 0.9, f"int8 recall {sq_recall}")
    check(all(left + 1e-9 >= right for left, right in zip(pq_recalls, pq_recalls[1:])), str(pq_recalls))
    check(pq_recalls[0] > pq_recalls[-1] + 0.3, str(pq_recalls))
    print(
        "На учебном выводе урока int8 был 0.976, PQ шёл 0.920 / 0.692 / 0.496 / 0.260. "
        "Последняя цифра зависит от среза и от того, считались ли векторы в fp16. "
        "Порог и место обрыва — нет: первым ниже 0.9 уходит PQ, не int8."
    )

    section("4. Пересчёт: широкий список, точный порядок")
    _, wide = pq96.search(queries, 50)
    _, exact = flat.search(queries, 5)
    rough = recall_at_k(pq96, flat, queries, k=5)
    rescued_ids = rescore_ids(corpus, queries, wide, k=5)
    rescued = recall_from_ids(exact, rescued_ids)
    print(
        f"PQ M=96, сразу top-5: recall@5 = {rough:.3f}. "
        f"Тот же индекс отдаёт top-50, их переоцениваем скалярным произведением "
        f"по float32 и оставляем 5: recall@5 = {rescued:.3f}."
    )
    print(
        "Вторая ступень смотрит не на весь корпус, а на полсотни кандидатов. "
        "Агрессивный PQ можно оставить ради памяти, если нужные соседи ещё "
        "попадают в широкий список. Если их там нет, пересчёт уже не поможет."
    )
    check(rescued + 1e-9 >= rough, f"пересчёт ухудшил recall: {rough} -> {rescued}")

    section("5. Обрезка e5 — это не Matryoshka")
    print(
        "У Matryoshka-модели первые координаты сами по себе остаются вектором "
        "для поиска. e5-base так не учили. Ниже — тот же корпус, но оставлены "
        "только первые координаты и вектор заново нормирован."
    )
    _, exact_ids = flat.search(queries, 5)
    print(f"{'координат':>12}{'recall@5 к полному':>22}")
    for kept in (768, 512, 256, 128):
        short_corpus = truncate_normalize(corpus, kept)
        short_queries = truncate_normalize(queries, kept)
        short_index = build_flat(short_corpus)
        _, short_ids = short_index.search(short_queries, 5)
        score = recall_from_ids(exact_ids, short_ids)
        print(f"{kept:>12}{score:>22.3f}")
    print(
        "Полные 768 координат почти повторяют эталон. Если цифра чуть ниже 1, "
        "это ничья по скалярному произведению: два соседа с одним счётом "
        "меняются местами. Настоящая потеря начинается с обрезки до 512."
    )
    print(
        "Падение здесь — цена обрезки модели, которую к этому не готовили. "
        "У text-embedding-3, jina-v3 и gemini-embedding укороченный префикс "
        "теряет куда меньше. Поверх такого префикса int8 сжимает ещё вчетверо: "
        "1536 → 512 — это 3×, int8 — ещё 4×, вместе 12×."
    )

    section("6. Что оставить")
    print(
        "Памяти хватает и recall должен быть около 0.95 и выше — int8. "
        "Четыре раза меньше места, соседи почти те же."
    )
    print(
        "Индекс должен поместиться любой ценой — PQ с самым большим M, "
        "при котором recall ещё выше порога. На этом корпусе это район 8× "
        "по кодам. Жёстче — только вместе с пересчётом по полным векторам."
    )
    print(
        "e5 не укорачивают. Сначала другая модель, если нужен Matryoshka, "
        "и только потом квантование поверх короткого вектора."
    )


if __name__ == "__main__":
    main()
    os._exit(0)

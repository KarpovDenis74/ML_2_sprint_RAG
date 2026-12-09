"""Один корпус базы знаний в Chroma и в Qdrant.

100 чанков, четыре категории, эмбеддер multilingual-e5-base. Запрос
«сроки и условия возврата средств» без фильтра цепляет поддержку, юридический
раздел и финансы. Фильтр по категории оставляет только юридические формулировки.
Chroma возвращает расстояние, Qdrant — сходство, и для одной и той же записи
они складываются в единицу.

Запуск из корня проекта:

    .venv/bin/python 6_vector_db_compare.py

Если на localhost:6333 уже отвечает Qdrant из Docker, пример пишет туда.
Иначе клиент открывает data/vectordb/qdrant и вызывает те же методы.
Сервер урока поднимается так:

    docker run -d -p 6333:6333 \\
      -v "$(pwd)/qdrant_storage:/qdrant/storage" \\
      qdrant/qdrant
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from utils.vector_db import (
    COLLECTION,
    KB_QUERY,
    build_chroma_collection,
    build_qdrant_collection,
    category_filter,
    category_since_filter,
    choose_store,
    data_dir,
    ensure_kb_vectors,
    load_kb_corpus,
    metadata_rows,
    open_chroma,
    open_qdrant,
    qdrant_hits,
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {detail}")


def main() -> None:
    section("1. Где FAISS уже не хватает")
    print(
        "Индекс FAISS — массив векторов в памяти и целочисленный id. "
        "После выхода процесса его нет, пока файл не прочитают обратно через "
        "faiss.read_index. Категория, источник и дата в этот файл не входят."
    )
    print(
        "Постфильтр режет уже готовый топ-K. Ниже это видно на цифрах: "
        "из трёх ближайших без фильтра юридическим оказывается не каждый, "
        "и десятку из одной категории так не набрать."
    )

    section("2. Корпус и векторы")
    folder = data_dir()
    corpus = load_kb_corpus(folder / "corpus.json")
    texts = [item["text"] for item in corpus]
    metas = metadata_rows(corpus)
    vectors, query_vec = ensure_kb_vectors(texts, KB_QUERY, folder)
    print(f"Чанков: {len(texts)}, эмбеддинги: {vectors.shape}")
    print("Пример метаданных:", metas[1])
    check(vectors.shape == (100, 768), str(vectors.shape))
    check(query_vec.shape == (768,), str(query_vec.shape))

    section("3. Chroma: коллекция, фильтр, расстояние")
    chroma = open_chroma(folder / "chroma")
    collection = build_chroma_collection(chroma, vectors, texts, metas)
    print("Записей в коллекции:", collection.count())
    check(collection.count() == 100, str(collection.count()))

    filtered = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=3,
        where={"category": "юридический"},
    )
    plain = collection.query(query_embeddings=[query_vec.tolist()], n_results=3)
    print(f"\nЗапрос: {KB_QUERY!r} | фильтр category='юридический'")
    _print_chroma(filtered)
    plain_categories = [item["category"] for item in plain["metadatas"][0]]
    print("\nБез фильтра категории первых трёх:", plain_categories)
    legal_in_plain = sum(category == "юридический" for category in plain_categories)
    print(
        f"Постфильтр этих трёх по категории «юридический» оставляет {legal_in_plain} "
        f"из 3. Индекс уже отдал чужие разделы, и добрать выдачу нечем."
    )
    check(legal_in_plain < 3, str(plain_categories))
    check(
        all(item["category"] == "юридический" for item in filtered["metadatas"][0]),
        str(filtered["metadatas"][0]),
    )

    # Новый клиент на той же папке читает коллекцию после перезапуска процесса.
    del collection, chroma
    reopened = open_chroma(folder / "chroma")
    persisted = reopened.get_collection(COLLECTION)
    print("После повторного открытия записей:", persisted.count())
    check(persisted.count() == 100, "chroma не сохранила коллекцию")
    del persisted, reopened

    section("4. Qdrant: тот же поиск, сходство вместо расстояния")
    qdrant, mode = open_qdrant(folder / "qdrant")
    print(
        "Режим:",
        "сервер localhost:6333" if mode == "server" else "локальная папка data/vectordb/qdrant",
    )
    if mode == "local":
        print(
            "Docker на этой машине не отвечает на 6333. Локальный клиент вызывает "
            "create_collection, upsert и query_points так же, как клиент сервера. "
            "Индекс по payload на локальном клиенте скорость не меняет — "
            "для этого нужен сервер. Фильтр при этом всё равно внутри поиска."
        )
    build_qdrant_collection(qdrant, vectors, metas)
    print("Записей в коллекции:", qdrant.count(COLLECTION).count)

    hits = qdrant_hits(qdrant, query_vec, limit=3, query_filter=category_filter("юридический"))
    print(f"\nЗапрос: {KB_QUERY!r} | фильтр category='юридический'")
    for hit in hits:
        payload = hit.payload
        print(
            f"  score={hit.score:.3f} [{payload['category']}/{payload['source']}] "
            f"{texts[int(hit.id)]}"
        )
    check(all(hit.payload["category"] == "юридический" for hit in hits), "фильтр Qdrant пропустил чужую категорию")
    check([int(hit.id) for hit in hits] == [int(item) for item in filtered["ids"][0]], "порядок Chroma и Qdrant разошёлся")

    print("\nОдна близость, две записи:")
    print(f"{'текст':<52}{'dist Chroma':>12}{'score Qdrant':>14}{'сумма':>8}")
    for doc, dist, hit in zip(filtered["documents"][0], filtered["distances"][0], hits):
        total = dist + hit.score
        print(f"{doc[:50]:<52}{dist:>12.3f}{hit.score:>14.3f}{total:>8.3f}")
        check(abs(total - 1.0) < 0.02, f"dist + score = {total}")

    section("5. Дата тоже внутри поиска")
    cutoff = 20251001
    chroma_dated = reopened_query(folder / "chroma", query_vec, cutoff)
    qdrant_dated = qdrant_hits(
        qdrant,
        query_vec,
        limit=3,
        query_filter=category_since_filter("юридический", cutoff),
    )
    print(f"Юридические чанки с date_int >= {cutoff}")
    print("Chroma:")
    _print_chroma(chroma_dated)
    print("Qdrant:")
    for hit in qdrant_dated:
        print(
            f"  score={hit.score:.3f} date={hit.payload['date_int']} "
            f"{texts[int(hit.id)]}"
        )
    check(
        all(item["date_int"] >= cutoff for item in chroma_dated["metadatas"][0]),
        "chroma вернула дату раньше порога",
    )
    check(
        all(hit.payload["date_int"] >= cutoff for hit in qdrant_dated),
        "qdrant вернул дату раньше порога",
    )
    print(
        "В Chroma порог — число в where: {\"date_int\": {\"$gte\": 20251001}}. "
        "Строка 2025-10-01 для $gte не подходит. В Qdrant то же число передаётся "
        "через Range. На сервере ISO-дату можно сравнить DatetimeRange, без перевода в int."
    )

    qdrant.close()

    section("6. Какой инструмент брать")
    scenarios = [
        (
            "Только топ-K в одном процессе, атрибуты в поиске не участвуют",
            dict(needs_filter=False, single_process=True, rich_ops=False),
            "FAISS",
        ),
        (
            "Прототип на ноутбуке: пережить перезапуск и быстро проверить выдачу",
            dict(needs_filter=True, single_process=True, rich_ops=False),
            "Chroma",
        ),
        (
            "2 млн чанков, равенство по продукту и версии, один пакетный процесс",
            dict(needs_filter=True, single_process=True, rich_ops=False),
            "Chroma",
        ),
        (
            "Фильтр по отделу и дате, много клиентов, сервис с масштабом",
            dict(needs_filter=True, single_process=False, rich_ops=True),
            "Qdrant",
        ),
    ]
    for title, kwargs, expected in scenarios:
        picked = choose_store(**kwargs)
        print(f"{picked:<8} {title}")
        check(picked == expected, f"{title}: {picked}")
    print(
        "Первый вопрос — нужен ли фильтр внутри поиска. Размер корпуса сам по себе "
        "базу не выбирает: десятки миллионов без фильтра живут на FAISS, "
        "а 50 тысяч с фильтром по отделу и дате — уже нет. "
        "Chroma закрывает один процесс и простые условия. Qdrant — когда появляются "
        "конкуренция, кластер, сложный payload или гибридный поиск плотного вектора с BM25."
    )


def reopened_query(path: Path, query_vec, cutoff: int):
    """Отдельное открытие: коллекция Chroma читается с диска, а не из прошлого объекта."""
    client = open_chroma(path)
    collection = client.get_collection(COLLECTION)
    found = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=3,
        where={
            "$and": [
                {"category": "юридический"},
                {"date_int": {"$gte": cutoff}},
            ]
        },
    )
    del collection, client
    return found


def _print_chroma(result) -> None:
    rows = zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    for doc, meta, dist in rows:
        print(f"  dist={dist:.3f} [{meta['category']}/{meta['source']}] {doc}")


if __name__ == "__main__":
    main()
    os._exit(0)

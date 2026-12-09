"""Retrieval: от текста запроса до чанков, которые уйдут в промпт.

30 чанков базы знаний и 10 запросов с ручной разметкой. Пайплайн
кодирует запрос multilingual-e5-base, ищет топ-k в Chroma и отбрасывает
сходство ниже 0.83. Потом та же выдача сверяется с relevant_ids:
проблемный запрос — тот, у которого верхний чанк не из разметки.

Запуск из корня проекта:

    .venv/bin/python 7_retrieval_pipeline.py

Корпус маленький, считается на CPU. Видеокарта для этого шага не нужна.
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

from utils.embeddings import E5_MODEL, load_embedder
from utils.retrieval import (
    DEFAULT_THRESHOLD,
    build_collection,
    encode_passages,
    is_problem,
    load_retrieval_set,
    problem_indexes,
    relevant_sets,
    retrieve,
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {detail}")


def main() -> None:
    section("1. Четыре шага и то, что в них не входит")
    print(
        "Порядок фиксированный. Сначала запрос кодируют той же моделью, "
        "что и чанки: у e5 это префикс query:. Затем база ищет ближайших "
        "по косинусу. Потом отсекаются чанки ниже порога. Наружу уходит "
        "не больше K штук, уже с текстом и метаданными."
    )
    print(
        "Сортировка по дате, вторая модель по паре «запрос + документ» "
        "и выкидывание точных дублей в этот путь не входят. Первое — "
        "отдельное правило выдачи, второе — реранкинг следующего урока, "
        "третье — подготовка корпуса."
    )

    section("2. Корпус в памяти")
    chunks, queries = load_retrieval_set()
    # CPU: 30 коротких чанков, и шкала сходства ближе к выводу урока,
    # чем fp16 на Apple GPU.
    embedder = load_embedder(E5_MODEL, device="cpu")
    vectors = encode_passages(embedder, [chunk["text"] for chunk in chunks])
    collection = build_collection(chunks, vectors)
    print(f"Чанков: {len(chunks)} | Запросов: {len(queries)} | эмбеддинги: {vectors.shape}")
    print("Пример чанка:", chunks[0])
    print("Пример запроса:", queries[6])
    check(collection.count() == 30, str(collection.count()))
    check(vectors.shape == (30, 768), str(vectors.shape))

    section("3. Десять запросов, K=3, порог 0.83")
    print(
        "Порог стартовый. Он не универсален: 0.5 на другой модели "
        "может означать совсем другую близость. K тоже не раздувают "
        "«на всякий случай»: лишние чанки добавляют токены, шум "
        "и кусок контекста, который модель читает хуже."
    )
    ranked = []
    for index, item in enumerate(queries):
        hits = retrieve(item["query"], collection, embedder, k=3, threshold=DEFAULT_THRESHOLD)
        ranked.append(hits)
        print(f"\n[{index}] {item['query']}")
        if not hits:
            print("    (ничего выше порога — пайплайн вернул пусто)")
        for chunk_id, document, similarity in hits:
            print(f"    sim={similarity:.3f} #{chunk_id} {document[:58]}")

    expected_ids = {
        0: ["0"],
        1: ["1"],
        2: ["2"],
        3: ["3"],
        4: ["4", "27", "18"],
        5: ["5"],
        6: ["7", "8", "22"],
        7: ["9", "25", "18"],
        8: [],
        9: ["6"],
    }
    for index, hits in enumerate(ranked):
        got = [chunk_id for chunk_id, _, _ in hits]
        check(got == expected_ids[index], f"запрос {index}: {got}")

    section("4. Диагностика по разметке")
    relevant = relevant_sets(queries)
    problems = problem_indexes(queries, collection, embedder, k=5)
    print("Проблемные запросы:", problems)
    check(problems == [6, 7, 8], str(problems))

    by_id = {chunk["id"]: chunk["text"] for chunk in chunks}
    for index in problems:
        item = queries[index]
        gold = relevant[index]
        hits = retrieve(item["query"], collection, embedder, k=3, threshold=0.0)
        print(f"\n[{index}] {item['query']}  (релевантные id: {sorted(gold) or 'нет'})")
        for chunk_id, document, similarity in hits:
            mark = "+" if int(chunk_id) in gold else " "
            print(f"    {mark} sim={similarity:.3f} #{chunk_id} {document[:60]}")
            check(is_problem([int(hits[0][0])], gold), "верхний чанк оказался релевантным")

    bare = retrieve(queries[8]["query"], collection, embedder, k=3, threshold=0.0)
    gated = retrieve(queries[8]["query"], collection, embedder, k=3, threshold=DEFAULT_THRESHOLD)
    print("\nЗапрос [8] без порога:", [f"#{chunk_id}" for chunk_id, _, _ in bare])
    print("Запрос [8] с порогом 0.83:", [f"#{chunk_id}" for chunk_id, _, _ in gated])
    check([chunk_id for chunk_id, _, _ in bare] == ["11", "0", "27"], str(bare))
    check(gated == [], str(gated))
    check(all(similarity < DEFAULT_THRESHOLD for _, _, similarity in bare), "у запроса вне базы сходство дотянулось до порога")

    section("5. Три разные причины")
    tax_hits = retrieve(queries[6]["query"], collection, embedder, k=3, threshold=0.0)
    wrong_sim = tax_hits[0][2]
    right_sim = tax_hits[1][2]
    print(
        f"[6] Штраф для ИП на УСН. Наверху чанк #7 про организации на ОСНО, "
        f"сходство {wrong_sim:.3f}. Верный #8 про ИП на упрощёнке стоит вторым, "
        f"{right_sim:.3f}. Разница {wrong_sim - right_sim:.3f}: порог 0.83 "
        "пропускает оба. Эмбеддер склеил тему «штраф за декларацию» и не развёл "
        "субъект с налоговым режимом. Поднятие порога выкинет и верный чанк. "
        "Здесь нужна более сильная модель или вторая ступень, реранкинг."
    )
    print("    неверный:", by_id[7])
    print("    верный:  ", by_id[8])

    wider = retrieve(queries[7]["query"], collection, embedder, k=10, threshold=0.0)
    rank_of_answer = next(i for i, (chunk_id, _, _) in enumerate(wider) if int(chunk_id) == 10)
    print(
        f"\n[7] Срок возврата. Наверху #9 обрывается на «в течение» и числа дней "
        f"не содержит. Продолжение — чанк #10, «четырнадцати дней», он на месте "
        f"{rank_of_answer + 1} в сыром топ-10 и в топ-3 не входит. "
        "Это нарезка: одно предложение разрезали между чанками. "
        "Лечится overlap или нарезкой по предложениям, не порогом."
    )
    print("    обрывок: ", by_id[9])
    print("    ответ:   ", by_id[10])

    print(
        f"\n[8] Отпуск по уходу за ребёнком в этих 30 чанках не описан. "
        f"Без порога пайплайн всё равно отдал #11, #0 и #27 со сходством "
        f"{bare[0][2]:.3f}, {bare[1][2]:.3f}, {bare[2][2]:.3f}. "
        "Порог 0.83 возвращает пусто, и системе есть что сказать пользователю: "
        "в базе подходящего нет. Увеличивать K на таком запросе значит "
        "подложить в промпт ещё больше чужих чанков."
    )


if __name__ == "__main__":
    main()
    os._exit(0)

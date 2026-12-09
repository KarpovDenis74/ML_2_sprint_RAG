"""От чанков к ответу: заземлённый промпт, BM25 и гибрид через RRF.

27 коротких документов про сетевое оборудование и 12 запросов.
Шесть вопросов перефразированы, шесть содержат код, имя или название
интеграции. Успех поиска — нужный id попал в три чанка промпта.
Подстрока gold в ответе для этого сравнения не годится: модель
может сказать «на три года» вместо «трёх лет».

Генерация идёт локальной Qwen2.5-1.5B: сервера llama.cpp нет.
Таблица попаданий от модели не зависит.

Запуск из корня проекта:

    .venv/bin/python 10_generation_hybrid.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from utils.generation import (
    build_bm25,
    build_messages,
    choose_search,
    dense_search,
    edge_order,
    encode_documents,
    gold_in_answer,
    hybrid_search,
    is_hit,
    load_embedder_cpu,
    load_support_corpus,
    rag_answer,
    sparse_search,
)
from utils.query_transform import LOCAL_LLM, LocalGenerator


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {detail}")


def main() -> None:
    section("1. Что лежит в промпте")
    print(
        "Три части. Системная инструкция запрещает отвечать по памяти модели "
        "и велит сказать «В базе знаний ответа нет», если факта в чанках нет. "
        "Контекст — три–пять фрагментов с номерами [1], [2], [3]. Вопрос "
        "стоит отдельно в конце, рядом с местом, где модель начнёт писать."
    )
    print(
        "Генерация не сильнее поиска. Не попавший в промпт чанк не превратится "
        "в верный ответ, какой бы длинной ни была инструкция. Лишние чанки "
        "съедают окно, добавляют шум и удлиняют середину, которую модель "
        "читает хуже краёв."
    )
    ranked = [1, 2, 3, 4, 5]
    print(f"Порядок по убыванию релевантности: {ranked}")
    print(f"Края сильнее середины: {edge_order(ranked)}")
    check(edge_order(ranked) == [1, 3, 5, 4, 2], str(edge_order(ranked)))
    print(
        "Лучший чанк остаётся первым, второй по силе уходит в конец, "
        "слабые стоят между ними. На K=3 середина короткая, выигрыш маленький. "
        "В прогоне ниже чанки остаются в порядке поиска: так устроен пример урока."
    )

    section("2. Корпус, плотный поиск и BM25")
    chunks, queries = load_support_corpus()
    texts = [chunk["text"] for chunk in chunks]
    print(f"Чанков: {len(chunks)} | Запросов: {len(queries)}")
    print("Смысловой запрос:", queries[1]["query"])
    print("Запрос с точным термином:", queries[7]["query"])
    embedder = load_embedder_cpu()
    doc_vecs = encode_documents(embedder, texts)
    bm25 = build_bm25(texts)
    check(doc_vecs.shape == (27, 768), str(doc_vecs.shape))

    def dense(query: str, k: int = 3) -> list[int]:
        return dense_search(embedder, doc_vecs, query, k)

    def sparse(query: str, k: int = 3) -> list[int]:
        return sparse_search(bm25, query, k)

    def hybrid(query: str, k: int = 3) -> list[int]:
        return hybrid_search(dense(query, 15), sparse(query, 15), k)

    section("3. Кто дотянул нужный чанк")
    print(
        "Метрика — попадание relevant_ids в три чанка контекста. "
        "gold подстрокой мерил бы ещё и то, как модель пересказала факт."
    )
    methods = {"dense": dense, "BM25": sparse, "hybrid": hybrid}
    score = {name: 0 for name in methods}
    by_kind = {name: {"semantic": 0, "exact": 0} for name in methods}
    kind_count = {"semantic": 0, "exact": 0}
    print(f"{'тип':10}{'запрос':46}" + "".join(f"{name:>8}" for name in methods))
    rows = []
    for item in queries:
        kind_count[item["kind"]] += 1
        line = f"{item['kind']:10}{item['query'][:44]:46}"
        hits = {}
        for name, search_fn in methods.items():
            chunk_ids = search_fn(item["query"], 3)
            ok = is_hit(chunk_ids, item["relevant_ids"])
            hits[name] = (ok, chunk_ids)
            score[name] += ok
            by_kind[name][item["kind"]] += ok
            line += f"{('верно' if ok else '—'):>8}"
        rows.append((item, hits))
        print(line)
    print(f"\nВерных ответов из {len(queries)} : {score}")
    print(
        f"Смысловые, {kind_count['semantic']} запросов: "
        + ", ".join(f"{name} {by_kind[name]['semantic']}" for name in methods)
    )
    print(
        f"Точные термины, {kind_count['exact']} запросов: "
        + ", ".join(f"{name} {by_kind[name]['exact']}" for name in methods)
    )
    check(score["dense"] == 12, str(score))
    check(score["BM25"] == 9, str(score))
    check(score["hybrid"] == 12, str(score))
    print(
        "BM25 потерял три смысловых запроса: слова вопроса и документа "
        "почти не пересекаются. На кодах и именах он не отстал от e5. "
        "Тезис «эмбеддер размывает точный токен» на multilingual-e5-base "
        "здесь не подтвердился: плотный поиск взял все 12. Гибрид повторил "
        "плотный и не унаследовал провалы BM25. Второй индекс на этом корпусе "
        "не поднимает качество. Он остаётся дешёвой страховкой: счёт на CPU, "
        "миллисекунды, память на списки токенов."
    )

    section("4. Пять смысловых ответов")
    print(
        f"Текст пишет {LOCAL_LLM} на CPU. На ВМ урока это Qwen3.5-4B. "
        "Смысл должен опираться на чанки. Формулировка будет своей."
    )
    generate = LocalGenerator(device="cpu")
    semantic = [item for item in queries if item["kind"] == "semantic"][:5]
    for item in semantic:
        answer, chunk_ids = rag_answer(item["query"], dense, generate, texts, k=3)
        quoted = gold_in_answer(answer, item["gold"])
        print(f"\nВ: {item['query']}")
        print(f"   чанки: {chunk_ids}  ({[texts[index][:34] for index in chunk_ids]})")
        print(f"   О: {answer}")
        print(
            f"   gold «{item['gold']}» в ответе: {'да' if quoted else 'нет'}. "
            f"Чанк в контексте: {'да' if is_hit(chunk_ids, item['relevant_ids']) else 'нет'}."
        )
        check(is_hit(chunk_ids, item["relevant_ids"]), item["query"])

    missed = next(item for item, hits in rows if item["kind"] == "semantic" and not hits["BM25"][0])
    answer, chunk_ids = rag_answer(missed["query"], sparse, generate, texts, k=3)
    print(f"\nТот же вопрос, но чанки от BM25.\nВ: {missed['query']}")
    print(f"   чанки: {chunk_ids}")
    print(f"   О: {answer}")
    print(
        "Нужного чанка в этих трёх нет. Заземлённая инструкция должна "
        "увести модель к «В базе знаний ответа нет», а не к выдумке. "
        "Маленькая модель это правило держит не всегда."
    )
    preview = build_messages(missed["query"], chunk_ids, texts)
    check(preview[0]["role"] == "system" and "В базе знаний ответа нет" in preview[0]["content"], "system")
    check(preview[1]["content"].startswith("Фрагменты базы знаний:"), "user")

    section("5. Куда класть запрос")
    cards = [
        ("чем починить обрыв соединения при документе про потерю связи", "meaning", "плотный"),
        ("как оформить возврат неисправного товара", "meaning", "плотный"),
        ("расшифровка кода E-52", "exact", "BM25"),
        ("Пульсар-7", "exact", "BM25"),
        ("на сколько лет гарантия на роутер Вельта-360", "both", "гибрид"),
        ("как часто выгружает данные интеграция Гросбух", "both", "гибрид"),
        ("какой протокол использует ревизия панели R3", "both", "гибрид"),
    ]
    for title, kind, expected in cards:
        picked = choose_search(kind)
        print(f"{picked:<8} {title}")
        check(picked == expected, f"{title}: {picked}")
    print(
        "Чистый перефраз без редкого токена — плотный поиск. Одно имя или "
        "код, которые надо найти дословно, — BM25. Имя плюс вопрос "
        "(«как часто», «какой протокол», «на сколько лет») — оба сигнала, "
        "гибрид. На этом корпусе e5 и так находит коды, поэтому гибрид "
        "не обогнал плотный поиск. Карточки выше — про тип запроса, "
        "не про то, что e5 здесь уже справился сам."
    )


if __name__ == "__main__":
    main()
    os._exit(0)

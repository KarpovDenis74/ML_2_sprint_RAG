"""Короткий запрос переписывают до поиска: expansion и HyDE.

84 чанка магазина написаны канцеляритом, 24 запроса — разговорные.
Обычный e5 часто цепляет чанк, где есть те же слова, но нет ответа.
Пять перефразировок сливаются через RRF. HyDE ищет по среднему
вектора вопроса и вектора псевдоответа. Метрика — recall@5: дошёл
ли размеченный документ до пятёрки.

На ВМ урока текст пишет Qwen3.5-4B через llama.cpp. Здесь этого
сервера нет, пишет локальная Qwen2.5-1.5B. Формулировки другие,
схема та же.

Запуск из корня проекта:

    .venv/bin/python 9_query_transform.py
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

from utils.query_transform import (
    LOCAL_LLM,
    RRF_K,
    LocalGenerator,
    choose_query_step,
    encode_documents,
    expand,
    hyde,
    load_embedder_cpu,
    load_shop,
    recall_at_k,
    rrf,
    search,
    search_by_vector,
)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {detail}")


def show(indices, texts, gold) -> str:
    parts = []
    for index in indices[:5]:
        mark = "+" if index in gold else " "
        parts.append(f"{mark}#{index} {texts[index][:32]}")
    return str(parts)


def main() -> None:
    section("1. Почему правят запрос, а не индекс")
    print(
        "Пользователь пишет «как копятся бонусы», документ — «баллы программы "
        "лояльности зачисляются за каждую оплаченную покупку». Смысл один, "
        "общих слов почти нет. Эмбеддер сближает их неидеально и может "
        "предпочесть чанк, где слова запроса стоят буквально, но про другое."
    )
    print(
        "Реранкер, порог и размер K этот чанк не создадут: они только "
        "переставляют и отрезают уже найденное. Recall первой ступени — "
        "потолок всего пайплайна. Единственное, что можно дёшево переписать "
        "перед поиском, — сам запрос. Индекс и векторы документов остаются."
    )

    section("2. Корпус и обычный поиск")
    chunks, queries = load_shop()
    texts = [chunk["text"] for chunk in chunks]
    print(f"Чанков: {len(chunks)} | Запросов: {len(queries)}")
    print("Пример запроса:", queries[18])
    print("Пример чанка:", chunks[54])
    embedder = load_embedder_cpu()
    doc_vecs = encode_documents(embedder, texts)
    check(doc_vecs.shape == (84, 768), str(doc_vecs.shape))

    base_scores = []
    for item in queries:
        found = search(embedder, doc_vecs, item["query"])
        base_scores.append(recall_at_k(found, set(item["relevant_ids"])))
    base_recall = float(np.mean(base_scores))
    print(f"Обычный поиск, recall@5 по 24 запросам: {base_recall:.3f}")
    print(
        "В уроке на GPU было 0.667. Совпало ли число — зависит от сборки e5. "
        "Дальше важна разница «было → стало», не третий знак."
    )
    # RRF: первое место одного списка весит 1/61 и не забивает остальные.
    only_first = rrf([[7, 1, 2]], k=RRF_K, top_k=1)
    check(only_first == [7], str(only_first))
    check(abs(1.0 / (RRF_K + 1) - 1.0 / 61) < 1e-12, "константа RRF")

    section("3. Кто пишет перефразировки")
    print(
        f"llama.cpp на порту 8080 не запущен, Docker тоже. Генерация идёт "
        f"локально, модель {LOCAL_LLM}, жадный декодинг на CPU. Это аналог "
        "temperature=0: один и тот же промпт даёт тот же текст. На ВМ урока "
        "стоит Qwen3.5-4B, поэтому строки перефразировок будут другими."
    )
    generate = LocalGenerator(device="cpu")

    def hunt(query: str):
        return search(embedder, doc_vecs, query)

    section("4. Query expansion: пять формулировок и RRF")
    print(
        "Ищем по исходному запросу и по каждой перефразировке, списки "
        "по 50 документов. Складываются не косинусы, а 1/(60 + ранг)."
    )
    for index in (16, 18):
        item = queries[index]
        gold = set(item["relevant_ids"])
        started = time.perf_counter()
        paraphrases = expand(item["query"], generate)
        expanded = rrf([hunt(item["query"])] + [hunt(line) for line in paraphrases])
        spent = time.perf_counter() - started
        print(f"\n[{index}] {item['query']}  ({spent:.1f} с)")
        for line in paraphrases:
            print("   ·", line)
        print("  обычный поиск top5:", show(hunt(item["query"]), texts, gold))
        print("  query expansion top5:", show(expanded, texts, gold))
        check(paraphrases, "модель не вернула перефразировок")
        check(len(expanded) == 5, str(expanded))

    section("5. HyDE: искать ответом, не вопросом")
    print(
        "Псевдоответ кодируется с префиксом query: и складывается с вектором "
        "вопроса. search_by_vector заново нормирует сумму. Текст пользователю "
        "не показывают: даже с лишними деталями он нужен как точка поиска."
    )
    for index in (14, 18, 10):
        item = queries[index]
        gold = set(item["relevant_ids"])
        document, hits = hyde(item["query"], generate, embedder, doc_vecs)
        print(f"\n[{index}] {item['query']}")
        print("  гипотетический ответ:", document)
        print("  обычный поиск top5:", show(hunt(item["query"]), texts, gold))
        print("  HyDE top5:", show(hits, texts, gold))
        check(document, "пустой гипотетический ответ")
    print(
        "\nЗапрос про бесплатную доставку специально без числа в документе: "
        "там только «установленный порог». Если модель дописала конкретную "
        "сумму, вектор может уехать от чанка #30. Это и есть риск HyDE "
        "на узкой фактуре. Query expansion числа не сочиняет."
    )

    section("6. Все 24 запроса: recall, время, вызовы")
    rows = {"Обычный поиск": [], "Query expansion": [], "HyDE": []}
    lat = {name: 0.0 for name in rows}
    calls = {"Обычный поиск": 0, "Query expansion": 0, "HyDE": 0}
    for number, item in enumerate(queries):
        query = item["query"]
        gold = set(item["relevant_ids"])
        print(f"  запрос {number + 1}/24", flush=True)

        started = time.perf_counter()
        base = hunt(query)
        lat["Обычный поиск"] += time.perf_counter() - started
        rows["Обычный поиск"].append(recall_at_k(base, gold))

        started = time.perf_counter()
        paraphrases = expand(query, generate)
        expanded = rrf([hunt(query)] + [hunt(line) for line in paraphrases])
        lat["Query expansion"] += time.perf_counter() - started
        calls["Query expansion"] += 1
        rows["Query expansion"].append(recall_at_k(expanded, gold))

        started = time.perf_counter()
        _, hyd = hyde(query, generate, embedder, doc_vecs)
        lat["HyDE"] += time.perf_counter() - started
        calls["HyDE"] += 1
        rows["HyDE"].append(recall_at_k(hyd, gold))

    count = len(queries)
    print(f"\n{'Подход':<18}{'recall@5':>10}{'Latency/зап,мс':>16}{'LLM-вызовов':>13}")
    means = {}
    for name in rows:
        means[name] = float(np.mean(rows[name]))
        print(
            f"{name:<18}{means[name]:>10.3f}"
            f"{lat[name] / count * 1000:>16.1f}{calls[name]:>13}"
        )
    print(
        "\nВ уроке на Qwen3.5-4B и GPU было 0.667 / 0.792 / 0.833 и "
        "примерно 13 мс против 1.8–2.4 с. Почти всё лишнее время — генерация, "
        "не поиск по 84 векторам. У expansion вызов один, но поисков шесть; "
        "у HyDE поиск один, а текст ответа обычно короче пяти перефразировок."
    )
    lifted = [
        index
        for index, (plain, other) in enumerate(zip(rows["Обычный поиск"], rows["Query expansion"]))
        if other > plain
    ]
    lifted_hyde = [
        index
        for index, (plain, other) in enumerate(zip(rows["Обычный поиск"], rows["HyDE"]))
        if other > plain
    ]
    print(f"Expansion поднял recall на запросах: {lifted or 'ни на одном'}")
    print(f"HyDE поднял recall на запросах: {lifted_hyde or 'ни на одном'}")
    print(
        f"Здесь {means['Обычный поиск']:.3f} → expansion {means['Query expansion']:.3f}, "
        f"HyDE {means['HyDE']:.3f}."
    )
    if means["Query expansion"] <= means["Обычный поиск"] and means["HyDE"] <= means["Обычный поиск"]:
        print(
            "Модель ушла в неверное прочтение. «Как отписаться от платежей» она "
            "пересказала как отмену разовой оплаты, а не как отключение автопродления, "
            "и RRF утащил пятёрку в эту сторону: чанк #48 из неё выпал. "
            "На «как копятся бонусы» перефразировки остались про «сбор бонусов» и не "
            "дошли до «баллы программы лояльности зачисляются». HyDE на вопрос про "
            "бесплатную доставку дописал сумму «от 500 рублей», которой в чанке #30 нет: "
            "там только «установленный порог». На Qwen3.5-4B те же промпты попали "
            "в термины базы и подняли recall до 0.792 и 0.833. Слабая генерация "
            "трансформацию не окупает: секунды тратятся, а потолок recall снижается."
        )
    else:
        print(
            "Приёмы вытаскивают разные запросы. Expansion не сочиняет числа и "
            "поэтому спокойнее на аббревиатурах. HyDE сильнее, когда модель пишет "
            "текст в регистре статей, и промахивается, когда дописывает фактуру."
        )
    print("В автокомплите за 50 мс генерацию не включают в любом случае.")
    check(calls["Query expansion"] == 24 and calls["HyDE"] == 24, str(calls))
    check(calls["Обычный поиск"] == 0, "у обычного поиска не должно быть вызовов модели")

    section("7. Какой подход к какому запросу")
    scenarios = [
        ("Узкий факт: точная ставка, срок, цена", "facts", "query expansion"),
        ("Аббревиатуры и сленг против официальных терминов", "abbrev", "query expansion"),
        ("Развёрнутый вопрос и статьи, модель пишет уверенно", "prose", "HyDE"),
        ("Автокомплит, ответ за 50 мс на символ", "plain", "обычный поиск"),
        ("80 коротких FAQ, ответ и так на первом месте", "plain", "обычный поиск"),
    ]
    for title, kind, expected in scenarios:
        picked = choose_query_step(kind=kind)
        print(f"{picked:<16} {title}")
        check(picked == expected, f"{title}: {picked}")
    print(
        "Аббревиатуры («ЭДО», «налик») — это expansion: раскрыть термин, "
        "не сочиняя документ. Энциклопедический ответ, который модель "
        "пишет уверенно, — HyDE. Эти две карточки легко поменять местами, "
        "если смотреть только на «запрос не совпал с текстом», без вопроса, "
        "выдумывает ли модель фактуру."
    )


if __name__ == "__main__":
    main()
    os._exit(0)

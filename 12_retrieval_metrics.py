"""Метрики retrieval: precision@5, recall@5, MRR и диагноз по кривой.

41 чанк базы «Вельта» и 20 размеченных запросов. У 14 запросов
релевантный чанк один, поэтому precision@5 = 0.20 — потолок, а не шум.
Настоящих потерь две: нужный чанк есть в top-20, но не в top-5.
Это ранжирование, его лечит реранкер.

Эмбеддер — multilingual-e5-base на CPU, как в уроке.
Средние урока: precision@5 = 0.280, recall@5 = 0.906, MRR = 0.850.

Запуск из корня проекта:

    .venv/bin/python 12_retrieval_metrics.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from utils.retrieval_metrics import (
    encode_passages,
    flat_recall_holds,
    load_embedder_cpu,
    load_labeled_corpus,
    metric_for,
    precision_at_k,
    precision_ceiling,
    recall_at_k,
    recall_ceiling,
    reciprocal_rank,
    search_ids,
    separate_retrieval,
)

K = 5
# Строки таблицы урока, округление как у format .2f.
EXPECTED_ROWS = [
    (8, 1.00, 0.62, 1.00),
    (1, 0.20, 1.00, 1.00),
    (1, 0.20, 1.00, 1.00),
    (1, 0.20, 1.00, 1.00),
    (1, 0.20, 1.00, 0.33),
    (1, 0.20, 1.00, 1.00),
    (2, 0.40, 1.00, 1.00),
    (1, 0.20, 1.00, 1.00),
    (2, 0.40, 1.00, 1.00),
    (2, 0.20, 0.50, 0.33),
    (1, 0.20, 1.00, 1.00),
    (1, 0.20, 1.00, 1.00),
    (3, 0.60, 1.00, 1.00),
    (1, 0.20, 1.00, 1.00),
    (1, 0.20, 1.00, 1.00),
    (2, 0.40, 1.00, 1.00),
    (1, 0.20, 1.00, 1.00),
    (1, 0.20, 1.00, 0.20),
    (1, 0.00, 0.00, 0.12),
    (1, 0.20, 1.00, 1.00),
]
EXPECTED_RANKS = {
    9: {22: 3, 28: 13},
    18: {11: 8},
    0: {8: 1, 13: 2, 6: 3, 7: 4, 12: 5, 10: 7, 9: 10, 11: 11},
}


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, label: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {label}")


def shown(value: float) -> float:
    """То же округление, что у печати урока с двумя знаками."""
    return float(f"{value:.2f}")


def main() -> None:
    section("1. Почему поиск меряют отдельно")
    reasons = [
        ("cant_tell_stage", "по «ответ неверный» не видно, чанк не нашёлся или модель его проигнорировала"),
        ("retrieval_is_ceiling", "без чанка в промпте верного ответа не будет"),
        ("generation_pointless", "ответы недетерминированы, мерить их бессмысленно"),
        ("cheap_deterministic", "поиск сверяется с разметкой дёшево, ответ — свободный текст"),
        ("errors_only_generation", "ошибки почти всегда в генерации, поиск проверяют один раз"),
    ]
    for key, title in reasons:
        mark = "отдельно" if separate_retrieval(key) else "нет"
        print(f"{mark:<10} {title}")
    check(separate_retrieval("cant_tell_stage"), "ступень")
    check(separate_retrieval("retrieval_is_ceiling"), "потолок")
    check(not separate_retrieval("generation_pointless"), "генерацию тоже меряют")
    check(separate_retrieval("cheap_deterministic"), "разный замер")
    check(not separate_retrieval("errors_only_generation"), "поиск деградирует")
    print(
        "Один вердикт на выходе не показывает ступень. Поиск сверяет id "
        "с relevant_ids за доли секунды. Ответ — свободный текст, его "
        "оценивают отдельно. Недетерминированность генерации замер усложняет, "
        "но не отменяет. Две трети ошибок в разборе 832 ответов случились "
        "до того, как модель увидела промпт."
    )

    section("2. Три метрики на 20 запросах")
    chunks, queries = load_labeled_corpus()
    texts = [chunk["text"] for chunk in chunks]
    print("Чанков:", len(chunks), "| Запросов:", len(queries))
    print("Пример запроса:", queries[6])
    embedder = load_embedder_cpu()
    doc_vecs = encode_passages(embedder, texts)

    def found_ids(query: str, k: int) -> list[int]:
        return search_ids(embedder, doc_vecs, chunks, query, k)

    rows = []
    print(f"{'запрос':<44}{'|R|':>4}{'P@5':>7}{'R@5':>7}{'RR':>7}")
    for query, expected in zip(queries, EXPECTED_ROWS, strict=True):
        relevant = set(query["relevant_ids"])
        order = found_ids(query["query"], len(chunks))
        row = {
            "id": query["id"],
            "n": len(relevant),
            "q": query["query"],
            "p": precision_at_k(order, relevant, K),
            "r": recall_at_k(order, relevant, K),
            "rr": reciprocal_rank(order, relevant),
            "order": order,
            "relevant": relevant,
        }
        rows.append(row)
        print(
            f"{query['query'][:42]:<44}{row['n']:>4}"
            f"{row['p']:>7.2f}{row['r']:>7.2f}{row['rr']:>7.2f}"
        )
        check(
            (row["n"], shown(row["p"]), shown(row["r"]), shown(row["rr"])) == expected,
            f"q{query['id']}",
        )

    mean_p = float(np.mean([row["p"] for row in rows]))
    mean_r = float(np.mean([row["r"] for row in rows]))
    mean_rr = float(np.mean([row["rr"] for row in rows]))
    print(f"\nprecision@5 = {mean_p:.3f}")
    print(f"recall@5    = {mean_r:.3f}")
    print(f"MRR         = {mean_rr:.3f}")
    check(f"{mean_p:.3f}" == "0.280", "precision@5")
    check(f"{mean_r:.3f}" == "0.906", "recall@5")
    check(f"{mean_rr:.3f}" == "0.850", "MRR")

    warranty = rows[6]
    top = warranty["order"][:K]
    print("\nГарантия, K=5. Плюс — чанк есть в разметке [21, 22]:")
    for place, chunk_id in enumerate(top, start=1):
        mark = "+" if chunk_id in {21, 22} else " "
        print(f"  {place}. {mark} #{chunk_id:<3} {texts[chunk_id][:64]}")
    check(top[0] == 22 and top[1] == 21, "гарантия на первых двух местах")
    check(warranty["p"] == 0.4 and warranty["r"] == 1.0 and warranty["rr"] == 1.0, "гарантия 0.4 / 1 / 1")
    print(
        "Оба нужных чанка наверху, recall и MRR равны 1. precision@5 = 0.40, "
        "и это потолок: релевантных два, слотов пять. Три оставшихся места "
        "заполнить нечем."
    )

    section("3. Зазор до потолка, а не сырая цифра")
    diagnosed = []
    for row in rows:
        row["p_max"] = precision_ceiling(row["n"], K)
        row["r_max"] = recall_ceiling(row["n"], K)
        diagnosed.append(row)

    print("--- Три худших по recall@5 ---")
    worst_recall = sorted(diagnosed, key=lambda item: item["r"])[:3]
    for row in worst_recall:
        print(
            f"  q{row['id']:>2} R@5={row['r']:.2f} потолок={row['r_max']:.2f} "
            f"зазор={row['r_max'] - row['r']:.2f}  {row['q'][:44]}"
        )
    check([row["id"] for row in worst_recall] == [18, 9, 0], "худшие по recall")

    print("\n--- Три худших по precision@5 ---")
    worst_precision = sorted(diagnosed, key=lambda item: item["p"])[:3]
    for row in worst_precision:
        print(
            f"  q{row['id']:>2} P@5={row['p']:.2f} потолок={row['p_max']:.2f} "
            f"зазор={row['p_max'] - row['p']:.2f}  {row['q'][:44]}"
        )
    check([row["id"] for row in worst_precision] == [18, 1, 2], "худшие по precision")
    check(diagnosed[1]["p_max"] - diagnosed[1]["p"] == 0, "E-52 на потолке")
    check(diagnosed[0]["r_max"] - diagnosed[0]["r"] < 1e-9, "коды ошибок на потолке recall")

    print("\n--- Запросы с реальной потерей: зазор до потолка не нулевой ---")
    losses = [row for row in diagnosed if row["r_max"] - row["r"] > 1e-9]
    for row in losses:
        print(f"  q{row['id']:>2} R@5={row['r']:.2f} потолок={row['r_max']:.2f}  {row['q'][:50]}")
    check([row["id"] for row in losses] == [9, 18], "только q9 и q18")
    print(
        "Сортировка по сырому P@5 ставит в худшие q1 и q2: у каждого один "
        "релевантный чанк, он найден первым, потолок 0.20. q0 с recall 0.62 "
        "тоже на потолке: релевантных восемь, в пять слотов входит 5/8. "
        "Зазор отделяет эту арифметику от потери."
    )

    section("4. Кривая recall@K и ранги")
    print("--- Кривая recall@K по всему набору ---")
    expected_curve = {1: "0.648", 3: "0.802", 5: "0.906", 10: "0.969", 20: "1.000"}
    for k, expected in expected_curve.items():
        mean_recall = float(
            np.mean([recall_at_k(row["order"], row["relevant"], k) for row in rows])
        )
        print(f"  recall@{k:<3} = {mean_recall:.3f}")
        check(f"{mean_recall:.3f}" == expected, f"recall@{k}")

    print("\n--- Ранги релевантных чанков у проблемных запросов ---")
    for query_id in [row["id"] for row in losses] + [0]:
        query = queries[query_id]
        relevant = query["relevant_ids"]
        order = rows[query_id]["order"]
        ranks = {item: order.index(item) + 1 for item in relevant}
        place = ", ".join(f"#{item} на {ranks[item]}-м" for item in sorted(relevant, key=lambda item: ranks[item]))
        print(f"  q{query_id}: {query['query'][:46]}\n       {place}")
        check(ranks == EXPECTED_RANKS[query_id], f"ранги q{query_id}")
    print(
        "recall@20 = 1: ни один релевантный чанк не потерян. Провал сидит "
        "между top-20 и top-5. У q18 код E-27 стоит на 8-м месте. У q9 "
        "чанк про гарантию на 3-м, чанк про комплектный адаптер на 13-м. "
        "Bi-encoder находит, но ставит низко. Это работа реранкера. "
        "q0 уже идеален: первые пять кодов ошибок стоят подряд, ему нужно "
        "большее K, а не новая модель."
    )

    section("5. Какую метрику смотреть")
    cards = [
        ("lawyers", "пропущенный пункт закона вреден, длинный контекст допустим"),
        ("suggestion", "пользователь видит только верхний фрагмент"),
        ("noise", "правдоподобные, но пустые чанки уводят дешёвую модель"),
        ("low_rank", "нужное почти всегда в выдаче, но на 4–5-м месте"),
        ("wide_k", "top-50 поднял recall и втрое увеличил счёт за токены"),
        ("embedder_swap", "ни один вопрос не должен потерять чанк, место внутри не важно"),
        ("reranker_same_set", "те же десять кандидатов, recall@10 не изменился"),
    ]
    for key, title in cards:
        print(f"{metric_for(key):<12} {title}")
    check(metric_for("suggestion") == "MRR", "подсказка")
    check(metric_for("noise") == "precision@K", "шум")
    check(metric_for("low_rank") == "MRR", "низкий ранг")
    check(metric_for("wide_k") == "precision@K", "цена K")
    check(metric_for("reranker_same_set") == "MRR", "реранкер не меняет состав")
    print(
        "Полнота — доехало ли нужное. Точность — какую долю слотов занял мусор, "
        "с оглядкой на потолок. MRR смотрит только на место первого релевантного: "
        "подсказка из одного фрагмента и польза реранкера, когда состав top-K тот же."
    )

    section("6. Чужой набор, где кривая почти плоская")
    print("P@5 = 0.19, R@5 = 0.41, R@20 = 0.44, MRR = 0.38. Релевантных 1–3, K=5.")
    conclusions = [
        ("not_in_top20", "нужного нет и среди 20 кандидатов"),
        ("raise_threshold", "сначала поднять порог сходства"),
        ("reranker_useless", "реранкеру нечего поднимать"),
        ("fix_before_ranking", "чинить чанкинг, формулировку или точные термины"),
        ("mrr_means_reranker", "MRR низкий, потому что нужное лежит внизу"),
    ]
    for key, title in conclusions:
        mark = "да" if flat_recall_holds(key) else "нет"
        print(f"{mark:<6} {title}")
    check(flat_recall_holds("not_in_top20"), "широкая выдача")
    check(not flat_recall_holds("raise_threshold"), "порог не находит потерянное")
    check(flat_recall_holds("reranker_useless"), "реранкер")
    check(flat_recall_holds("fix_before_ranking"), "раньше по пайплайну")
    check(not flat_recall_holds("mrr_means_reranker"), "MRR тянут нули")
    print(
        "Прибавка recall с 0.41 до 0.44 при K от 5 до 20 — три сотых. "
        "Чанки теряются до ранжирования. Потолок precision@5 при одном–трёх "
        "релевантных лежит между 0.20 и 0.60, поэтому 0.19 само по себе "
        "про шум не говорит. Низкий MRR здесь в основном от нулевых рангов: "
        "релевантного в выдаче нет."
    )


if __name__ == "__main__":
    main()
    os._exit(0)

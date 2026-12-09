"""Метрики поиска: precision@K, recall@K, MRR и зазор до потолка.

Поиск и генерацию меряют порознь. Нужный чанк либо доехал до промпта,
либо нет — это сравнение id с разметкой, без языковой модели.
У precision и recall общий числитель и разные знаменатели.
У обоих есть потолок, который задают |R| и K. Сырое 0,20 при одном
релевантном чанке и K=5 — потолок, а не провал.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from utils.embeddings import E5_MODEL, E5_PASSAGE_PREFIX, E5_QUERY_PREFIX, load_embedder

# Задание 1. Какие доводы правда требуют отдельной метрики поиска.
SEPARATE_RETRIEVAL = {
    "cant_tell_stage": True,
    "retrieval_is_ceiling": True,
    "generation_pointless": False,
    "cheap_deterministic": True,
    "errors_only_generation": False,
}

# Задание 2. Какая метрика важнее в этой ситуации.
METRIC_FOR = {
    "lawyers": "recall@K",
    "suggestion": "MRR",
    "noise": "precision@K",
    "low_rank": "MRR",
    "wide_k": "precision@K",
    "embedder_swap": "recall@K",
    "reranker_same_set": "MRR",
}

# Задание 6. Числа другой команды: P@5=0.19, R@5=0.41, R@20=0.44, MRR=0.38.
FLAT_RECALL_CONCLUSIONS = {
    "not_in_top20": True,
    "raise_threshold": False,
    "reranker_useless": True,
    "fix_before_ranking": True,
    "mrr_means_reranker": False,
}


def data_dir() -> Path:
    folder = Path(__file__).resolve().parents[1] / "data" / "retrieval_metrics"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_labeled_corpus(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    """41 чанк базы «Вельта» и 20 запросов с relevant_ids."""
    path = path or data_dir() / "corpus.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    chunks, queries = data["chunks"], data["queries"]
    if len(chunks) != 41 or len(queries) != 20:
        raise RuntimeError(f"ожидались 41 чанк и 20 запросов, пришло {len(chunks)} и {len(queries)}")
    return chunks, queries


def encode_passages(embedder, texts: list[str]) -> np.ndarray:
    vectors = embedder.encode(
        [E5_PASSAGE_PREFIX + text for text in texts],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype="float32")


def search_ids(embedder, doc_vecs: np.ndarray, chunks: list[dict], query: str, k: int) -> list[int]:
    """id top-k чанков. Векторы нормированы, косинус равен скалярному произведению."""
    query_vec = np.asarray(
        embedder.encode(E5_QUERY_PREFIX + query, normalize_embeddings=True),
        dtype="float32",
    )
    order = np.argsort(query_vec @ doc_vecs.T)[::-1][:k]
    return [int(chunks[int(index)]["id"]) for index in order]


def load_embedder_cpu():
    """Урок считает этот корпус на CPU: 41 чанк, секунды."""
    return load_embedder(E5_MODEL, device="cpu")


def precision_at_k(found_ids, relevant_ids, k: int) -> float:
    """Доля релевантных среди k выданных. Знаменатель — размер выдачи."""
    hits = [item for item in list(found_ids)[:k] if item in relevant_ids]
    return len(hits) / k


def recall_at_k(found_ids, relevant_ids, k: int) -> float:
    """Доля релевантных чанков, попавших в top-k. Знаменатель — |R|."""
    hits = [item for item in list(found_ids)[:k] if item in relevant_ids]
    return len(hits) / len(relevant_ids)


def reciprocal_rank(found_ids, relevant_ids) -> float:
    """1 / позиция первого релевантного. Ноль, если его нет в выдаче."""
    for rank, item in enumerate(found_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def precision_ceiling(n_relevant: int, k: int) -> float:
    """Больше слотов, чем релевантных чанков, занять нечем."""
    return min(n_relevant, k) / k


def recall_ceiling(n_relevant: int, k: int) -> float:
    """В выдачу не помещается больше K чанков."""
    return min(n_relevant, k) / n_relevant


def separate_retrieval(reason: str) -> bool:
    """Нужно ли из-за этого довода мерить поиск отдельно от ответа."""
    return SEPARATE_RETRIEVAL[reason]


def metric_for(situation: str) -> str:
    """Какая из трёх метрик здесь важнее остальных."""
    return METRIC_FOR[situation]


def flat_recall_holds(conclusion: str) -> bool:
    """Вывод по числам, где recall@20 почти равен recall@5."""
    return FLAT_RECALL_CONCLUSIONS[conclusion]

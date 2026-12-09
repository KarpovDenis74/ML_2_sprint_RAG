"""Путь запроса до чанков: embed → search → filter → return.

Векторная база отдаёт ближайших. Пайплайн решает, сколько из них
оставлять. Порог отсекает слабое сходство и умеет вернуть пусто,
если запрос не про этот корпус. Порядок внутри списка задаёт эмбеддер:
тематически близкий, но неверный чанк порог не останавливает.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from utils.embeddings import E5_MODEL, E5_PASSAGE_PREFIX, E5_QUERY_PREFIX

# Стартовый порог урока. Его калибруют на своей разметке, не переносят
# с другой модели: шкала косинуса у эмбеддеров разная.
DEFAULT_THRESHOLD = 0.83
COLLECTION = "knowledge_base"


def data_dir() -> Path:
    folder = Path(__file__).resolve().parents[1] / "data" / "retrieval"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_retrieval_set(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    """30 чанков и 10 запросов с эталонными id.

    У запроса вне базы relevant_ids пустой: правильная выдача — ничего.
    """
    path = path or data_dir() / "corpus.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    chunks = data["chunks"]
    queries = data["queries"]
    if len(chunks) != 30 or len(queries) != 10:
        raise RuntimeError(f"ожидались 30 чанков и 10 запросов, пришло {len(chunks)} и {len(queries)}")
    return chunks, queries


def encode_passages(embedder, texts: list[str]) -> np.ndarray:
    """Чанки кодируются с префиксом passage: той же моделью, что и запросы."""
    vectors = embedder.encode(
        [E5_PASSAGE_PREFIX + text for text in texts],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype="float32")


def build_collection(chunks: list[dict], embeddings: np.ndarray):
    """Коллекция в памяти. Косинус задан явно: у Chroma по умолчанию l2."""
    import chromadb
    from chromadb.config import Settings

    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[str(chunk["id"]) for chunk in chunks],
        embeddings=np.ascontiguousarray(embeddings, dtype="float32").tolist(),
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[{"category": chunk["category"]} for chunk in chunks],
    )
    return collection


def retrieve(query: str, collection, embedder, k: int = 5, threshold: float = 0.0) -> list[tuple[str, str, float]]:
    """Четыре шага: вектор запроса, топ-k, порог по сходству, список для модели.

    Chroma возвращает расстояние. Сходство — это 1 − dist. Если порог
    не прошёл никто, список пустой: так и должно быть для вопроса не из базы.
    """
    query_vec = embedder.encode(E5_QUERY_PREFIX + query, normalize_embeddings=True)
    found = collection.query(query_embeddings=[query_vec.tolist()], n_results=k)
    kept = []
    for chunk_id, document, distance in zip(
        found["ids"][0],
        found["documents"][0],
        found["distances"][0],
    ):
        similarity = 1.0 - distance
        if similarity >= threshold:
            kept.append((chunk_id, document, similarity))
    return kept


def relevant_sets(queries: list[dict]) -> dict[int, set[int]]:
    """Индекс запроса → множество эталонных id."""
    return {index: set(item["relevant_ids"]) for index, item in enumerate(queries)}


def is_problem(top_ids: list[int], relevant: set[int]) -> bool:
    """Верхний чанк не из разметки. Пустая выдача и пустая разметка — тоже промах.

    Для запроса вне базы relevant пуст, поэтому любой возвращённый id
    считается ошибкой. Порог здесь не участвует: диагностика смотрит
    сырой порядок эмбеддера.
    """
    return (not top_ids) or (top_ids[0] not in relevant)


def problem_indexes(queries: list[dict], collection, embedder, k: int = 5) -> list[int]:
    """Запросы, у которых первый чанк сырого топ-k нерелевантен."""
    relevant = relevant_sets(queries)
    problems = []
    for index, item in enumerate(queries):
        hits = retrieve(item["query"], collection, embedder, k=k, threshold=0.0)
        top_ids = [int(chunk_id) for chunk_id, _, _ in hits]
        if is_problem(top_ids, relevant[index]):
            problems.append(index)
    return problems

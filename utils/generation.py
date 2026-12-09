"""Генерация ответа и гибрид плотного поиска с BM25.

Чанки, которые дошли до промпта, — единственный источник фактов.
Системная инструкция велит отвечать только по ним и честно говорить,
если ответа нет. Плотный поиск ловит перефраз, BM25 — редкий токен.
Сырые оценки складывать нельзя: косинус и BM25 живут в разных шкалах.
Списки сливаются через RRF, как перефразировки в прошлом уроке.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from utils.embeddings import E5_MODEL, E5_PASSAGE_PREFIX, E5_QUERY_PREFIX, load_embedder
from utils.query_transform import rrf

SYSTEM = (
    "Ты — ассистент поддержки. Отвечай ТОЛЬКО по приведённым фрагментам "
    "базы знаний. Если ответа в них нет, ответь: «В базе знаний ответа "
    "нет». Отвечай кратко, одним-двумя предложениями."
)
_WORD = re.compile(r"\w+", re.UNICODE)


def data_dir() -> Path:
    folder = Path(__file__).resolve().parents[1] / "data" / "generation"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_support_corpus(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    """27 чанков сетевого оборудования и 12 запросов: смысл и точные термины."""
    path = path or data_dir() / "corpus.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    chunks, queries = data["chunks"], data["queries"]
    if len(chunks) != 27 or len(queries) != 12:
        raise RuntimeError(f"ожидались 27 чанков и 12 запросов, пришло {len(chunks)} и {len(queries)}")
    if any(chunk["id"] != index for index, chunk in enumerate(chunks)):
        raise RuntimeError("id чанка не совпадает с позицией")
    return chunks, queries


def encode_documents(embedder, texts: list[str]) -> np.ndarray:
    vectors = embedder.encode(
        [E5_PASSAGE_PREFIX + text for text in texts],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype="float32")


def dense_search(embedder, doc_vecs: np.ndarray, query: str, k: int = 3) -> list[int]:
    """Индексы top-k по косинусу. Запрос кодируется с префиксом query:."""
    query_vec = np.asarray(
        embedder.encode(E5_QUERY_PREFIX + query, normalize_embeddings=True),
        dtype="float32",
    )
    order = np.argsort(query_vec @ doc_vecs.T)[::-1][:k]
    return [int(index) for index in order]


def tokenize(text: str) -> list[str]:
    """Слова в нижнем регистре. Код E-52 распадается на e и 52, и в запросе, и в документе."""
    return _WORD.findall(text.lower())


def build_bm25(texts: list[str]):
    from rank_bm25 import BM25Okapi

    return BM25Okapi([tokenize(text) for text in texts])


def sparse_search(bm25, query: str, k: int = 3) -> list[int]:
    """Top-k по BM25. Редкое слово весит больше частого, длинный текст слегка штрафуется."""
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(scores)[::-1][:k]
    return [int(index) for index in order]


def hybrid_search(dense_ids: list[int], sparse_ids: list[int], k: int = 3) -> list[int]:
    """Плотная и разреженная выдачи, уже взятые с запасом, слитые по рангам."""
    return rrf([dense_ids, sparse_ids], top_k=k)


def edge_order(chunk_ids: list[int]) -> list[int]:
    """Сильные чанки по краям, слабые в середине.

    Список приходит по убыванию релевантности. Чётные позиции идут
    в начало, нечётные собираются и разворачиваются в хвост.
    Для пятёрки 1, 2, 3, 4, 5 получается 1, 3, 5, 4, 2:
    лучший в начале, второй по силе в конце.
    """
    left: list[int] = []
    right: list[int] = []
    for index, chunk_id in enumerate(chunk_ids):
        (left if index % 2 == 0 else right).append(int(chunk_id))
    right.reverse()
    return left + right


def build_messages(query: str, chunk_ids: list[int], texts: list[str]) -> list[dict]:
    """Системная инструкция, нумерованные фрагменты и вопрос отдельным блоком."""
    context = "\n".join(f"[{number}] {texts[index]}" for number, index in enumerate(chunk_ids, 1))
    user = f"Фрагменты базы знаний:\n{context}\n\nВопрос: {query}"
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]


def rag_answer(query: str, search_fn, generate, texts: list[str], k: int = 3) -> tuple[str, list[int]]:
    """Поиск, промпт, ответ. search_fn(query, k) возвращает индексы чанков."""
    chunk_ids = search_fn(query, k)
    answer = generate(build_messages(query, chunk_ids, texts))
    return answer, chunk_ids


def is_hit(chunk_ids: list[int], relevant_ids: list[int]) -> bool:
    """Нужный чанк дошёл до промпта. Это сравнение поиска, не формулировки ответа."""
    relevant = set(relevant_ids)
    return any(index in relevant for index in chunk_ids)


def gold_in_answer(answer: str, gold: str) -> bool:
    """Подстрока ключевого факта. Ломается, если модель пересказала факт другими словами."""
    return gold.lower() in answer.lower()


def choose_search(kind: str) -> str:
    """Плотный, BM25 или гибрид.

    kind:
    - meaning: перефраз, общих редких токенов нет;
    - exact: запрос и есть редкий код или имя, его надо найти дословно;
    - both: редкий токен и смысловой вопрос в одной фразе.
    """
    if kind == "meaning":
        return "плотный"
    if kind == "exact":
        return "BM25"
    if kind == "both":
        return "гибрид"
    raise ValueError(kind)


def load_embedder_cpu():
    return load_embedder(E5_MODEL, device="cpu")

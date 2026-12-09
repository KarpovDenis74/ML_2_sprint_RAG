"""Две ступени поиска: bi-encoder отбирает, cross-encoder пересортировывает.

Эмбеддер кодирует запрос и документ по отдельности. Векторы чанков
считаются один раз и лежат в индексе, поэтому первая ступень тянет
большой корпус. Реранкер смотрит пару целиком и точнее расставляет
близкие тексты, но каждый документ для него — отдельный прогон.
На весь корпус его не пускают: только на короткий список кандидатов.

Реранкер не ищет заново. Документ, который не попал в top-N, во вторую
ступень уже не вернуть.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils.embeddings import (
    E5_MODEL,
    embed_e5_docs,
    embed_e5_queries,
    load_embedder,
    pick_device,
)

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
N_QUERIES = 15
CORPUS_SIZE = 500
MIN_REL = 3
N_CANDIDATES = 20
FINAL_K = 5


def data_dir() -> Path:
    folder = Path(__file__).resolve().parents[1] / "data" / "rerank"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_rerank_slice(folder: Path | None = None) -> tuple[list[str], list[str], list[set[int]]]:
    """500 документов и 15 запросов русского MIRACL с разметкой.

    Берутся первые запросы, у которых размечено хотя бы три релевантных
    документа. Иначе precision@5 упёрлась бы в потолок 0.2. Тексты
    обрезаются до 1000 символов, как в уроке. Пакет datasets не используется:
    этот Python собран без lzma, parquet читается напрямую.
    """
    folder = folder or data_dir()
    cache = folder / "slice.json"
    if cache.exists():
        payload = json.loads(cache.read_text(encoding="utf-8"))
        relevant = [set(ids) for ids in payload["relevant"]]
        if len(payload["corpus"]) == CORPUS_SIZE and len(payload["queries"]) == N_QUERIES:
            return payload["corpus"], payload["queries"], relevant

    corpus, queries, relevant = _build_slice()
    cache.write_text(
        json.dumps(
            {
                "corpus": corpus,
                "queries": queries,
                "relevant": [sorted(ids) for ids in relevant],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return corpus, queries, relevant


def ensure_bi_vectors(
    corpus: list[str],
    queries: list[str],
    folder: Path | None = None,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, object]:
    """Векторы e5 и сама модель. Документы кодируются один раз и кладутся на диск.

    Модель возвращается, потому что замер latency снова кодирует запрос:
    в это время и считается онлайн-стоимость bi-encoder.
    """
    folder = folder or data_dir()
    doc_path = folder / "doc_vecs.npy"
    query_path = folder / "query_vecs.npy"
    device = device or pick_device()
    bi = load_embedder(E5_MODEL, device)
    if doc_path.exists() and query_path.exists():
        doc_vecs = np.load(doc_path)
        query_vecs = np.load(query_path)
        if doc_vecs.shape == (len(corpus), 768) and query_vecs.shape == (len(queries), 768):
            return _as_float32(doc_vecs), _as_float32(query_vecs), bi

    doc_vecs = _as_float32(
        embed_e5_docs(bi, corpus, batch_size=16, show_progress_bar=False)
    )
    query_vecs = _as_float32(
        embed_e5_queries(bi, queries, batch_size=16, show_progress_bar=False)
    )
    np.save(doc_path, doc_vecs)
    np.save(query_path, query_vecs)
    return doc_vecs, query_vecs, bi


def load_reranker(device: str | None = None):
    """Cross-encoder bge-reranker-v2-m3. Оценки — логиты: больше значит релевантнее."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_MODEL, device=device or pick_device())


def retrieve(query_vec: np.ndarray, doc_vecs: np.ndarray, n: int = N_CANDIDATES) -> np.ndarray:
    """Индексы top-n по убыванию косинуса. Векторы уже единичной длины."""
    sims = np.asarray(query_vec, dtype=np.float32) @ np.asarray(doc_vecs, dtype=np.float32).T
    return np.argsort(sims)[-n:][::-1]


def rerank(query: str, cand_idx, corpus: list[str], reranker, k: int = FINAL_K, batch_size: int = 8) -> list[int]:
    """Оценки пар «запрос + документ» и первые k кандидатов по убыванию оценки.

    На вход приходят только индексы первой ступени. Новых документов
    из корпуса здесь не появляется.
    """
    pairs = [(query, corpus[int(index)]) for index in cand_idx]
    scores = np.asarray(
        reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    ).reshape(-1)
    order = np.argsort(scores)[::-1][:k]
    return [int(cand_idx[int(position)]) for position in order]


def precision_at_k(top_indices, relevant: set[int], k: int = FINAL_K) -> float:
    """Доля релевантных среди первых k. Это не recall: знаменатель — длина выдачи."""
    hits = {int(index) for index in top_indices} & set(relevant)
    return len(hits) / k


def missed_relevant(cand_idx, relevant: set[int]) -> set[int]:
    """Релевантные id, которых нет среди кандидатов. Реранкер их не увидит."""
    return set(relevant) - {int(index) for index in cand_idx}


def needs_rerank(*, corpus_is_large: bool, error_is_costly: bool, latency_is_tight: bool) -> bool:
    """Вторая ступень окупается на большом корпусе, если ошибка дорогая и время есть.

    Жёсткие десятки миллисекунд или маленький однородный FAQ — остаётся
    один bi-encoder. Реранкер всегда добавляет прогоны, даже когда
    качество почти не растёт.
    """
    if latency_is_tight or not corpus_is_large:
        return False
    return error_is_costly


def _as_float32(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values, dtype="float32")


def _build_slice() -> tuple[list[str], list[str], list[set[int]]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    repo = "mteb/MIRACLReranking"
    queries_path = hf_hub_download(repo, "ru-queries/dev-00000-of-00001.parquet", repo_type="dataset")
    qrels_path = hf_hub_download(repo, "ru-qrels/dev-00000-of-00001.parquet", repo_type="dataset")
    corpus_path = hf_hub_download(repo, "ru-corpus/dev-00000-of-00001.parquet", repo_type="dataset")

    query_rows = pq.read_table(queries_path, columns=["_id", "text"]).to_pylist()
    query_text = {row["_id"]: row["text"] for row in query_rows}

    qrels = pq.read_table(qrels_path, columns=["query-id", "corpus-id", "score"])
    judged: dict[str, dict[str, int]] = defaultdict(dict)
    for query_id, corpus_id, score in zip(
        qrels.column("query-id").to_pylist(),
        qrels.column("corpus-id").to_pylist(),
        qrels.column("score").to_pylist(),
    ):
        judged[query_id][corpus_id] = score

    chosen: list[str] = []
    for query_id in query_text:
        relevant_count = sum(1 for score in judged[query_id].values() if score >= 1)
        if relevant_count >= MIN_REL:
            chosen.append(query_id)
        if len(chosen) == N_QUERIES:
            break
    if len(chosen) < N_QUERIES:
        raise RuntimeError(f"запросов с {MIN_REL} релевантными нашлось {len(chosen)}")

    corpus_ids: list[str] = []
    seen: set[str] = set()
    for query_id in chosen:
        for corpus_id, score in judged[query_id].items():
            if score >= 1 and corpus_id not in seen:
                seen.add(corpus_id)
                corpus_ids.append(corpus_id)
    for query_id in chosen:
        for corpus_id in judged[query_id]:
            if len(corpus_ids) >= CORPUS_SIZE:
                break
            if corpus_id not in seen:
                seen.add(corpus_id)
                corpus_ids.append(corpus_id)
        if len(corpus_ids) >= CORPUS_SIZE:
            break
    corpus_ids = corpus_ids[:CORPUS_SIZE]

    wanted = set(corpus_ids)
    texts: dict[str, str] = {}
    parquet = pq.ParquetFile(corpus_path)
    for batch in parquet.iter_batches(batch_size=5000, columns=["_id", "text"]):
        for corpus_id, text in zip(batch.column("_id").to_pylist(), batch.column("text").to_pylist()):
            if corpus_id in wanted:
                texts[corpus_id] = text[:1000]
        if len(texts) == len(wanted):
            break
    missing = wanted - texts.keys()
    if missing:
        raise RuntimeError(f"в корпусе нет {len(missing)} id из разметки")

    corpus = [texts[corpus_id] for corpus_id in corpus_ids]
    index_of = {corpus_id: index for index, corpus_id in enumerate(corpus_ids)}
    queries = [query_text[query_id] for query_id in chosen]
    relevant = [
        {
            index_of[corpus_id]
            for corpus_id, score in judged[query_id].items()
            if score >= 1 and corpus_id in index_of
        }
        for query_id in chosen
    ]
    return corpus, queries, relevant

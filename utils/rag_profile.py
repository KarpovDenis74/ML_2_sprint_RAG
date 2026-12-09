"""Сводный профиль RAG: поиск и генерация на одном наборе, затем одно улучшение.

Разметка хранится на разделах, не на чанках: нарезку можно менять,
а эталон остаётся. Два чанка одного раздела занимают два слота выдачи
и считаются одним релевантным разделом. Faithfulness проверяет,
что ответ не вышел за контекст. Correctness сверяет ответ с эталонным
фактом. Высокий recall при низкой correctness — рваные чанки, не слепой поиск.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from utils.embeddings import E5_MODEL, E5_PASSAGE_PREFIX, E5_QUERY_PREFIX, load_embedder

SYSTEM = (
    "Ты — ассистент поддержки. Отвечай ТОЛЬКО по приведённым фрагментам "
    "базы знаний. Если ответа в них нет, ответь: «В базе знаний ответа "
    "нет». Отвечай кратко, одним-двумя предложениями."
)

JUDGE_FAITH = (
    "Ты — строгий эксперт по оценке ответов. Оцени, насколько ОТВЕТ опирается "
    "только на ФРАГМЕНТЫ. 5 — каждое утверждение ответа есть во фрагментах; "
    "1 — ответ содержит факты, которых во фрагментах нет. Ответ «в базе знаний "
    "ответа нет» считай полностью опирающимся на фрагменты (5). "
    "Верни только одну цифру от 1 до 5."
)

JUDGE_RELEV = (
    "Ты — строгий эксперт по оценке ответов. Оцени, отвечает ли ОТВЕТ по "
    "существу на ВОПРОС. 5 — прямой и полный ответ на заданный вопрос; "
    "1 — ответ не по теме или отказ отвечать. Верни только одну цифру от 1 до 5."
)

JUDGE_CORRECT = (
    "Ты — строгий эксперт. Сравни ОТВЕТ с ЭТАЛОННЫМ ФАКТОМ. Верни 1, если ответ "
    "передаёт эталонный факт (формулировка может отличаться), и 0, если ответ "
    "противоречит эталону, неполон или отказывается отвечать. "
    "Верни только одну цифру: 1 или 0."
)

# Задание 1. Куда вести карточку по матрице диагнозов.
DIAGNOSIS = {
    "low_recall_high_faith": "поиск",
    "high_recall_low_faith": "генерация",
    "high_scores_low_relevance": "данные",
    "low_recall_fact_in_base": "поиск",
    "truncated_context": "данные",
    "precision_near_ceiling": "нечего",
}

# Задание 2. Что можно сказать про реранкер на 30 запросах и одном расхождении.
RERANK_CALL = {
    "one_flip_is_noise": True,
    "two_metrics_prove_it": False,
    "need_a_larger_set": True,
    "latency_is_a_cost": True,
    "mrr_alone_ships": False,
}

# Задание 3. Одношаговый поиск по сходству эту задачу не приобретает.
BEYOND_SINGLE_RAG = {
    "count_under_price": True,
    "payment_methods": False,
    "fastest_of_my_orders": True,
    "return_without_box": False,
    "delivery_versus_last_year": True,
}

METRICS = [
    "precision@5",
    "recall@5",
    "MRR",
    "faithfulness",
    "answer relevance",
    "correctness",
]

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_SCORE = re.compile(r"[1-5]")
_BIT = re.compile(r"[01]")


def data_dir() -> Path:
    folder = Path(__file__).resolve().parents[1] / "data" / "rag_profile"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_knowledge_base(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    """43 раздела и 30 запросов: exact, semantic, multi, gap."""
    path = path or data_dir() / "knowledge_base.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    docs, queries = data["docs"], data["queries"]
    if len(docs) != 43 or len(queries) != 30:
        raise RuntimeError(f"ожидались 43 раздела и 30 запросов, пришло {len(docs)} и {len(queries)}")
    return docs, queries


def naive_split(text: str, size: int = 120) -> list[str]:
    """Окно фиксированной длины. Границы предложений не смотрит."""
    return [text[index : index + size] for index in range(0, len(text), size)]


def sentence_split(text: str, size: int = 120, overlap_sentences: int = 1) -> list[str]:
    """Те же 120 символов, но рез идёт между предложениями.

    В следующий чанк переносится целое предложение. Если перекрытие
    вместе с новым предложением не влезло, из начала буфера выбрасывают
    самые старые предложения. Только что добавленное остаётся.
    """
    sentences = _SENTENCE_END.split(text.strip())
    parts: list[str] = []
    buf: list[str] = []
    for sentence in sentences:
        if not sentence:
            continue
        candidate = " ".join([*buf, sentence])
        if not buf or len(candidate) <= size:
            buf.append(sentence)
            continue
        parts.append(" ".join(buf))
        buf = buf[-overlap_sentences:] + [sentence] if overlap_sentences else [sentence]
        while len(" ".join(buf)) > size and len(buf) > 1:
            buf.pop(0)
    if buf:
        parts.append(" ".join(buf))
    return [part for part in parts if part]


def index_docs(docs: list[dict], split) -> tuple[list[str], list[int]]:
    """Тексты чанков и doc_id раздела, из которого чанк вырезан."""
    chunks: list[str] = []
    owners: list[int] = []
    for doc in docs:
        for piece in split(doc["text"]):
            chunks.append(piece)
            owners.append(int(doc["doc_id"]))
    return chunks, owners


def load_embedder_cpu():
    return load_embedder(E5_MODEL, device="cpu")


def encode_chunks(embedder, chunks: list[str]) -> np.ndarray:
    vectors = embedder.encode(
        [E5_PASSAGE_PREFIX + chunk for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype="float32")


def gold_texts(docs: list[dict], relevant_docs) -> list[str]:
    """Разделы целиком, как их пометила разметка. Поиск в этом прогоне не участвует."""
    by_id = {int(doc["doc_id"]): doc["text"] for doc in docs}
    return [by_id[int(doc_id)] for doc_id in relevant_docs]


def reranked_search(
    embedder,
    reranker,
    doc_vecs: np.ndarray,
    chunks: list[str],
    owners: list[int],
    query: str,
    k: int = 5,
    n_cand: int = 20,
) -> tuple[list[str], list[int]]:
    """Плотный поиск берёт n_cand, cross-encoder оставляет k.

    Индексы argsort относятся к короткому списку кандидатов.
    Перед возвратом их переводят обратно в номера чанков корпуса.
    """
    query_vec = np.asarray(
        embedder.encode(E5_QUERY_PREFIX + query, normalize_embeddings=True),
        dtype="float32",
    )
    cand = np.argsort(query_vec @ doc_vecs.T)[::-1][:n_cand]
    scores = reranker.predict([(query, chunks[int(index)]) for index in cand])
    order = np.argsort(np.asarray(scores))[::-1][:k]
    top = [int(cand[int(index)]) for index in order]
    return [chunks[index] for index in top], [int(owners[index]) for index in top]


def search_chunks(
    embedder,
    doc_vecs: np.ndarray,
    chunks: list[str],
    owners: list[int],
    query: str,
    k: int = 5,
) -> tuple[list[str], list[int]]:
    """Тексты top-k и разделы-источники. Один раздел может встретиться дважды."""
    query_vec = np.asarray(
        embedder.encode(E5_QUERY_PREFIX + query, normalize_embeddings=True),
        dtype="float32",
    )
    top = np.argsort(query_vec @ doc_vecs.T)[::-1][:k]
    return [chunks[int(index)] for index in top], [int(owners[int(index)]) for index in top]


def precision_at_k(got_docs, relevant) -> float:
    """Уникальные релевантные разделы в выдаче, делённые на число слотов."""
    got = list(got_docs)
    if not got:
        return 0.0
    return len(set(got) & set(relevant)) / len(got)


def recall_at_k(got_docs, relevant) -> float:
    """Какая доля размеченных разделов доехала до промпта."""
    needed = list(relevant)
    if not needed:
        return 1.0
    return sum(doc in got_docs for doc in needed) / len(needed)


def mrr(got_docs, relevant) -> float:
    """1 / место первого релевантного раздела. Ноль, если его нет."""
    needed = set(relevant)
    if not needed:
        return 1.0
    for rank, doc in enumerate(got_docs, start=1):
        if doc in needed:
            return 1.0 / rank
    return 0.0


def precision_ceiling(queries: list[dict], k: int = 5) -> float:
    """Среднее |R| / K. Выше этого precision@K на этой разметке не подняться."""
    return float(np.mean([len(query["relevant_docs"]) for query in queries])) / k


def parse_score(text: str, binary: bool = False) -> int:
    """Первая цифра в коротком ответе судьи."""
    match = (_BIT if binary else _SCORE).search(text)
    if match is None:
        raise ValueError(f"судья не вернул цифру: {text!r}")
    return int(match.group())


def bootstrap_ci(before, after, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Средняя парная разница и 95% интервал. Ноль внутри интервала — эффект не доказан."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    drawn = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[drawn].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def diagnosis_of(card: str) -> str:
    return DIAGNOSIS[card]


def rerank_claim(claim: str) -> bool:
    return RERANK_CALL[claim]


def beyond_single_rag(task: str) -> bool:
    return BEYOND_SINGLE_RAG[task]

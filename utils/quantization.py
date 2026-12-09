"""Сжатие эмбеддингов: int8, Product Quantization и обрезка размерности.

Приближённый индекс ускоряет поиск, но векторы в нём по-прежнему
float32: 4 байта на координату. Миллион векторов по 1536 чисел — это
около 6 ГБ только под сами числа.

Сжать можно двумя независимыми способами. Scalar Quantization и PQ
уменьшают число байт на координату, размерность не трогают. Matryoshka
укорачивает вектор, но только если модель так учили. multilingual-e5-base
к таким не относится: обрезка его префикса ломает геометрию.

Recall здесь — не precision по ручной разметке, а доля соседей точного
IndexFlat, которых вернул сжатый индекс.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from utils.faiss_index import as_float32, cache_dir

# Срез урока: первые 10 000 пассажей MIRACL — корпус, следующие 50 —
# запросы. Это не хвост из урока про FAISS: там запросами были пассажи
# после ста тысяч.
N_CORPUS = 10_000
N_QUERIES = 50
QUERY_OFFSET = 10_000


def bytes_for(n_vectors: int, dim: int, bytes_per_coord: float = 4) -> float:
    """Байты под сами векторы, без кодовых книг и служебных структур."""
    return n_vectors * dim * bytes_per_coord


def build_scalar_quantizer(vecs: np.ndarray):
    """int8: каждая координата сжимается с 4 байт до 1.

    train() калибрует минимум и максимум по каждой координате на корпусе.
    Размерность не меняется, теоретическое сжатие — 4×.
    """
    import faiss

    vecs = as_float32(vecs)
    dim = vecs.shape[1]
    index = faiss.IndexScalarQuantizer(
        dim,
        faiss.ScalarQuantizer.QT_8bit,
        faiss.METRIC_INNER_PRODUCT,
    )
    index.train(vecs)
    index.add(vecs)
    return index


def build_pq(vecs: np.ndarray, M: int, nbits: int = 8):
    """PQ: вектор режется на M подвекторов, каждый заменяется номером центроида.

    M обязано делить размерность. При nbits=8 номер центроида — один байт,
    кодов в книге 256. Исходный вектор 768×4 байт становится M байтами.
    Кодовые книги лежат отдельно и на маленьком корпусе заметны в размере файла.
    """
    import faiss

    vecs = as_float32(vecs)
    dim = vecs.shape[1]
    if dim % M != 0:
        raise ValueError(f"M={M} не делит размерность {dim}")
    index = faiss.IndexPQ(dim, M, nbits, faiss.METRIC_INNER_PRODUCT)
    index.train(vecs)
    index.add(vecs)
    return index


def pq_overhead_bytes(dim: int, M: int, nbits: int = 8) -> int:
    """Байты кодовых книг: M книг × 2^nbits центроидов × (d/M) чисел float32."""
    sub_dim = dim // M
    return M * (1 << nbits) * sub_dim * 4


def recall_from_ids(exact_ids: np.ndarray, approx_ids: np.ndarray) -> float:
    """Доля id точной top-k, которые есть в выдаче сжатого поиска."""
    k = exact_ids.shape[1]
    hits = 0
    for exact_row, approx_row in zip(exact_ids, approx_ids):
        hits += len(set(exact_row.tolist()) & set(approx_row.tolist()))
    return hits / (len(exact_ids) * k)


def rescore_ids(
    corpus: np.ndarray,
    queries: np.ndarray,
    candidate_ids: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """Точный порядок среди уже отобранных кандидатов.

    Сжатый индекс вернул широкий список. Здесь каждый кандидат сравнивается
    с запросом по полному float32, и остаются k лучших. Это не cross-encoder:
    вторая ступень — те же векторы, только без квантования.
    """
    corpus = as_float32(corpus)
    queries = as_float32(queries)
    chosen = np.empty((len(queries), k), dtype=np.int64)
    for row, query, dest in zip(candidate_ids, queries, chosen):
        scores = corpus[row] @ query
        dest[:] = row[np.argsort(-scores)[:k]]
    return chosen


def truncate_normalize(vecs: np.ndarray, dim: int) -> np.ndarray:
    """Первые dim координат, заново приведённые к длине 1.

    Так делают с Matryoshka-моделью. У e5-base префикс не учили отдельно,
    поэтому после обрезки косинус уже не про тот же смысл.
    """
    cut = as_float32(vecs[:, :dim])
    norms = np.linalg.norm(cut, axis=1, keepdims=True)
    return cut / np.clip(norms, 1e-12, None)


def load_lesson_vectors() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """10 000 векторов корпуса и 50 запросов с префиксом query:.

    Корпус — срез уже посчитанного float32. Запросы урока лежат внутри
    тех же ста тысяч пассажей, но кодировать их нужно как query:, не как
    passage:. Пятьдесят векторов кэшируются рядом с корпусом.
    """
    folder = cache_dir()
    corpus_path = folder / "corpus_vecs.npy"
    texts_path = folder / "passages.jsonl"
    query_path = folder / "quant_query_vecs.npy"
    if not corpus_path.exists() or not texts_path.exists():
        raise FileNotFoundError(
            "нет data/faiss/corpus_vecs.npy. Сначала запустите 4_faiss_compare.py"
        )

    corpus = as_float32(np.load(corpus_path, mmap_mode="r")[:N_CORPUS])
    texts = []
    with texts_path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if line_no < QUERY_OFFSET:
                continue
            if line_no >= QUERY_OFFSET + N_QUERIES:
                break
            texts.append(json.loads(line)["text"])
    if len(texts) != N_QUERIES:
        raise RuntimeError(f"в passages.jsonl нашлось {len(texts)} запросов, нужно {N_QUERIES}")

    if query_path.exists():
        queries = np.load(query_path)
        if queries.shape == (N_QUERIES, corpus.shape[1]):
            return corpus, as_float32(queries), texts

    # Эмбеддер на Apple GPU и FAISS в одном процессе роняют интерпретатор.
    # Запросы считаются в дочернем процессе, родитель читает уже готовый файл.
    _embed_queries_in_child(texts, query_path)
    return corpus, as_float32(np.load(query_path)), texts


def _embed_queries_in_child(texts: list[str], query_path: Path) -> None:
    """Считает 50 векторов query: и сохраняет их, не оставляя GPU-контекст родителю."""
    script = """
import json, sys
from pathlib import Path
import numpy as np
from utils.embeddings import embed_e5_queries, load_embedder, pick_device

texts = json.loads(sys.stdin.read())
device = pick_device()
model = load_embedder("intfloat/multilingual-e5-base", device)
if device == "mps":
    model.half()
vecs = np.ascontiguousarray(
    embed_e5_queries(model, texts, batch_size=16, show_progress_bar=False),
    dtype="float32",
)
np.save(Path(sys.argv[1]), vecs)
"""
    subprocess.run(
        [sys.executable, "-c", script, str(query_path)],
        input=json.dumps(texts, ensure_ascii=False),
        text=True,
        check=True,
        cwd=str(Path(__file__).resolve().parents[1]),
    )

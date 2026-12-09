"""Индексы FAISS: точный перебор, ячейки IVF и граф HNSW.

Точный поиск сравнивает запрос с каждым вектором. Это IndexFlatIP,
сложность O(N · d). На десятках тысяч векторов он ещё быстрый и даёт
recall 1: его выдача — эталон, с которым сравнивают приближённые индексы.

IVFFlat заранее режет пространство на nlist ячеек (k-means) и при
запросе смотрит только nprobe ближайших. Сосед за границей ячейки
теряется, поэтому recall меньше единицы. nprobe меняют без перестройки.

HNSW строит многослойный граф и идёт по нему к запросу. Обучения нет.
Рычаг поиска — efSearch. Граф хранится поверх векторов, поэтому индекс
тяжелее Flat и IVF.

Метрика везде METRIC_INNER_PRODUCT. Векторы e5 уже единичной длины,
и скалярное произведение совпадает с косинусом.

В модуле эмбеддингов тоже есть recall_at_k, но там это доля
размеченных чанков в топ-k. Здесь recall — доля точных соседей,
которых нашёл приближённый индекс. Имена специально разные.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# Русский MIRACL: пассажи википедии, из них берут корпус и «запросы».
# Запросы в уроке — не вопросы пользователя, а другие пассажи того же
# корпуса. Так измеряют, находит ли индекс тех же соседей, что перебор.
# Урок качает hf://datasets/miracl/miracl-corpus/miracl-corpus-v1.0-ru/docs-*.jsonl.gz
N_CORPUS = 100_000
N_QUERIES = 100
MIN_CHARS = 100
MAX_CHARS = 1000


def cache_dir() -> Path:
    """Каталог с векторами и файлами индексов. В git не кладётся."""
    path = Path(__file__).resolve().parent.parent / "data" / "faiss"
    path.mkdir(parents=True, exist_ok=True)
    return path


def as_float32(vecs: np.ndarray) -> np.ndarray:
    """FAISS принимает только непрерывный float32."""
    return np.ascontiguousarray(vecs, dtype=np.float32)


def build_flat(vecs: np.ndarray):
    """Точный индекс. train() не нужен, recall относительно себя равен 1."""
    import faiss

    vecs = as_float32(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def build_ivf(vecs: np.ndarray, nlist: int, nprobe: int):
    """IVFFlat: nlist ячеек, при запросе проверяются nprobe ближайших.

    Квантайзер — отдельный IndexFlatIP. По нему запрос выбирает ячейки,
    внутри ячейки векторы лежат без сжатия и сравниваются точно.
    train() запускает k-means и требует достаточно точек на центроид:
    ориентир FAISS — от 30 до 256. nlist порядка √N … 16·√N.
    """
    import faiss

    vecs = as_float32(vecs)
    dim = vecs.shape[1]
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(vecs)
    index.add(vecs)
    index.nprobe = nprobe
    return index


def build_hnsw(
    vecs: np.ndarray,
    M: int = 32,
    ef_construction: int = 200,
    ef_search: int = 64,
):
    """HNSW: M рёбер на вершину. train() нет.

    efConstruction задаёт тщательность сборки графа и не влияет на память.
    efSearch задаёт ширину обхода при поиске, его меняют на готовом индексе.
    """
    import faiss

    vecs = as_float32(vecs)
    index = faiss.IndexHNSWFlat(vecs.shape[1], M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(vecs)
    index.hnsw.efSearch = ef_search
    return index


def index_size_mb(index, path: Path | str) -> float:
    """Пишет индекс на диск и возвращает размер файла в мегабайтах."""
    import faiss

    path = str(path)
    faiss.write_index(index, path)
    return os.path.getsize(path) / 1e6


def search_time(index, queries: np.ndarray, k: int = 10) -> float:
    """Секунды на один поиск пачки запросов. Первый вызов — прогрев."""
    import time

    queries = as_float32(queries)
    index.search(queries, k)
    started = time.perf_counter()
    index.search(queries, k)
    return time.perf_counter() - started


def recall_at_k(approx_index, exact_index, queries: np.ndarray, k: int = 10) -> float:
    """Доля точной top-k, которую вернул приближённый индекс.

    Усреднение по запросам: сумма размеров пересечений делится на
    (число запросов · k). Для IndexFlat относительно себя это 1.
    Порядок внутри top-k не учитывается, только множество id.
    """
    queries = as_float32(queries)
    _, exact = exact_index.search(queries, k)
    _, approx = approx_index.search(queries, k)
    hits = 0
    for exact_row, approx_row in zip(exact, approx):
        hits += len(set(exact_row.tolist()) & set(approx_row.tolist()))
    return hits / (len(queries) * k)


def topk_overlap(left_ids: np.ndarray, right_ids: np.ndarray) -> float:
    """Средняя доля общих id в двух выдачах одной и той же длины k."""
    k = left_ids.shape[1]
    scores = [
        len(set(left.tolist()) & set(right.tolist())) / k
        for left, right in zip(left_ids, right_ids)
    ]
    return float(np.mean(scores))


def nlist_for(n_vectors: int) -> int:
    """Число ячеек из урока: 100 на 10 тысячах, 1024 на 100 тысячах.

    √10 000 = 100, √100 000 ≈ 316. Урок берёт величину порядка √N.
    Памятка FAISS шире: 4·√N … 16·√N. На 100 тысячах 1024 центроида
    оставляют около 100 векторов на ячейку — k-means есть на чём учить.
    """
    if n_vectors <= 10_000:
        return 100
    return 1024


def collect_miracl_passages(
    n_total: int = N_CORPUS + N_QUERIES,
    min_chars: int = MIN_CHARS,
    max_chars: int = MAX_CHARS,
) -> list[str]:
    """Читает русский MIRACL и оставляет пассажи заданной длины.

    Урок делает то же через ``datasets.load_dataset(..., streaming=True)``.
    Здесь файлы ``docs-*.jsonl.gz`` качаются по одному и читаются через gzip:
    пакет datasets при импорте тянет lzma, а этот Python собран без него.
    Чтение останавливается, как только набрано n_total подходящих текстов,
    весь корпус из 9.5 млн строк не нужен.
    """
    import gzip
    import json

    from huggingface_hub import hf_hub_download, list_repo_files

    repo = "miracl/miracl-corpus"
    files = sorted(
        path
        for path in list_repo_files(repo, repo_type="dataset")
        if path.startswith("miracl-corpus-v1.0-ru/docs-") and path.endswith(".jsonl.gz")
    )
    if not files:
        raise RuntimeError("в репозитории miracl/miracl-corpus нет русских docs-*.jsonl.gz")

    texts: list[str] = []
    for filename in files:
        local = hf_hub_download(repo, filename, repo_type="dataset")
        with gzip.open(local, "rt", encoding="utf-8") as handle:
            for line in handle:
                text = json.loads(line)["text"].strip()
                if min_chars <= len(text) <= max_chars:
                    texts.append(text)
                if len(texts) >= n_total:
                    return texts
    raise RuntimeError(f"в файлах нашлось только {len(texts)} пассажей из {n_total}")


def load_or_build_vectors(
    n_corpus: int = N_CORPUS,
    n_queries: int = N_QUERIES,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Возвращает векторы корпуса, векторы запросов и сами тексты.

    Повторный запуск читает .npy. Первый считает эмбеддинги e5-base
    и кладёт их в data/faiss. На GPU урока это 10–15 минут. На Apple GPU
    модель идёт в fp16 батчами по 32: полный проход около получаса,
    обрыв продолжается с последнего записанного батча.
    """
    import json

    folder = cache_dir()
    corpus_path = folder / "corpus_vecs.npy"
    query_path = folder / "query_vecs.npy"
    texts_path = folder / "passages.jsonl"
    n_total = n_corpus + n_queries

    if texts_path.exists():
        texts = [json.loads(line)["text"] for line in texts_path.read_text(encoding="utf-8").splitlines() if line]
    else:
        texts = collect_miracl_passages(n_total)
        with texts_path.open("w", encoding="utf-8") as handle:
            for text in texts:
                handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    if len(texts) < n_total:
        raise RuntimeError(f"в кэше {len(texts)} пассажей, нужно {n_total}")
    corpus_texts = texts[:n_corpus]
    query_texts = texts[n_corpus:n_total]

    corpus_vecs = _embed_cached(corpus_texts, corpus_path, kind="docs")
    query_vecs = _embed_cached(query_texts, query_path, kind="queries")
    return corpus_vecs, query_vecs, corpus_texts, query_texts


def _embed_cached(texts: list[str], path: Path, kind: str) -> np.ndarray:
    """Считает векторы батчами и дописывает прогресс рядом с .npy."""
    progress_path = Path(str(path) + ".progress")
    n_texts = len(texts)
    if path.exists() and progress_path.exists() and int(progress_path.read_text()) >= n_texts:
        saved = np.load(path)
        if saved.shape == (n_texts, 768):
            return as_float32(saved)

    from utils.embeddings import (
        E5_MODEL,
        embed_e5_docs,
        embed_e5_queries,
        load_embedder,
        pick_device,
    )

    device = pick_device()
    model = load_embedder(E5_MODEL, device)
    # fp32 батч на 64 пассажа не влезает в память Apple GPU.
    # fp16 и батч 32 держат ту же единичную норму и проходят устойчиво.
    # На Apple GPU крупный батч со временем раздувает память и процесс падает.
    # Батч 8 и очистка кэша после каждого шага доходят до конца.
    batch_size = 8 if device == "mps" else 64
    if device == "mps":
        model.half()
    embed = embed_e5_docs if kind == "docs" else embed_e5_queries

    mode = "r+" if path.exists() else "w+"
    matrix = np.lib.format.open_memmap(path, mode=mode, dtype=np.float32, shape=(n_texts, 768))
    start = int(progress_path.read_text()) if progress_path.exists() else 0
    for offset in range(start, n_texts, batch_size):
        chunk = texts[offset : offset + batch_size]
        matrix[offset : offset + len(chunk)] = as_float32(
            embed(model, chunk, batch_size=batch_size, show_progress_bar=False)
        )
        if device == "mps":
            import torch

            torch.mps.empty_cache()
        done = offset + len(chunk)
        if done == n_texts or done % 3200 == 0:
            matrix.flush()
            progress_path.write_text(str(done))
            print(f"  {path.name}: {done}/{n_texts}", flush=True)
    matrix.flush()
    progress_path.write_text(str(n_texts))
    # FAISS в том же процессе, что и живой контекст MPS, на этой машине
    # падает. Модель отпускаем до возврата в бенчмарк.
    del model
    import gc

    gc.collect()
    if device == "mps":
        import torch

        torch.mps.empty_cache()
    return as_float32(np.load(path))

"""Sentence embeddings: один вектор на чанк и поиск по косинусу.

Для RAG нужен не hidden state языковой модели и не строка из таблицы
input embeddings. Нужен отдельный энкодер, которого учили сближать
тексты с одним смыслом и расталкивать далёкие. Так устроены E5, BGE
и остальные sentence-эмбеддеры: энкодер, пулинг всех токенов в один
вектор и контрастивное дообучение.

Длина вектора у моделей разная (у e5-base 768, у bge-m3 1024), и шкала
косинуса тоже разная. Сравнивают порядок ближайших чанков, а не
абсолютное значение «cos > 0.7».

После L2-нормализации знаменатель косинуса равен единице, и сходство
сводится к скалярному произведению. ``normalize_embeddings=True``
делает это сразу в ``encode``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Рабочий выбор урока для русскоязычного корпуса среднего размера.
E5_MODEL = "intfloat/multilingual-e5-base"
# Тяжелее и с более широкой шкалой сходства. Префиксов не ждёт.
BGE_M3_MODEL = "BAAI/bge-m3"

# E5 учили отдельно на коротких запросах и на длинных фрагментах.
# Без этих префиксов модель отвечает, но ранжирование проседает.
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "

# Пять запросов и ручная разметка релевантных чанков из задания.
QUERIES = [
    "Как восстановить пароль от личного кабинета?",
    "Сколько идёт доставка в Санкт-Петербург?",
    "Можно ли вернуть товар после распаковки?",
    "Какая гарантия на холодильники?",
    "Принимаете ли вы оплату криптовалютой?",
]
RELEVANT = {
    0: {22, 23},
    1: {8},
    2: {14, 15, 17},
    3: {0, 6},
    4: {29},
}


def load_faq_corpus(path: Path | None = None) -> list[str]:
    """50 чанков FAQ магазина техники. Файл скачан из урока."""
    import json

    if path is None:
        path = Path(__file__).resolve().parent.parent / "data" / "samples" / "corpus.json"
    with path.open(encoding="utf-8") as handle:
        corpus = json.load(handle)
    if not isinstance(corpus, list) or len(corpus) != 50:
        raise ValueError(f"ожидался список из 50 строк, получили {type(corpus).__name__}")
    return corpus


def pick_device() -> str:
    """cuda на ВМ урока, mps на Apple Silicon, иначе cpu.

    Счёт один и тот же. Меняется только то, где лежат веса.
    """
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _relax_datasets_lzma() -> None:
    """datasets импортирует lzma сразу, даже если архивы xz не читают.

    Этот Python собран без liblzma. Правка точечная: импорт становится
    необязательным, gzip-корпус от этого не зависит. Повторный вызов
    ничего не меняет.
    """
    import sys
    from pathlib import Path

    for entry in sys.path:
        extract = Path(entry) / "datasets" / "utils" / "extract.py"
        if not extract.is_file():
            continue
        text = extract.read_text(encoding="utf-8")
        if "except ModuleNotFoundError:" in text and "import lzma" in text:
            return
        needle = "import lzma\n"
        if needle not in text:
            return
        extract.write_text(
            text.replace(
                needle,
                "try:\n    import lzma\nexcept ModuleNotFoundError:\n    lzma = None\n",
                1,
            ),
            encoding="utf-8",
        )
        cached = extract.parent / "__pycache__"
        for pyc in cached.glob("extract*.pyc"):
            pyc.unlink()
        return


def load_embedder(model_name: str, device: str | None = None):
    """Поднимает SentenceTransformer. Первый вызов скачивает веса."""
    _relax_datasets_lzma()
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device or pick_device())


def encode_before_normalize(model, texts: list[str]) -> np.ndarray:
    """Вектор после mean pooling, до слоя Normalize.

    У multilingual-e5 в sentence-transformers нормализация стоит
    отдельным модулем модели. ``normalize_embeddings=True`` тогда
    ничего не меняет: ``encode`` и так возвращает единичные векторы.
    Длину, о которой говорит урок, видно только до этого слоя.
    Mean pooling укорачивает вектор, если токены смотрят в разные
    стороны, и L2 начинает путать длину с близостью смысла.
    """
    import torch

    features = model.tokenize(texts)
    features = {
        key: value.to(model.device)
        for key, value in features.items()
        if isinstance(value, torch.Tensor)
    }
    with torch.no_grad():
        hidden = model[0](features)
        pooled = model[1](hidden)["sentence_embedding"]
    return pooled.float().cpu().numpy()


def _encode(
    model,
    texts: list[str],
    normalize: bool,
    *,
    batch_size: int = 32,
    show_progress_bar: bool = False,
) -> np.ndarray:
    vectors = model.encode(
        texts,
        normalize_embeddings=normalize,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )
    return np.asarray(vectors)


def embed_e5_docs(
    model,
    texts: list[str],
    normalize: bool = True,
    *,
    batch_size: int = 32,
    show_progress_bar: bool = False,
) -> np.ndarray:
    """Документы E5: перед каждым чанком стоит ``passage: ``."""
    inputs = [E5_PASSAGE_PREFIX + text for text in texts]
    return _encode(
        model,
        inputs,
        normalize,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )


def embed_e5_queries(
    model,
    texts: list[str],
    normalize: bool = True,
    *,
    batch_size: int = 32,
    show_progress_bar: bool = False,
) -> np.ndarray:
    """Запросы E5: перед каждым запросом стоит ``query: ``."""
    inputs = [E5_QUERY_PREFIX + text for text in texts]
    return _encode(
        model,
        inputs,
        normalize,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )


def embed_bgem3(
    model,
    texts: list[str],
    normalize: bool = True,
    *,
    batch_size: int = 32,
    show_progress_bar: bool = False,
) -> np.ndarray:
    """BGE-M3 кодирует запросы и документы одним и тем же способом."""
    return _encode(
        model,
        texts,
        normalize,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )


def cosine_similarity_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """Матрица косинусов формы (запросы, документы).

    Векторы уже единичной длины, поэтому делить на нормы не нужно:
    ``cos(a, b) = a · b``, а для всех пар сразу это ``queries @ docs.T``.
    """
    return queries @ docs.T


def l2_distance_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """Попарные L2-расстояния. Меньше — ближе, в отличие от косинуса.

    Mean pooling даёт вектору длину, которая зависит от того, насколько
    токены смотрели в одну сторону. Два текста про одно и то же могут
    быть сонаправлены и при этом разной длины, и L2 разведёт их.
    Косинус на длину не смотрит.
    """
    query_norm = np.sum(queries * queries, axis=1, keepdims=True)
    doc_norm = np.sum(docs * docs, axis=1, keepdims=True)
    squared = query_norm + doc_norm.T - 2.0 * (queries @ docs.T)
    return np.sqrt(np.maximum(squared, 0.0))


def top_k(sim_row: np.ndarray, k: int = 3) -> np.ndarray:
    """Индексы k наибольших значений. ``argsort`` идёт по возрастанию."""
    return np.argsort(sim_row)[-k:][::-1]


def nearest_by_distance(distance_row: np.ndarray, k: int = 3) -> np.ndarray:
    """Индексы k наименьших расстояний."""
    return np.argsort(distance_row)[:k]


def precision_at_k(top_indices, relevant_set: set[int], k: int = 3) -> float:
    """Доля релевантных среди первых k. Знаменатель всегда k.

    Для RAG это прямой вопрос: эти k чанков целиком уйдут в промпт,
    и каждый лишний — шум для языковой модели.
    """
    hits = {int(index) for index in list(top_indices)[:k]} & relevant_set
    return len(hits) / k


def recall_at_k(top_indices, relevant_set: set[int], k: int = 3) -> float:
    """Какую долю всех релевантных чанков запрос нашёл в топ-k.

    Знаменатель — размер разметки. У запроса с одним ответом и у
    запроса с тремя ответами шкала разная, поэтому на этом корпусе
    precision@k устойчивее.
    """
    if not relevant_set:
        return 0.0
    hits = {int(index) for index in list(top_indices)[:k]} & relevant_set
    return len(hits) / len(relevant_set)


def hit_at_k(top_indices, relevant_set: set[int], k: int = 3) -> float:
    """1, если в топ-k есть хотя бы один релевантный чанк."""
    hits = {int(index) for index in list(top_indices)[:k]} & relevant_set
    return 1.0 if hits else 0.0


def reciprocal_rank(sim_row: np.ndarray, relevant_set: set[int]) -> float:
    """1 / позиция первого релевантного. Ноль, если его нет вовсе."""
    order = np.argsort(sim_row)[::-1]
    for rank, index in enumerate(order, start=1):
        if int(index) in relevant_set:
            return 1.0 / rank
    return 0.0


def evaluate(name: str, sim_matrix: np.ndarray, queries: list[str], relevant: dict[int, set[int]], k: int = 3) -> float:
    """Печатает precision@k по запросам и среднее. Возвращает среднее."""
    print(f"\n=== {name} ===")
    per_query = []
    for index, query in enumerate(queries):
        top = top_k(sim_matrix[index], k=k)
        score = precision_at_k(top, relevant[index], k=k)
        per_query.append(score)
        short = query if len(query) <= 50 else query[:47] + "..."
        print(f"  P@{k} = {score:.2f}  | {short}")
    mean = sum(per_query) / len(per_query)
    print("  -----")
    print(f"  Mean P@{k} = {mean:.3f}")
    return mean

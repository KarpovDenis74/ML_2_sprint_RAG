"""Chroma и Qdrant поверх тех же векторов, которые раньше лежали в FAISS.

FAISS отвечает на один вопрос: какие векторы ближе всего. У записи есть
только целочисленный id. Перезапуск стирает индекс из памяти, метаданные
приходится держать сбоку, а фильтр по категории возможен лишь после поиска.

Векторная база хранит текст и атрибуты рядом с вектором, пишет их на диск
и отбирает соседей уже среди записей, которые проходят условие. Chroma
делает это внутри процесса. Qdrant — отдельным сервисом; если сервер на
порту 6333 не запущен, клиент открывает ту же папку на диске и вызывает
те же методы.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

META_KEYS = ("category", "source", "date", "date_int")
KB_QUERY = "сроки и условия возврата средств"
COLLECTION = "knowledge_base"


def data_dir() -> Path:
    """Каталог корпуса, векторов и файлов обеих баз."""
    folder = Path(__file__).resolve().parents[1] / "data" / "vectordb"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_kb_corpus(path: Path | None = None) -> list[dict]:
    """100 чанков базы знаний: текст, категория, источник и дата."""
    path = path or data_dir() / "corpus.json"
    with path.open(encoding="utf-8") as handle:
        corpus = json.load(handle)
    if len(corpus) != 100:
        raise RuntimeError(f"в корпусе {len(corpus)} записей, в уроке их 100")
    return corpus


def metadata_rows(corpus: list[dict]) -> list[dict]:
    """Атрибуты, которые база хранит рядом с вектором."""
    return [{key: item[key] for key in META_KEYS} for item in corpus]


def ensure_kb_vectors(
    texts: list[str],
    query: str = KB_QUERY,
    folder: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Векторы passage: для корпуса и один вектор query:.

    Считаются в дочернем процессе. Родитель потом открывает Chroma и Qdrant
    и не держит модель на Apple GPU в том же процессе, что и их индексы.
    """
    folder = folder or data_dir()
    vecs_path = folder / "kb_vecs.npy"
    query_path = folder / "kb_query.npy"
    if vecs_path.exists() and query_path.exists():
        vecs = np.load(vecs_path)
        query_vec = np.load(query_path)
        if vecs.shape == (len(texts), query_vec.shape[0]):
            return _as_float32(vecs), _as_float32(query_vec)

    _embed_in_child(texts, query, vecs_path, query_path)
    return _as_float32(np.load(vecs_path)), _as_float32(np.load(query_path))


def open_chroma(path: Path):
    """Локальная база на диске. Отдельный сервер не нужен."""
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=str(path),
        settings=Settings(anonymized_telemetry=False),
    )


def build_chroma_collection(client, embeddings: np.ndarray, documents: list[str], metadatas: list[dict]):
    """Коллекция с косинусом. Прошлый прогон стирается, чтобы ids не конфликтовали."""
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[str(i) for i in range(len(documents))],
        embeddings=_as_float32(embeddings).tolist(),
        documents=documents,
        metadatas=metadatas,
    )
    return collection


def qdrant_server_up(host: str = "localhost", port: int = 6333) -> bool:
    """True, если на порту уже отвечает сервер из docker run."""
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, port)) == 0


def open_qdrant(path: Path, host: str = "localhost", port: int = 6333):
    """Сервер на 6333, если он поднят. Иначе та же библиотека пишет в папку path.

    Методы create_collection, upsert и query_points в обоих режимах одни.
    На локальном клиенте индекс по payload не ускоряет фильтр: это делает
    только сервер. Само условие фильтра применяется и там, и там.
    """
    from qdrant_client import QdrantClient

    if qdrant_server_up(host, port):
        return QdrantClient(host=host, port=port), "server"
    return QdrantClient(path=str(path)), "local"


def build_qdrant_collection(client, embeddings: np.ndarray, metadatas: list[dict]):
    """Коллекция COSINE и индекс по полю category. wait=True дожидается записи."""
    from qdrant_client import models

    embeddings = _as_float32(embeddings)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(
            size=embeddings.shape[1],
            distance=models.Distance.COSINE,
        ),
    )
    client.create_payload_index(
        COLLECTION,
        field_name="category",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.upsert(
        COLLECTION,
        points=[
            models.PointStruct(id=i, vector=embeddings[i].tolist(), payload=metadatas[i])
            for i in range(len(metadatas))
        ],
        wait=True,
    )


def qdrant_hits(client, query_vec: np.ndarray, limit: int = 3, query_filter=None):
    """Точки query_points. score — косинусное сходство, больше значит ближе."""
    response = client.query_points(
        COLLECTION,
        query=_as_float32(query_vec).tolist(),
        limit=limit,
        query_filter=query_filter,
        with_payload=True,
    )
    return response.points


def category_filter(category: str):
    """Qdrant-фильтр точного равенства. Chroma для того же пишет словарь where."""
    from qdrant_client import models

    return models.Filter(
        must=[
            models.FieldCondition(
                key="category",
                match=models.MatchValue(value=category),
            )
        ]
    )


def category_since_filter(category: str, date_int: int):
    """Категория и дата не раньше date_int. Дата хранится числом YYYYMMDD.

    Chroma сравнивает $gte только с числами, строка даты для диапазона не годится.
    В Qdrant Range принимает то же число. ISO-дату сервер понимает через DatetimeRange.
    """
    from qdrant_client import models

    return models.Filter(
        must=[
            models.FieldCondition(
                key="category",
                match=models.MatchValue(value=category),
            ),
            models.FieldCondition(key="date_int", range=models.Range(gte=date_int)),
        ]
    )


def choose_store(*, needs_filter: bool, single_process: bool, rich_ops: bool) -> str:
    """Три вопроса урока по порядку: фильтр, потом нагрузка, потом сложность условий.

    needs_filter — соседей надо искать сразу среди записей с нужными атрибутами.
    single_process — один процесс, без очереди клиентов и без кластера.
    rich_ops — сложные условия, гибридный поиск или масштаб на несколько узлов.
    """
    if not needs_filter:
        return "FAISS"
    if single_process and not rich_ops:
        return "Chroma"
    return "Qdrant"


def _as_float32(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values, dtype="float32")


def _embed_in_child(texts: list[str], query: str, vecs_path: Path, query_path: Path) -> None:
    script = """
import json, sys
from pathlib import Path
import numpy as np
from utils.embeddings import embed_e5_docs, embed_e5_queries, load_embedder, pick_device

payload = json.loads(sys.stdin.read())
device = pick_device()
model = load_embedder("intfloat/multilingual-e5-base", device)
if device == "mps":
    model.half()
docs = np.ascontiguousarray(
    embed_e5_docs(model, payload["texts"], batch_size=32, show_progress_bar=False),
    dtype="float32",
)
query = np.ascontiguousarray(
    embed_e5_queries(model, [payload["query"]], batch_size=1, show_progress_bar=False),
    dtype="float32",
)[0]
np.save(Path(payload["vecs"]), docs)
np.save(Path(payload["query_vec"]), query)
"""
    subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(
            {
                "texts": texts,
                "query": query,
                "vecs": str(vecs_path),
                "query_vec": str(query_path),
            },
            ensure_ascii=False,
        ),
        text=True,
        check=True,
        cwd=str(Path(__file__).resolve().parents[1]),
    )

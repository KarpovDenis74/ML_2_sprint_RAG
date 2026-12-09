"""Переписать запрос до поиска: несколько формулировок или гипотетический ответ.

Реранкер, порог и K работают только с тем, что первая ступень уже достала.
Короткий разговорный запрос часто не совпадает словами с формальным
документом, и нужный чанк в кандидаты не попадает. Индекс при этом
не трогают: меняется только текст, который кодируют как query:.

Query expansion ищет по нескольким перефразировкам и сливает списки
по рангам (RRF), а не по сырому косинусу: шкалы разных формулировок
несравнимы. HyDE пишет псевдоответ в стиле базы и ищет по среднему
его вектора и вектора вопроса. Пользователю этот текст не показывают.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from utils.embeddings import E5_MODEL, E5_PASSAGE_PREFIX, E5_QUERY_PREFIX, load_embedder

RRF_K = 60
LOCAL_LLM = "Qwen/Qwen2.5-1.5B-Instruct"
_BULLET = re.compile(r"^(\d+[\.\)]\s+|[-*•]\s+)")


def data_dir() -> Path:
    folder = Path(__file__).resolve().parents[1] / "data" / "query_transform"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_shop(path: Path | None = None) -> tuple[list[dict], list[dict]]:
    """84 формальных чанка магазина и 24 коротких запроса с разметкой."""
    path = path or data_dir() / "corpus.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    chunks, queries = data["chunks"], data["queries"]
    if len(chunks) != 84 or len(queries) != 24:
        raise RuntimeError(f"ожидались 84 чанка и 24 запроса, пришло {len(chunks)} и {len(queries)}")
    if any(chunk["id"] != index for index, chunk in enumerate(chunks)):
        raise RuntimeError("id чанка не совпадает с позицией в списке")
    return chunks, queries


def encode_documents(embedder, texts: list[str]) -> np.ndarray:
    vectors = embedder.encode(
        [E5_PASSAGE_PREFIX + text for text in texts],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(vectors, dtype="float32")


def encode_query(embedder, text: str) -> np.ndarray:
    """Гипотетический ответ тоже кодируется как query:, не как passage:."""
    vector = embedder.encode(E5_QUERY_PREFIX + text, normalize_embeddings=True)
    return np.asarray(vector, dtype="float32")


def search(embedder, doc_vecs: np.ndarray, text: str, n: int = 50) -> list[int]:
    """Индексы top-n по убыванию косинуса. В RRF уходит весь список, не пятёрка."""
    scores = encode_query(embedder, text) @ doc_vecs.T
    return [int(index) for index in np.argsort(scores)[::-1][:n]]


def search_by_vector(doc_vecs: np.ndarray, vector: np.ndarray, k: int = 5) -> list[int]:
    """Поиск по уже собранному вектору. Перед сравнением он приводится к длине 1."""
    vector = np.asarray(vector, dtype="float32")
    vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
    scores = vector @ doc_vecs.T
    return [int(index) for index in np.argsort(scores)[::-1][:k]]


def parse_lines(text: str, n: int) -> list[str]:
    """Строки ответа модели. Нумерацию и маркеры списка снимаем: в промпте их просили не ставить."""
    rows = []
    for line in text.splitlines():
        line = _BULLET.sub("", line.strip()).replace("**", "").strip()
        if line:
            rows.append(line)
    return rows[:n]


def expand(query: str, generate, n: int = 5) -> list[str]:
    """n перефразировок официальными словами. Фактов модель сочинять не должна."""
    text = generate(
        [
            {
                "role": "system",
                "content": "Ты помощник поиска по базе знаний интернет-магазина.",
            },
            {
                "role": "user",
                "content": (
                    f"Переформулируй запрос клиента {n} способами "
                    "официальными словами из базы знаний. Используй полные фразы (не одно "
                    "слово), синонимы и термины. По одной формулировке на строку, без "
                    f"нумерации.\n\nЗапрос: {query}"
                ),
            },
        ],
        max_tokens=160,
    )
    return parse_lines(text, n)


def rrf(ranked_lists: list[list[int]], k: int = RRF_K, top_k: int = 5) -> list[int]:
    """Слияние по обратным рангам. Первое место весит 1/(k+1), при k=60 это 1/61.

    Абсолютный косинус разных формулировок складывать нельзя: у одной
    слабый лидер может быть 0.8, у другой сильный едва дотягивает до 0.75.
    """
    scores: dict[int, float] = defaultdict(float)
    for listing in ranked_lists:
        for rank, doc in enumerate(listing, start=1):
            scores[int(doc)] += 1.0 / (k + rank)
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    return [doc for doc, _ in ranked[:top_k]]


def hyde(query: str, generate, embedder, doc_vecs: np.ndarray, top_k: int = 5) -> tuple[str, list[int]]:
    """Псевдоответ плюс вектор вопроса. Ищем по их сумме, потом нормируем.

    Текст может содержать выдуманные детали. В выдачу он не идёт:
    нужен только как точка в пространстве эмбеддера.
    """
    document = generate(
        [
            {
                "role": "system",
                "content": "Ты пишешь короткие ответы из базы знаний интернет-магазина.",
            },
            {
                "role": "user",
                "content": (
                    "Напиши короткий (1-2 предложения) фрагмент-"
                    "ответ из базы знаний на вопрос клиента официальным языком. Только "
                    f"текст ответа.\n\nВопрос: {query}"
                ),
            },
        ],
        max_tokens=110,
    )
    combined = encode_query(embedder, query) + encode_query(embedder, document)
    return document.strip(), search_by_vector(doc_vecs, combined, top_k)


def recall_at_k(found: list[int], relevant: set[int], k: int = 5) -> float:
    """Доля размеченных документов, которые попали в первые k.

    Знаменатель — размер разметки, не k. Это и есть «дошёл ли документ до выдачи».
    """
    if not relevant:
        return 0.0
    hits = {int(index) for index in found[:k]} & set(relevant)
    return len(hits) / len(relevant)


def choose_query_step(*, kind: str) -> str:
    """Обычный поиск, расширение или HyDE.

    kind:
    - plain: разрыва формулировок нет или ответ нужен за десятки миллисекунд;
    - abbrev: аббревиатуры, сленг, синонимы, короткая фраза против официальных терминов;
    - facts: узкий факт с числами, которые модель легко сочинит;
    - prose: по запросу можно уверенно написать текст в стиле статей корпуса.
    """
    if kind == "plain":
        return "обычный поиск"
    if kind == "prose":
        return "HyDE"
    if kind in {"abbrev", "facts"}:
        return "query expansion"
    raise ValueError(kind)


class LocalGenerator:
    """Жадная генерация локальной инструкционной моделью. temperature=0 урока — это do_sample=False.

    На ВМ урока тот же вызов идёт в llama.cpp с Qwen3.5-4B. Здесь сервера
    нет, поэтому отвечает модель, которая уже лежит в кэше. Интерфейс
    тот же: список сообщений и max_tokens.
    """

    def __init__(self, model_name: str = LOCAL_LLM, device: str = "cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device == "mps" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
        self.model.eval()
        self.device = device

    def __call__(self, messages: list[dict], max_tokens: int = 160) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_embedder_cpu():
    return load_embedder(E5_MODEL, device="cpu")

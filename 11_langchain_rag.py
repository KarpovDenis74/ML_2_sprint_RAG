"""RAG на LangChain: PDF → чанки → e5 → Chroma → LCEL → ответ.

Ручной пайплайн прошлого урока начинался с готового corpus.json.
Здесь источник — трёхстраничное руководство администратора «Вельта».
Шесть компонентов фреймворка повторяют шаги, которые раньше были
функциями: загрузчик, чанкер, эмбеддер, векторная база, ретривер, цепочка.

Обёртка HuggingFaceEmbeddings префиксы e5 не добавляет. Chroma без
явного косинуса считает L2. RetrievalQA подменяет заземляющий промпт
своим английским шаблоном, поэтому цепочка собрана через LCEL.

На ВМ урока текст пишет Qwen3.5-4B через llama.cpp. Здесь сервера нет,
в слот модели встаёт локальная Qwen2.5-1.5B. Поиск от этого не зависит.

Запуск из корня проекта:

    .venv/bin/python 11_langchain_rag.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.generation import edge_order
from utils.langchain_rag import (
    LocalChatModel,
    PypdfPageLoader,
    build_chroma,
    build_e5_embeddings,
    build_rag_chain,
    component_for,
    format_docs,
    requirement_path,
    setting_owner,
)
from utils.query_transform import LOCAL_LLM

PDF = ROOT / "data" / "langchain" / "velta_guide.pdf"
QUESTIONS = [
    "Что означает код ошибки E-52 и что с ним делать?",
    "Сколько лет действует гарантия на устройства и что она не покрывает?",
    "На каком языке запросов работает ревизия панели R3?",
    "Как часто интеграция Гросбух выгружает счета в бухгалтерию?",
    "Можно ли крепить точку доступа Пульсар-7 на улице зимой?",
]
# Страницы в выдаче урока, нумерация PDF с 1. Метаданные хранят номер с 0.
EXPECTED_PAGES = [
    {2, 3},
    {2, 3},
    {1, 2},
    {2, 3},
    {1, 3},
]
E52_PREFIXES = (
    "засорять чат при массовом сбое",
    "при повторе обратитесь в сервис",
    "Вельта. Руководство администратора",
)
E52_PAGES = (1, 1, 0)
E52_DIST = (0.143, 0.207, 0.231)


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def check(condition: bool, label: str) -> None:
    if not condition:
        raise SystemExit(f"проверка не сошлась: {label}")


def pages_of(docs) -> list[int]:
    """Номера страниц как в уроке: в metadata с нуля, на печати с единицы."""
    return sorted({doc.metadata["page"] + 1 for doc in docs})


def main() -> None:
    section("1. Шесть абстракций на девяти ситуациях")
    situations = [
        ("wiki_html", "500 HTML-страниц вики → Document с адресом страницы"),
        ("chunk_paragraphs", "куски по 800 знаков, абзац по возможности целиком"),
        ("e5_prefixes", "векторы e5, passage: у документа и query: у запроса"),
        ("persist_and_filter", "векторы пережить перезапуск и фильтр по отделу"),
        ("keep_page_number", "номер страницы PDF должен доехать до каждого чанка"),
        ("rewrite_before_search", "причесать вопрос моделью и оставить один вызов"),
        ("swap_search_backend", "пять документов, завтра под капотом гибрид"),
        ("cloud_embeddings", "те же векторы, но кодирование уехало в HTTP"),
        ("glue_answer", "найти → промпт → модель → текст одним вызовом"),
    ]
    for key, title in situations:
        print(f"{component_for(key):<16} {title}")
    check(component_for("chunk_paragraphs") == "Text splitter", "чанкинг")
    check(component_for("keep_page_number") == "Text splitter", "метаданные чанка")
    check(component_for("rewrite_before_search") == "Chain", "шаг до поиска")
    check(component_for("cloud_embeddings") == "Embeddings", "смена эмбеддера")
    check(component_for("glue_answer") == "Chain", "склейка ответа")
    print(
        "Загрузчик создаёт Document. Чанкер режет текст и копирует metadata: "
        "если номер страницы пропал на нарезке, база его уже не восстановит. "
        "Смена «локально или по HTTP» — это Embeddings. Порядок шагов и один "
        "внешний вызов — Chain. Retriever прячет только механику поиска."
    )

    section("2. От PDF до девяти чанков")
    loader = PypdfPageLoader(str(PDF))
    docs = loader.load()
    print("Страниц:", len(docs))
    print("Метаданные:", Path(docs[0].metadata["source"]).name, "| стр.", docs[0].metadata["page"])
    check(len(docs) == 3, "три страницы")
    check(docs[0].metadata["page"] == 0, "нумерация с нуля")
    check(all("page" in doc.metadata and "source" in doc.metadata for doc in docs), "metadata страницы")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    print("Чанков:", len(chunks))
    check(len(chunks) == 9, "девять чанков")
    check(all(chunk.metadata.get("page") in {0, 1, 2} for chunk in chunks), "страница чанка")
    check(all(chunk.metadata.get("total_pages") == 3 for chunk in chunks), "чанкер скопировал page")
    print(
        "split_documents принимает и возвращает Document. Номер страницы, "
        "источник и поля PDF лежат в metadata каждого чанка. Режется текст "
        "по абзацам, затем по предложениям. Граница чанка не обязана совпасть "
        "с границей раздела: абзац про E-52 оказывается в хвосте куска про Сигнал-бот."
    )

    section("3. Эмбеддер, косинус и поиск E-52")
    embeddings = build_e5_embeddings()
    check(embeddings.encode_kwargs["prompt"] == "passage: ", "префикс документа")
    check(embeddings.query_encode_kwargs["prompt"] == "query: ", "префикс запроса")
    print(
        f"Устройство эмбеддера: {embeddings.model_kwargs['device']}. "
        "Обёртка молча кодирует текст как есть. Префиксы e5 лежат в "
        "encode_kwargs и query_encode_kwargs, не в векторной базе."
    )
    vectorstore = build_chroma(chunks, embeddings)
    space = (vectorstore._collection.configuration.get("hnsw") or {}).get("space")
    print("Записей в базе:", vectorstore._collection.count(), "| метрика:", space)
    check(vectorstore._collection.count() == 9, "девять записей")
    check(space == "cosine", "косинус")

    hits = vectorstore.similarity_search_with_score("что означает код ошибки E-52", k=3)
    for doc, dist in hits:
        print(f"dist={dist:.3f} | стр. {doc.metadata['page']} | {doc.page_content[:60]!r}")
    for hit, prefix, page, dist in zip(hits, E52_PREFIXES, E52_PAGES, E52_DIST, strict=True):
        doc, score = hit
        check(doc.page_content.startswith(prefix), prefix)
        check(doc.metadata["page"] == page, f"страница {page}")
        check(abs(score - dist) < 0.02, f"dist {score:.3f} ~ {dist}")
    print(
        "Лучший чанк начинается с хвоста раздела про Сигнал-бот: внутри него "
        "лежит абзац про E-52. Третий результат — шапка документа. K=3 "
        "возвращает три фрагмента, даже когда содержательных два."
    )

    page_hits = vectorstore.similarity_search(
        "что означает код ошибки E-52",
        k=3,
        filter={"page": 1},
    )
    print("Только страница с индексом 1:", [doc.metadata["page"] for doc in page_hits])
    check(page_hits and all(doc.metadata["page"] == 1 for doc in page_hits), "фильтр страницы")
    check(any("E-52" in doc.page_content for doc in page_hits), "E-52 на своей странице")
    print(
        "Фильтр — параметр ретривера: search_kwargs={\"filter\": {\"page\": 1}}. "
        "В metadata нумерация с нуля, поэтому страница 1 — это вторая страница PDF. "
        "Диапазон «страницы 2–3» записывается как {\"page\": {\"$gte\": 1}}."
    )

    section("4. Где живёт настройка")
    cards = [
        ("chunks_in_prompt", "сколько чанков попадёт в промпт"),
        ("chunk_overlap", "chunk_overlap=120"),
        ("query_prefix", "префикс query: для e5"),
        ("page_filter", "искать только по второй странице PDF"),
        ("disable_thinking", "отключение режима рассуждения Qwen3.5"),
        ("temperature", "temperature=0.0"),
    ]
    for key, title in cards:
        print(f"{setting_owner(key):<18} {title}")
    check(setting_owner("chunks_in_prompt") == "Retriever", "K")
    check(setting_owner("query_prefix") == "Embeddings", "префикс")
    check(setting_owner("page_filter") == "Retriever", "фильтр")
    check(setting_owner("chunk_overlap") == "Text splitter", "overlap")
    print(
        "K и фильтр по metadata — у ретривера. Префикс модели — у эмбеддера. "
        "Перекрытие — у чанкера. temperature и выключение рассуждений — "
        "у языковой модели, в extra_body ChatOpenAI."
    )

    section("5. LCEL и пять ответов")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    print(
        f"Текст пишет {LOCAL_LLM} на CPU. На ВМ урока это ChatOpenAI к "
        "llama.cpp с Qwen3.5-4B, temperature=0 и enable_thinking=False. "
        "Цепочка та же: ретривер, нумерованный контекст, заземляющий промпт, текст."
    )
    for question, expected in zip(QUESTIONS, EXPECTED_PAGES, strict=True):
        found = retriever.invoke(question)
        got = set(pages_of(found))
        print(f"страницы до генерации: {sorted(got)}  |  {question}")
        check(got == expected, f"страницы «{question}»: {sorted(got)}")

    ranked = [1, 2, 3, 4, 5]
    check(edge_order(ranked) == [1, 3, 5, 4, 2], "края промпта")
    sample = retriever.invoke(QUESTIONS[0])
    numbered = format_docs(sample)
    check(numbered.startswith("[1] "), "нумерация с единицы")
    print(
        "Ретривер отдаёт чанки по убыванию близости. format_docs нумерует "
        "их как есть. Раскладка «сильные по краям» — правка этой функции: "
        f"для пятёрки {ranked} получается {edge_order(ranked)}. "
        "В прогоне ниже порядок поиска сохранён, как в примере урока."
    )

    llm = LocalChatModel(max_tokens=160)
    rag_chain = build_rag_chain(retriever, llm)
    for question in QUESTIONS:
        answer = rag_chain.invoke(question)
        pages = pages_of(retriever.invoke(question))
        print(f"\nВ: {question}\n   страницы: {pages}\n   О: {answer}")
        check(isinstance(answer, str) and answer.strip(), "пустой ответ")

    section("6. Ручной пайплайн и фреймворк")
    print(
        "Считать строки обманчиво. Версия на LangChain длиннее из-за "
        "конфигов: HuggingFaceEmbeddings и параметры модели занимают больше "
        "строк, чем вызов функции. Шагов меньше: контракт Document, копирование "
        "metadata и склейка цепочки уже заданы. Ручная версия начиналась с "
        "готовых чанков JSON и этих шагов не делала."
    )
    print(
        "Спрятано в параметрах: префиксы e5, косинус Chroma, K, фильтр. "
        "На виду остаётся format_docs и текст system prompt. У RetrievalQA "
        "промпт был бы английским шаблоном внутри класса, а сам класс уехал "
        "в пакет langchain-classic."
    )
    print(
        "Фильтр «только страницы 2–3» — одна запись в search_kwargs. "
        "Порядок чанков в промпте — правка format_docs, как раньше была "
        "правка build_messages. Фреймворк первое удешевляет, второе не усложняет."
    )
    print(f"Фильтр по клиенту: {requirement_path('metadata_filter')}")
    print(f"score × свежесть: {requirement_path('custom_score')}")
    check(requirement_path("metadata_filter") == "параметр ретривера", "фильтр клиента")
    check(requirement_path("custom_score") == "свой компонент", "формула ранжирования")
    print(
        "CrossEncoderReranker умеет сортировать по score модели. Формула "
        "со свежестью в его аргументы не помещается: нужен свой компонент "
        "с тем же интерфейсом. Остальной пайплайн при этом остаётся."
    )


if __name__ == "__main__":
    main()
    os._exit(0)

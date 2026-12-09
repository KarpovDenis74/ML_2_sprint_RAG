"""Тот же RAG-контур, собранный компонентами LangChain.

Загрузчик читает PDF постранично в Document. Чанкер копирует metadata
в каждый кусок. Эмбеддер — обёртка над multilingual-e5-base: префиксы
query: и passage: она сама не подставит, их передают в encode_kwargs.
Chroma по умолчанию считает L2, косинус задаётся явно. Цепочка LCEL
склеивает ретривер, заземляющий промпт и модель. Готовая RetrievalQA
этот промпт прячет, поэтому её здесь нет.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_chroma import Chroma
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader

from utils.embeddings import E5_MODEL, E5_PASSAGE_PREFIX, E5_QUERY_PREFIX, pick_device
from utils.generation import SYSTEM

# Шесть абстракций. Ситуации из задания 1: компонент встречается больше одного раза.
COMPONENTS = {
    "wiki_html": "Document loader",
    "chunk_paragraphs": "Text splitter",
    "e5_prefixes": "Embeddings",
    "persist_and_filter": "Vector store",
    "keep_page_number": "Text splitter",
    "rewrite_before_search": "Chain",
    "swap_search_backend": "Retriever",
    "cloud_embeddings": "Embeddings",
    "glue_answer": "Chain",
}

# Кто владеет настройкой. Задание 2.
SETTINGS = {
    "chunks_in_prompt": "Retriever",
    "chunk_overlap": "Text splitter",
    "query_prefix": "Embeddings",
    "page_filter": "Retriever",
    "disable_thinking": "Языковая модель",
    "temperature": "Языковая модель",
}


def component_for(situation: str) -> str:
    """Какая из шести абстракций закрывает ситуацию."""
    return COMPONENTS[situation]


def setting_owner(setting: str) -> str:
    """В каком компоненте живёт настройка."""
    return SETTINGS[setting]


def requirement_path(kind: str) -> str:
    """Готовый параметр или свой класс.

    kind:
    - metadata_filter: клиент в metadata, искать только его документы;
    - custom_score: score кросс-энкодера умножить на свежесть.
    """
    if kind == "metadata_filter":
        return "параметр ретривера"
    if kind == "custom_score":
        return "свой компонент"
    raise ValueError(kind)


def _meta_value(value: Any) -> str | int | float | bool:
    """Chroma принимает в metadata только простые типы.

    pypdf отдаёт TextStringObject и NameObject. Строковый подкласс
    приводим к str, остальное — тоже к строке.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, str):
        return str(value)
    return str(value)


class PypdfPageLoader(BaseLoader):
    """Тонкий адаптер pypdf к BaseLoader: одна страница — один Document.

    .load() унаследован: он собирает lazy_load() в список.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path

    def lazy_load(self) -> Iterator[Document]:
        reader = PdfReader(self.file_path)
        file_metadata = {
            str(key).removeprefix("/").lower(): _meta_value(value)
            for key, value in (reader.metadata or {}).items()
        }
        total = len(reader.pages)
        for page_number, page in enumerate(reader.pages):
            yield Document(
                page_content=page.extract_text() or "",
                metadata={
                    **file_metadata,
                    "source": self.file_path,
                    "page": page_number,
                    "total_pages": total,
                },
            )


def build_e5_embeddings(device: str | None = None) -> HuggingFaceEmbeddings:
    """multilingual-e5-base. Префиксы заданы явно: обёртка их не знает."""
    return HuggingFaceEmbeddings(
        model_name=E5_MODEL,
        model_kwargs={"device": device or pick_device()},
        encode_kwargs={"normalize_embeddings": True, "prompt": E5_PASSAGE_PREFIX},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": E5_QUERY_PREFIX},
    )


def build_chroma(chunks: list[Document], embeddings: Embeddings) -> Chroma:
    """Коллекция с косинусом.

    Урок передаёт collection_metadata={\"hnsw:space\": \"cosine\"}.
    chromadb 1.5 читает метрику из collection_configuration. Оба поля
    задают одно и то же, иначе поиск молча уйдёт в L2.
    """
    return Chroma.from_documents(
        chunks,
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def format_docs(docs: list[Document]) -> str:
    """Нумерованный контекст. Порядок — как вернул ретривер, лучший первым."""
    return "\n".join(f"[{number}] {doc.page_content}" for number, doc in enumerate(docs, 1))


def grounded_prompt() -> ChatPromptTemplate:
    """Тот же system prompt, что в ручном rag_answer()."""
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM),
            ("human", "Фрагменты базы знаний:\n{context}\n\nВопрос: {question}"),
        ]
    )


def build_rag_chain(retriever, llm):
    """Развилка «контекст + вопрос» → промпт → модель → текст."""
    prompt = grounded_prompt()
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


class LocalChatModel(BaseChatModel):
    """Слот ChatOpenAI, когда llama.cpp на :8080 не поднят.

    На ВМ урока сюда встаёт ChatOpenAI(base_url=http://localhost:8080/v1,
    temperature=0, extra_body с enable_thinking=False). Здесь тот же
    интерфейс сообщений закрывает локальная Qwen2.5-1.5B, жадно.
    """

    max_tokens: int = 160

    @property
    def _llm_type(self) -> str:
        return "local-qwen2.5-1.5b"

    def _generator(self):
        generator = getattr(self, "_local_generator", None)
        if generator is None:
            from utils.query_transform import LocalGenerator

            generator = LocalGenerator(device="cpu")
            object.__setattr__(self, "_local_generator", generator)
        return generator

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        roles = {"system": "system", "human": "user", "ai": "assistant"}
        payload = [
            {"role": roles.get(message.type, "user"), "content": _message_text(message)}
            for message in messages
        ]
        text = self._generator()(payload, max_tokens=kwargs.get("max_tokens", self.max_tokens))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            parts.append(str(block.get("text", "")))
    return "".join(parts)

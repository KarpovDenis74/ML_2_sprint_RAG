"""Те же стратегии чанкинга в библиотеках урока.

Свои функции в ``chunking`` нужны, чтобы видеть окно, overlap и бюджет
предложений. В проекте берут готовый класс: параметры те же, а разбор
сокращений и иерархии разделителей уже написан.

Имена в библиотеках разные, устройство одно. chonkie говорит Chunker,
LangChain — TextSplitter, LlamaIndex — NodeParser. LlamaIndex сюда
не подключён: это весь RAG-фреймворк, а стратегии у него те же четыре.
Их имеет смысл брать, когда на LlamaIndex собран остальной пайплайн.

Все адаптеры возвращают список строк, чтобы метрики из ``chunking``
считались одинаково. Тяжёлые пакеты импортируются внутри функции.
"""

from __future__ import annotations

from utils.chunking import DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP, get_encoder


def _texts(chunks) -> list[str]:
    texts: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, str):
            texts.append(chunk)
        else:
            texts.append(str(chunk.text))
    return texts


def chonkie_fixed_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Fixed-size через ``TokenChunker``.

    Токенайзер — тот же объект tiktoken ``cl100k_base``, что и у своей
    нарезки. Строка ``\"cl100k_base\"`` у chonkie ушла бы в Hugging Face
    за словарём Xenova и для этого сравнения не нужна.
    """
    from chonkie import TokenChunker

    chunker = TokenChunker(
        tokenizer=get_encoder(),
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    return _texts(chunker.chunk(text))


def chonkie_sentence_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
) -> list[str]:
    """Sentence-based через ``SentenceChunker``.

    Границы ищет по разделителям ``. ``, ``! ``, ``? `` и переводу строки,
    а не через razdel. Сокращения вроде «т. д.» для такого списка —
    обычная точка. ``min_characters_per_sentence=1``, чтобы короткое
    «Уважаемые пользователи!» не выкинулось фильтром библиотеки.
    """
    from chonkie import SentenceChunker

    chunker = SentenceChunker(
        tokenizer=get_encoder(),
        chunk_size=chunk_size,
        chunk_overlap=0,
        min_sentences_per_chunk=1,
        min_characters_per_sentence=1,
        delim=[". ", "! ", "? ", "\n"],
        include_delim="prev",
    )
    return _texts(chunker.chunk(text))


def chonkie_recursive_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
) -> list[str]:
    """Recursive через ``RecursiveChunker`` и его уровни разделителей.

    Сначала пустые строки и переводы строк, затем точка, восклицательный
    и вопросительный знак, затем знаки помельче, затем пробел.
    Бюджет снова в токенах cl100k_base.
    """
    from chonkie import RecursiveChunker

    chunker = RecursiveChunker(tokenizer=get_encoder(), chunk_size=chunk_size)
    return _texts(chunker.chunk(text))


def chonkie_semantic_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
) -> list[str]:
    """Semantic через ``SemanticChunker`` и модель ``potion-base-32M``.

    Сначала каждый фрагмент между точками становится вектором, потом
    граница ставится там, где соседние окна расходятся по смыслу.
    Это и есть плата стратегии: эмбеддинги считаются до индексации.
    Первый вызов скачивает модель. Токены здесь — токены модели
    эмбеддинга, не cl100k_base, поэтому размер чанка с остальными
    стратегиями совпадает только по порядку величины.
    """
    from chonkie import SemanticChunker

    chunker = SemanticChunker(
        chunk_size=chunk_size,
        min_sentences_per_chunk=1,
        min_characters_per_sentence=1,
    )
    return _texts(chunker.chunk(text))


def langchain_fixed_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Fixed-size через ``TokenTextSplitter`` LangChain.

    Тот же tiktoken и те же ``chunk_size`` / ``chunk_overlap``.
    Это базовый сплиттер, если проект уже живёт на LangChain
    и структура текста не важна.
    """
    from langchain_text_splitters import TokenTextSplitter

    splitter = TokenTextSplitter(
        encoding_name="cl100k_base",
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    return splitter.split_text(text)


def langchain_recursive_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """Recursive через ``RecursiveCharacterTextSplitter``.

    Самый частый recursive-чанкер в индустриальных пайплайнах.
    ``from_tiktoken_encoder`` переводит бюджет в токены cl100k_base.
    Разделители по умолчанию: пустая строка, перевод строки, пробел,
    затем разрез по символам. Overlap библиотека умеет сама,
    в отличие от учебного recursive без перекрытия.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size,
        chunk_overlap=overlap,
    )
    return splitter.split_text(text)


def rust_recursive_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
) -> list[str]:
    """Recursive на Rust, пакет ``semantic-text-splitter``.

    Несмотря на имя, это не semantic-чанкинг: границ по смене темы нет.
    Режется иерархия текстовых единиц, бюджет — токены модели
    ``gpt-3.5-turbo``, а это тот же cl100k_base. Overlap у этого
    сплиттера нет: соседние чанки стыкуются вплотную. Его берут,
    когда корпус большой и важна скорость прохода.
    """
    from semantic_text_splitter import TextSplitter

    splitter = TextSplitter.from_tiktoken_model("gpt-3.5-turbo", chunk_size)
    return list(splitter.chunks(text))

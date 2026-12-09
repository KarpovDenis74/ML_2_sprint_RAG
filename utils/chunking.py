"""Нарезка очищенного текста на чанки — единицы поиска RAG.

Эмбеддер принимает ограниченное окно (часто 512 токенов, у новых
моделей больше, но предел всегда есть). Всё, что за окном, в вектор
не попадает. Даже если документ влез целиком, один вектор усредняет
все темы сразу и на узкий запрос отзывается слабо.

Обратная крайность — чанк из одного короткого предложения: поиск
может его найти, но в нём нет ни предмета, ни условия. Размер
подбирают под корпус и проверяют распределением длин и целостностью
границ, а не берут «как в туториале».

Здесь три стратегии, которые можно прочитать целиком:

* fixed-size — окно фиксированной ширины и сдвиг на ``chunk_size - overlap``;
* sentence-based — в чанк набираются целые предложения, пока есть бюджет;
* recursive — сначала абзацы, потом предложения, потом слова,
  и только затем слепое окно токенов.

Готовые классы библиотек живут в ``chunking_libs`` и вызывают эти же
метрики, чтобы сравнение шло по одной линейке.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import tiktoken
from razdel import sentenize

# Тот же словарь токенов, что в первом спринте и в практических заданиях.
ENCODING_NAME = "cl100k_base"
DEFAULT_CHUNK_TOKENS = 512
DEFAULT_OVERLAP = 50
# Чанк короче этого порога — сигнал посмотреть внутрь, не приговор.
# Уведомление в несколько строк само короче порога, и это нормально.
MIN_TOKENS = 100

_SENTENCE_ENDINGS = (".", "!", "?", "…")

_ENCODER: tiktoken.Encoding | None = None


def get_encoder() -> tiktoken.Encoding:
    """Кодировка cl100k_base. Объект один на процесс: его сборка не бесплатна."""
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = tiktoken.get_encoding(ENCODING_NAME)
    return _ENCODER


def count_tokens(text: str) -> int:
    """Длина текста в токенах cl100k_base."""
    if not text:
        return 0
    return len(get_encoder().encode(text))


def fixed_size_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_TOKENS,
    overlap: int = DEFAULT_OVERLAP,
    snap_to_whitespace: bool = False,
) -> list[str]:
    """Режет текст окном из ``chunk_size`` токенов.

    Следующее окно начинается на ``overlap`` токенов раньше конца
    предыдущего: сдвиг равен ``chunk_size - overlap``. Факт, попавший
    на стык, целиком лежит хотя бы в одном из соседей. Типичный overlap
    — 10–20 % ширины окна. Для 512 и 50 это около 10 % лишних токенов
    в индексе.

    Граница всё равно слепая: она проходит там, где кончился счётчик,
    и может разрезать слово. ``snap_to_whitespace=True`` отступает
    к ближайшему пробелу или знаку препинания. Слова остаются целыми,
    размер чанка начинает плавать. Отступ до конца предложения — это
    уже sentence-based.

    Args:
        text: Очищенный документ.
        chunk_size: Ширина окна в токенах.
        overlap: Сколько токенов конца чанка повторить в начале следующего.
        snap_to_whitespace: Не оставлять границу посреди слова.

    Returns:
        Тексты чанков в порядке документа. Пустой вход даёт пустой список.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size должен быть положительным")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap должен быть меньше chunk_size, иначе окно не двигается")

    tokens = get_encoder().encode(text)
    if not tokens:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        if snap_to_whitespace and end < len(tokens):
            end = _snap_token_end(tokens, start, end)
        chunks.append(get_encoder().decode(tokens[start:end]))
        if end >= len(tokens):
            break
        next_start = (end - overlap) if snap_to_whitespace else (start + step)
        # Отступ до пробела не должен оставить начало окна на месте.
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return chunks


def _snap_token_end(tokens: list[int], start: int, end: int) -> int:
    """Сдвигает конец окна к пробелу или завершающему знаку.

    Идёт от исходного конца назад по одному токену. Если во всём окне
    нет шва, оставляет исходный конец: резать всё равно нужно.
    """
    encoder = get_encoder()
    limit = start + 1
    while end > limit:
        piece = encoder.decode(tokens[start:end])
        if not piece:
            end -= 1
            continue
        if piece[-1].isspace() or piece.endswith(_SENTENCE_ENDINGS + (",", ";", ":", "—")):
            return end
        end -= 1
    return end


def sentence_chunks(text: str, max_tokens: int = DEFAULT_CHUNK_TOKENS) -> list[str]:
    """Набирает в чанк целые предложения, пока они помещаются в бюджет.

    Граница проходит только между предложениями. Первое, которое уже
    не влезает, открывает следующий чанк. Предложения режет razdel:
    точка в «т. д.», «и. о.» и в десятичной дроби для него не конец фразы.
    Наивный split по точке такие места рвёт.

    Размер чанков из-за этого плавает. Одно предложение длиннее бюджета
    остаётся одним чанком: стратегия не режет фразу посередине, и такой
    переросток виден в распределении длин.

    Args:
        text: Очищенный документ.
        max_tokens: Верхняя граница чанка в токенах.

    Returns:
        Тексты чанков. Предложения внутри чанка склеены пробелом,
        как в практическом задании урока.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens должен быть положительным")
    sentences = [item.text for item in sentenize(text)]
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        sent_tokens = count_tokens(sentence)
        if current and current_tokens + sent_tokens > max_tokens:
            chunks.append(" ".join(current))
            current = []
            current_tokens = 0
        current.append(sentence)
        current_tokens += sent_tokens
    if current:
        chunks.append(" ".join(current))
    return chunks


def recursive_chunks(text: str, max_tokens: int = DEFAULT_CHUNK_TOKENS) -> list[str]:
    """Режет по иерархии швов: абзацы, предложения, слова, токены.

    Кусок, который помещается в бюджет, не дробится. Слишком большой
    абзац режется по предложениям razdel, слишком большое предложение —
    по словам. Слепое окно токенов включается, только когда более
    крупного шва не осталось. На тексте без абзацев, точек и пробелов
    стратегия совпадает с fixed-size без overlap: уважать нечего.

    Args:
        text: Очищенный документ. Абзацы разделены пустой строкой.
        max_tokens: Верхняя граница чанка в токенах.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens должен быть положительным")
    return _split_level(text.strip(), max_tokens, level=0)


def _split_level(text: str, max_tokens: int, level: int) -> list[str]:
    if not text:
        return []
    if count_tokens(text) <= max_tokens:
        return [text]
    if level == 0:
        parts = [part.strip() for part in text.split("\n\n") if part.strip()]
        if len(parts) <= 1:
            return _split_level(text, max_tokens, level=1)
        return _merge_parts(parts, "\n\n", max_tokens, next_level=1)
    if level == 1:
        parts = [item.text.strip() for item in sentenize(text) if item.text.strip()]
        if len(parts) <= 1:
            return _split_level(text, max_tokens, level=2)
        return _merge_parts(parts, " ", max_tokens, next_level=2)
    if level == 2:
        parts = text.split()
        if len(parts) <= 1:
            return fixed_size_chunks(text, chunk_size=max_tokens, overlap=0)
        return _merge_parts(parts, " ", max_tokens, next_level=3)
    return fixed_size_chunks(text, chunk_size=max_tokens, overlap=0)


def _merge_parts(parts: list[str], separator: str, max_tokens: int, next_level: int) -> list[str]:
    """Склеивает соседние куски, пока сумма не выйдет за бюджет.

    Кусок, который сам больше бюджета, уходит на следующий, более мелкий
    уровень и в текущую пачку не попадает.
    """
    chunks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            chunks.append(separator.join(current))
            current.clear()

    for part in parts:
        if count_tokens(part) > max_tokens:
            flush()
            chunks.extend(_split_level(part, max_tokens, next_level))
            continue
        candidate = separator.join([*current, part]) if current else part
        if current and count_tokens(candidate) > max_tokens:
            flush()
        current.append(part)
    flush()
    return chunks


def is_truncated(chunk: str) -> bool:
    """Чанк оборван, если после сжатия пробелов он не кончается на . ! ? …

    Эвристика из урока, не разбор предложения. Кавычка после точки
    («конца.») тоже выглядит как обрыв, хотя фраза целая. Короткий
    законченный документ, который кончается точкой, эвристика не метит.
    """
    return not chunk.rstrip().endswith(_SENTENCE_ENDINGS)


def ends_mid_word(chunk: str) -> bool:
    """Граница прошла посреди слова.

    Хвостовой пробел значит, что разрез встал после целого слова:
    его снимать перед проверкой нельзя, иначе целый чанк
    «…этажа » выглядит как обрыв на букве.
    """
    if not chunk or chunk[-1].isspace():
        return False
    return chunk[-1].isalnum()


@dataclass(frozen=True)
class SplitStats:
    """Сводка разбивки: длины, коротыши и оборванные чанки."""

    sizes: tuple[int, ...]
    short: int
    truncated: int
    mid_word: int
    min_tokens: int

    @property
    def count(self) -> int:
        return len(self.sizes)

    @property
    def minimum(self) -> int:
        return min(self.sizes) if self.sizes else 0

    @property
    def maximum(self) -> int:
        return max(self.sizes) if self.sizes else 0

    @property
    def median(self) -> float:
        if not self.sizes:
            return 0.0
        return float(statistics.median(self.sizes))

    @property
    def mean(self) -> float:
        if not self.sizes:
            return 0.0
        return sum(self.sizes) / len(self.sizes)


def evaluate_chunks(chunks: list[str], min_tokens: int = MIN_TOKENS) -> SplitStats:
    """Считает распределение длин, число коротких и оборванных чанков.

    Короткий чанк — сигнал открыть текст. Это может быть хвост нарезки,
    а может быть документ, который сам короче порога. Метрика только
    показывает, куда смотреть.
    """
    sizes = tuple(count_tokens(chunk) for chunk in chunks)
    short = sum(size < min_tokens for size in sizes)
    truncated = sum(is_truncated(chunk) for chunk in chunks)
    mid_word = sum(ends_mid_word(chunk) for chunk in chunks)
    return SplitStats(
        sizes=sizes,
        short=short,
        truncated=truncated,
        mid_word=mid_word,
        min_tokens=min_tokens,
    )


def chunk_documents(documents: list[str], chunker) -> list[str]:
    """Нарезает каждый документ отдельно и склеивает списки чанков.

    Короткое уведомление не прилипает к хвосту длинного отчёта.
    Так же устроен прогон корпуса в практическом задании.
    """
    chunks: list[str] = []
    for document in documents:
        chunks.extend(chunker(document))
    return chunks


def index_overhead(source_tokens: int, chunk_tokens: int) -> float:
    """Насколько сумма токенов чанков больше исходного текста.

    Перекрытие кладёт одни и те же токены в два чанка. Для overlap 50
    при окне 512 рост индекса около 10 %. Ноль, если перекрытия нет
    и нарезка не добавляет пробелов на склейке предложений.
    """
    if source_tokens <= 0:
        return 0.0
    return (chunk_tokens - source_tokens) / source_tokens


def choose_strategy(
    *,
    has_markup: bool,
    predictable_size: bool,
    must_keep_sentences: bool,
    topics_shift_without_markup: bool,
) -> str:
    """Черновик стратегии по процедуре урока. Потом её проверяют метриками.

    Смысловые сдвиги без разметки и дорогой промах — повод смотреть
    в semantic, и только если более дешёвая нарезка уже не справляется.
    Явные главы, разделы, пункты — recursive. Нужна одинаковая длина
    на потоке без швов — fixed-size. Нельзя рвать законченную фразу,
    а размер может плавать — sentence-based.

    Returns:
        Одно из ``fixed-size``, ``sentence-based``, ``recursive``, ``semantic``.
    """
    if topics_shift_without_markup:
        return "semantic"
    if has_markup:
        return "recursive"
    if predictable_size and not must_keep_sentences:
        return "fixed-size"
    if must_keep_sentences:
        return "sentence-based"
    if predictable_size:
        return "fixed-size"
    return "recursive"

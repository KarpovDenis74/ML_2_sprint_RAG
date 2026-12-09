"""Дешёвые эвристики качества уже очищенного документа.

Метрики не чинят текст. Они отвечают на один вопрос: документ оставить
в индексе, отправить на повторное извлечение или выбросить.

Восстанавливают то, где содержание, скорее всего, есть, а извлечение
сломалось: пустой текстовый слой скана, высокая доля мусора после OCR,
символ замены ``�``. Фильтруют то, где восстанавливать нечего: страница
из одних разделителей, обрывок короче осмысленного фрагмента.

Пороги ниже — стартовые ориентиры урока для смешанного корпуса,
не универсальная константа. На юридическом корпусе тот же процент
мусора может быть уже недопустимым, на форуме — обычным шумом.
Их проверяют по распределению метрик и по выборке хвоста глазами.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Короче этого после очистки документ не несёт отдельного смысла.
MIN_LENGTH = 30
# Доля символов вне букв, цифр, пробелов и базовой пунктуации.
JUNK_THRESHOLD = 0.15
# Даже небольшая доля U+FFFD значит, что декодирование уже сломалось.
REPLACEMENT_THRESHOLD = 0.01
# Для русского текста обычная средняя длина слова примерно 5–8.
# Ниже 3 текст рассыпался, выше 15 слова слиплись.
WORD_LENGTH_MIN = 3.0
WORD_LENGTH_MAX = 15.0

# Всё, что не буква/цифра (``\w``), не пробел и не базовая пунктуация.
# Дефис и тире стоят в конце класса, чтобы ``-`` был литералом.
_DEFAULT_ALLOWED = ".,!?;:()«»—-"
_JUNK = re.compile(rf"[^\w\s{_DEFAULT_ALLOWED}]")
_WORD = re.compile(r"\w+")
REPLACEMENT_CHAR = "\ufffd"

VERDICT_EMPTY = "ВОССТАНОВИТЬ — текст не извлёкся, вероятно скан → OCR"
VERDICT_SHORT = "ФИЛЬТРОВАТЬ — содержимого нет, восстанавливать нечего"
VERDICT_OK = "ОК — оставить в корпусе"


@dataclass(frozen=True)
class TextMetrics:
    """Срез одного документа после очистки."""

    length: int
    junk_ratio: float
    replacement_ratio: float
    mean_word_length: float

    def junk_verdict(self) -> str:
        return f"ВОССТАНОВИТЬ — мусора {self.junk_ratio:.0%}, переизвлечь парсером"


def junk_ratio(text: str, allowed: str = _DEFAULT_ALLOWED) -> float:
    """Доля мусорных символов.

    Буквы, цифры, пробелы и обычная пунктуация считаются текстом.
    ``�``, ``@``, ``#``, решётки OCR и декоративные маркеры — мусор.
    Высокая доля — признак битого OCR или нераспознанной кодировки.
    Пустая строка даёт 0: отсутствие текста разбирает проверка длины,
    а не эта доля.

    ``allowed`` расширяют под корпус. Вертикальная черта таблицы Markdown
    по этому шаблону — мусор, хотя для таблицы это разметка. Урок прямо
    говорит: легитимная таблица с большим числом ``|`` делает жёсткий
    порог ложным. Для такого корпуса черту добавляют в ``allowed``.
    """
    if not text:
        return 0.0
    pattern = _JUNK if allowed == _DEFAULT_ALLOWED else re.compile(rf"[^\w\s{re.escape(allowed)}]")
    return len(pattern.findall(text)) / len(text)


def replacement_ratio(text: str) -> float:
    """Доля символа замены U+FFFD.

    ``�`` появляется там, где байты не легли в выбранную кодировку
    или OCR не смог прочитать знак. Доля выше порога — сигнал
    переизвлечь документ, а не выбросить его.
    """
    if not text:
        return 0.0
    return text.count(REPLACEMENT_CHAR) / len(text)


def mean_word_length(text: str) -> float:
    """Средняя длина слова в символах.

    Слишком короткие слова — текст рассыпался на обрывки.
    Слишком длинные — соседние слова слиплись, типичный след
    кривой вёрстки или склейки колонок без пробела.
    """
    words = _WORD.findall(text)
    if not words:
        return 0.0
    return sum(len(word) for word in words) / len(words)


def measure(text: str) -> TextMetrics:
    """Считает четыре метрики урока по одной строке.

    Язык документа (langdetect, fast-langdetect, lingua) в этот набор
    не входит: для него нужна отдельная модель. На русскоязычном корпусе
    чужой язык — ещё один повод посмотреть документ глазами.
    """
    stripped = text.strip()
    return TextMetrics(
        length=len(stripped),
        junk_ratio=junk_ratio(text),
        replacement_ratio=replacement_ratio(text),
        mean_word_length=mean_word_length(stripped),
    )


def decide(
    text: str,
    min_length: int = MIN_LENGTH,
    junk_threshold: float = JUNK_THRESHOLD,
) -> str:
    """Решает судьбу документа: оставить, переизвлечь или выбросить.

    Порядок проверок совпадает с ценностью документа:

    * после ``strip`` ничего не осталось — текстовый слой, скорее всего,
      пуст (скан без OCR), содержание ещё можно достать;
    * текст короче ``min_length`` — это разделитель или обрывок,
      переизвлекать нечего;
    * доля мусора выше порога — текст связный и, значит, ценный,
      но парсинг сломан, его извлекают заново;
    * иначе документ остаётся в корпусе.

    Порог мусора сравнивается строго больше: ровно 15% ещё проходит.
    """
    stripped = text.strip()
    if len(stripped) == 0:
        return VERDICT_EMPTY
    if len(stripped) < min_length:
        return VERDICT_SHORT
    metrics = measure(text)
    if metrics.junk_ratio > junk_threshold:
        return metrics.junk_verdict()
    return VERDICT_OK


def suspicious_reasons(
    text: str,
    min_length: int = MIN_LENGTH,
    junk_threshold: float = JUNK_THRESHOLD,
    replacement_threshold: float = REPLACEMENT_THRESHOLD,
    word_length_min: float = WORD_LENGTH_MIN,
    word_length_max: float = WORD_LENGTH_MAX,
) -> list[str]:
    """Собирает сработавшие эвристики, не подменяя ими вердикт.

    Вердикт в ``decide`` использует длину и долю мусора — этого хватает
    на учебном корпусе. Доля ``�`` и средняя длина слова остаются
    отдельным сигналом: их смотрят, когда порог мусора документ ещё
    не пересёк, а текст уже выглядит сломанным.
    """
    metrics = measure(text)
    reasons: list[str] = []
    if metrics.length == 0:
        reasons.append("после очистки текст пустой")
    elif metrics.length < min_length:
        reasons.append(f"длина {metrics.length} < {min_length}")
    if metrics.replacement_ratio > replacement_threshold:
        reasons.append(f"доля � {metrics.replacement_ratio:.0%} > {replacement_threshold:.0%}")
    if metrics.length >= min_length and metrics.junk_ratio > junk_threshold:
        reasons.append(f"доля мусора {metrics.junk_ratio:.0%} > {junk_threshold:.0%}")
    if metrics.length >= min_length and metrics.mean_word_length:
        if metrics.mean_word_length < word_length_min:
            reasons.append(f"средняя длина слова {metrics.mean_word_length:.1f} < {word_length_min:.0f}")
        elif metrics.mean_word_length > word_length_max:
            reasons.append(f"средняя длина слова {metrics.mean_word_length:.1f} > {word_length_max:.0f}")
    return reasons

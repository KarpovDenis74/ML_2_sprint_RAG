"""Сборка шагов урока: загрузка, фильтрация, нормализация.

Порядок один для всех форматов. Сначала из формата достают текст,
потом снимают обвязку, и только затем выравнивают юникод и пробелы.
Нормализация до фильтрации склеивает мусор с текстом в одну строку,
и колонтитул уже не выделить отдельной строкой.
"""

from __future__ import annotations

from utils.extract import decode_bytes, html_trafilatura
from utils.filter import drop_running_lines, strip_html_boilerplate
from utils.normalize import normalize_text


def load_pdf(pages: list[str]) -> str:
    """PDF, уже разрезанный парсером по страницам.

    Частотный фильтр видит повтор шапки и номера. Нормализация
    склеивает перенос слова и схлопывает пробелы.
    """
    return normalize_text(drop_running_lines(pages))


def load_html(raw: str, parser: str = "html.parser") -> str:
    """HTML статьи: структурный фильтр, затем та же нормализация."""
    return normalize_text(strip_html_boilerplate(raw, parser=parser))


def load_html_trafilatura(raw: str) -> str:
    """HTML через trafilatura и ту же нормализацию.

    Обвязку здесь снимает библиотека, а не список тегов. Пустой ответ
    библиотеки остаётся пустой строкой и дальше попадает в оценку корпуса.
    """
    extracted = html_trafilatura(raw)
    return normalize_text(extracted or "")


def load_txt(raw: bytes, encoding: str | None = "cp1251") -> str:
    """TXT из байтов.

    ``cp1251`` — кодировка учебной выгрузки, её указывают явно.
    ``encoding=None`` включает charset-normalizer. Нормализация
    после декодирования снимает неразрывные пробелы и лишние цепочки.
    """
    text, _chosen = decode_bytes(raw, encoding)
    return normalize_text(text)

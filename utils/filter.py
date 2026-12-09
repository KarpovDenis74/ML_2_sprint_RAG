"""Фильтрация: из уже извлечённого текста убирается всё, что не контент.

Парсер достаёт и полезный текст, и мусор. Колонтитулы PDF, меню,
cookie-баннер, ``<script>`` и ``<footer>`` в индексе повторяются
из документа в документ и перетягивают эмбеддинг на себя.

Два приёма из урока:

* частотный — строка, которая встречается на страницах снова и снова,
  считается колонтитулом; текст колонтитула заранее неизвестен;
* структурный — у HTML удаляются узлы по тегам и селекторам,
  пока дерево ещё целое.
"""

from __future__ import annotations

import re
from collections import Counter

# Сколько раз строка должна встретиться, чтобы считаться обвязкой.
# В учебном отчёте две страницы, порог 2 снимает строку с обеих.
DEFAULT_MIN_REPEATS = 2

# Узлы урока: код, стили, меню, подвал. header и aside снимаются тем же
# decompose(), когда они есть в вёрстке; в учебном HTML их нет.
_HTML_DROP_TAGS = ("script", "style", "nav", "footer")


def running_line_key(line: str) -> str:
    """Ключ строки для частотного фильтра.

    Цифры заменяются на ``#``. «Страница 1 из 2» и «Страница 2 из 2»
    получают один ключ и учитываются как повтор, хотя номера разные.
    Неразрывный пробел приводится к обычному: PyMuPDF ставит ``\\xa0``
    между словами, и без этого шапка не совпала бы с такой же шапкой
    из другого парсера.
    """
    line = line.replace("\N{NO-BREAK SPACE}", " ")
    line = re.sub(r"\s+", " ", line.strip())
    return re.sub(r"\d+", "#", line)


def drop_running_lines(pages: list[str], min_repeats: int = DEFAULT_MIN_REPEATS) -> str:
    """Убирает колонтитулы и номера страниц частотным методом.

    На каждой странице ключ учитывается один раз, даже если на листе
    несколько разных строк схлопнулись в него. Если ключ набрался
    ``min_repeats`` страниц, такие строки выбрасываются отовсюду.
    Оставшиеся строки склеиваются переводами строк: дефенизация
    в нормализации ищет как раз ``\\n`` между обрывками слова.

    Абзац, который честно повторён на стольких же страницах, уйдёт вместе
    с колонтитулом. Порог и выборка глазами — часть настройки под корпус.

    Args:
        pages: Текст каждой страницы отдельно, как его отдал парсер.
        min_repeats: Минимум страниц, на которых строка считается обвязкой.

    Returns:
        Текст документа без повторяющихся строк.
    """
    if min_repeats < 2:
        raise ValueError("min_repeats должен быть не меньше 2: одиночная строка ещё не колонтитул")

    # Ключ считается один раз на страницу. Иначе «30 дней» и «90 дней»
    # в таблице одной страницы получат общий ключ «# дней» и спишутся
    # как колонтитул, хотя на других страницах этой строки нет.
    counts: Counter[str] = Counter()
    for page in pages:
        page_keys = {running_line_key(line) for line in page.splitlines()}
        counts.update(page_keys)
    boilerplate = {key for key, count in counts.items() if count >= min_repeats}

    cleaned: list[str] = []
    for page in pages:
        kept = [line for line in page.splitlines() if running_line_key(line) not in boilerplate]
        cleaned.append("\n".join(kept))
    return "\n".join(cleaned)


def html_to_text(raw: str, parser: str = "html.parser") -> str:
    """Достаёт видимый текст HTML вместе с меню, баннером и футером.

    Так выглядит парсинг без фильтра узлов. В BeautifulSoup 4.14
    ``get_text`` не печатает содержимое ``script`` и ``style``, но сами
    узлы в дереве остаются: их текст забирает ``html_embedded_code``.
    Меню и баннер в строку статьи попадают. Разделитель — пробел,
    чтобы соседние блоки не склеивались в одно слово.
    """
    soup = _soup(raw, parser)
    return soup.get_text(" ")


def strip_html_boilerplate(raw: str, parser: str = "html.parser") -> str:
    """Структурный фильтр HTML: выкидывает узлы, которые не являются статьёй.

    Пока документ — дерево, узел удаляется целиком, вместе с вложенным
    текстом. ``<script>`` и ``<style>`` не попадают в индекс как код.
    ``nav`` и ``footer`` — меню и подвал. Блок с классом ``cookie`` —
    баннер согласия. ``header`` и ``aside`` снимаются тем же вызовом,
    если добавить их в список тегов.

    ``html.parser`` входит в стандартную библиотеку. ``lxml`` — тот же
    обход дерева, только быстрее и устойчивее на кривой разметке;
    решение, что удалять, принимает этот список тегов, а не бэкенд.

    Args:
        raw: Исходный HTML.
        parser: Имя парсера BeautifulSoup: ``html.parser`` или ``lxml``.
    """
    soup = _soup(raw, parser)
    for tag in soup(_HTML_DROP_TAGS):
        tag.decompose()
    for node in soup.select(".cookie"):
        node.decompose()
    return soup.get_text(" ")


def html_embedded_code(raw: str, parser: str = "html.parser") -> str:
    """Текст ``<script>`` и ``<style>``, который ещё лежит в дереве.

    ``get_text`` в BeautifulSoup 4.14 этот код в строку статьи не кладёт,
    но узлы живы: ``tag.string`` по-прежнему содержит JS и CSS. Другой
    обход дерева или более старый разбор заберёт их в индекс.
    ``decompose()`` в структурном фильтре удаляет узел целиком.
    """
    soup = _soup(raw, parser)
    parts = [tag.get_text(" ").strip() for tag in soup(["script", "style"])]
    return "\n".join(part for part in parts if part)


def _soup(raw: str, parser: str):
    from bs4 import BeautifulSoup

    return BeautifulSoup(raw, parser)

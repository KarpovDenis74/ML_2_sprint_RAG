"""Извлечение текста инструментами урока.

Универсального парсера нет: инструмент выбирают под документ.
Эти функции только достают текст (и таблицы) из файла. Очистку
колонтитулов, HTML-обвязки и нормализацию делают ``filter`` и
``normalize`` — одним и тем же кодом для всех парсеров, чтобы
сравнение шло по извлечению, а не по разной постобработке.

Что чем закрывает урок:

* PyMuPDF (``fitz``) — быстрый текст, картинки и координаты слов
  цифрового PDF;
* pymupdf4llm — тот же движок, сразу Markdown с заголовками и таблицами,
  рабочий вариант по умолчанию для RAG;
* pdfplumber — текст и таблицы с привязкой к координатам, когда
  важна сетка страницы;
* BeautifulSoup — дерево HTML и точечное удаление узлов;
* trafilatura — сама отделяет основной текст страницы от меню и футера;
* charset-normalizer — кодировка байтов, когда она не указана;
* ftfy — уже испорченная строка, если это UTF-8, прочитанный
  однобайтной кодировкой (``РџСЂРёРІРµС‚``). Обратный случай, CP1251,
  прочитанный как Latin-1 (``Ïðèâåò``), ftfy 6.3 не трогает:
  последовательность похожа на обычный латинский текст. Его
  разворачивают точным ``encode``/``decode``, когда обе кодировки известны.

Docling и marker подключают, когда эти парсеры теряют сложную вёрстку
или когда PDF — скан и нужен OCR. Прогонять OCR по цифровому PDF,
у которого текстовый слой уже есть, вредно: распознавание добавит
ошибки на ровном месте. unstructured и markitdown имеют смысл на смеси
десятков форматов, где один интерфейс важнее тонкой настройки.
Чанкеры chonkie относятся к нарезке, это следующий шаг после очистки.
"""

from __future__ import annotations

from pathlib import Path

WordBox = tuple[float, float, float, float, str]


def pdf_pages_pymupdf(path: str | Path) -> list[str]:
    """Текст каждой страницы через PyMuPDF в порядке блоков.

    ``get_text()`` читает текстовый слой born-digital PDF. На скане
    без слоя вернётся пустая страница — это сигнал отдать файл в OCR,
    а не признак пустого документа.
    """
    import fitz

    with fitz.open(path) as doc:
        return [page.get_text() for page in doc]


def pdf_word_boxes_pymupdf(path: str | Path) -> list[list[WordBox]]:
    """Слова с прямоугольниками: x0, y0, x1, y1, текст.

    Координаты нужны наивному чтению «слева направо по всей ширине».
    Оно склеивает колонки. Блочное чтение в ``pdf_pages_pymupdf``
    этого не делает, если колонки записаны отдельными блоками.
    """
    import fitz

    pages: list[list[WordBox]] = []
    with fitz.open(path) as doc:
        for page in doc:
            words = []
            for item in page.get_text("words"):
                x0, y0, x1, y1, text = item[:5]
                words.append((float(x0), float(y0), float(x1), float(y1), str(text)))
            pages.append(words)
    return pages


def pdf_pages_pymupdf4llm(
    path: str | Path,
    *,
    header: bool = True,
    footer: bool = True,
    use_ocr: bool = False,
) -> list[str]:
    """Страницы PDF как Markdown.

    ``page_chunks=True`` оставляет границы страниц: без них частотный
    фильтр колонтитулов не к чему применить, шапка повторялась бы
    внутри одной строки. Заголовки, списки и распознанные таблицы
    приходят разметкой Markdown — её удобно резать на чанки следующим шагом.

    ``use_ocr`` по умолчанию выключен. У цифрового PDF текстовый слой
    уже есть, и OCR добавит ошибки распознавания на ровном месте.
    Для скана флаг включают (или берут marker, у которого OCR в комплекте).

    ``header`` и ``footer`` понимает режим раскладки pymupdf4llm: модель
    помечает колонтитул классом блока и может его не печатать. Это другой
    механизм, чем частотный фильтр, который смотрит только на повтор строк.
    В legacy-режиме без ``pymupdf.layout`` этих флагов нет.
    """
    import pymupdf4llm

    kwargs: dict = {"page_chunks": True, "show_progress": False}
    if getattr(pymupdf4llm, "_use_layout", False):
        kwargs.update(header=header, footer=footer, use_ocr=use_ocr)
    chunks = pymupdf4llm.to_markdown(str(path), **kwargs)
    pages: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, str):
            pages.append(chunk)
        elif isinstance(chunk, dict):
            pages.append(str(chunk.get("text") or ""))
        else:
            pages.append(str(chunk))
    return pages


def pdf_pages_pdfplumber(path: str | Path) -> list[str]:
    """Текст страниц pdfplumber.

    Библиотека опирается на координаты символов. На простой текстовой
    странице результат близок к PyMuPDF. Разница видна на таблице:
    для неё есть отдельный разбор сетки, см. ``pdf_tables_pdfplumber``.
    """
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return [page.extract_text() or "" for page in pdf.pages]


def pdf_word_boxes_pdfplumber(path: str | Path) -> list[list[WordBox]]:
    """Слова pdfplumber в том же кортеже, что и у PyMuPDF.

    Общий формат позволяет прогнать одну и ту же склейку колонок
    по координатам двух разных парсеров.
    """
    import pdfplumber

    pages: list[list[WordBox]] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = []
            for item in page.extract_words() or []:
                words.append(
                    (
                        float(item["x0"]),
                        float(item["top"]),
                        float(item["x1"]),
                        float(item["bottom"]),
                        str(item["text"]),
                    )
                )
            pages.append(words)
    return pages


def pdf_tables_pdfplumber(path: str | Path) -> list[list[list[list[str | None]]]]:
    """Таблицы каждой страницы: страница → таблицы → строки → ячейки.

    Линейки страницы задают сетку. ``lines`` берёт нарисованные линии,
    а не пустые промежутки между словами: так текстовые колонки
    не превращаются в ложную таблицу.
    """
    import pdfplumber

    settings = {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
        "intersection_tolerance": 5,
    }
    with pdfplumber.open(path) as pdf:
        return [page.extract_tables(settings) or [] for page in pdf.pages]


def join_words_across_columns(words: list[WordBox], y_tolerance: float = 3.0) -> str:
    """Склеивает слова в строки по всей ширине страницы.

    Слова группируются по близости вертикальной координаты, внутри
    группы сортируются слева направо. На двухколоночной странице
    фрагмент левой колонки и фрагмент правой оказываются в одной строке.
    Эмбеддинг такого фрагмента смешивает две разные темы.

    Это и есть артефакт «слипшихся колонок»: его производит стратегия
    чтения, а не конкретная библиотека. И PyMuPDF, и pdfplumber отдают
    координаты; склейка здесь одна и та же.
    """
    if not words:
        return ""
    ordered = sorted(words, key=lambda word: (word[1], word[0]))
    rows: list[list[WordBox]] = []
    for word in ordered:
        if rows and abs(word[1] - rows[-1][0][1]) <= y_tolerance:
            rows[-1].append(word)
        else:
            rows.append([word])
    lines = []
    for row in rows:
        row.sort(key=lambda word: word[0])
        lines.append(" ".join(word[4] for word in row))
    return "\n".join(lines)


def html_trafilatura(raw: str) -> str | None:
    """Основной текст HTML по мнению trafilatura.

    Библиотека сама убирает меню, футеры и баннеры. ``favor_precision``
    предпочитает не захватить мусор, даже если часть статьи отрежется.
    ``None`` значит, что страница не признана статьёй: короткая заглушка
    или почти одна обвязка. Это пустой извлечённый текст, его оценивают
    метриками, а не молча кладут в индекс.
    """
    import trafilatura

    text = trafilatura.extract(
        raw,
        favor_precision=True,
        include_comments=False,
    )
    if text is None:
        return None
    return str(text)


def detect_encoding(raw: bytes) -> str:
    """Имя кодировки, которую charset-normalizer считает наиболее вероятной.

    Замена устаревшего chardet: чистый Python, без C-зависимости.
    На коротком ASCII-фрагменте уверенного ответа может не быть —
    тогда кодировку задают явно, как ``cp1251`` у известной выгрузки.
    """
    from charset_normalizer import from_bytes

    best = from_bytes(raw).best()
    if best is None or not best.encoding:
        raise ValueError("charset-normalizer не выбрал кодировку")
    return str(best.encoding)


def decode_bytes(raw: bytes, encoding: str | None = None) -> tuple[str, str]:
    """Декодирует байты и возвращает текст вместе с применённой кодировкой.

    Явное имя (``cp1251``, ``utf-8``) используется как есть.
    ``encoding=None`` отдаёт выбор детектору.
    """
    chosen = encoding or detect_encoding(raw)
    return raw.decode(chosen), chosen


def repair_mojibake(text: str) -> str:
    """Восстанавливает mojibake через ftfy, где эвристика уверена.

    Уверенный случай этой версии — UTF-8, прочитанный как CP1251:
    ``РџСЂРёРІРµС‚`` снова становится «Привет». CP1251, прочитанный как
    Latin-1 (``Ïðèâåò``), ftfy 6.3 оставляет как есть. На уже верном
    русском тексте строка не меняется.
    """
    import ftfy

    return str(ftfy.fix_text(text))


def redecode(text: str, decoded_as: str, actual: str) -> str:
    """Разворачивает известную ошибку декодирования.

    Строку кодируют обратно в ту кодировку, которой её ошибочно
    прочитали, и декодируют настоящей. Для CP1251, прочитанного
    как Latin-1: ``redecode(text, "latin-1", "cp1251")``.

    Это не догадка. Если хотя бы один символ не помещается
    в ``decoded_as``, вызов падает: чинить такую строку этим
    способом уже нельзя, нужны исходные байты и детектор.
    """
    return text.encode(decoded_as).decode(actual)

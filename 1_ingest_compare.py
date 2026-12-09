"""Сравнение парсеров на одном и том же пайплайне очистки.

Урок задаёт порядок: загрузка, парсинг, фильтрация, нормализация.
Инструмент на шаге парсинга выбирают под документ. Дальше все тексты
проходят одни и те же функции из ``utils``: частотный фильтр колонтитулов,
структурный фильтр HTML, нормализацию и оценку корпуса.

Скрипт собирает три документа с типичными артефактами, прогоняет их
через PyMuPDF, pymupdf4llm, pdfplumber, BeautifulSoup, trafilatura,
charset-normalizer и ftfy и печатает, что каждый отдал в индекс.

Запуск из корня проекта:

    .venv/bin/python 1_ingest_compare.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

# urllib3 при импорте trafilatura предупреждает про отсутствующий SOCKS.
# Строка onnxruntime в stderr — телеметрия раскладки pymupdf4llm.
# На извлечённый текст она не влияет.
warnings.filterwarnings("ignore", message=".*SOCKS support.*")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from utils import (
    collapse_whitespace,
    decide,
    decode_bytes,
    defuse_line_hyphens,
    drop_running_lines,
    html_embedded_code,
    html_to_text,
    join_words_across_columns,
    junk_ratio,
    load_html,
    load_html_trafilatura,
    load_pdf,
    load_txt,
    measure,
    normalize_text,
    normalize_unicode,
    pdf_pages_pdfplumber,
    pdf_pages_pymupdf,
    pdf_pages_pymupdf4llm,
    pdf_tables_pdfplumber,
    pdf_word_boxes_pymupdf,
    redecode,
    repair_mojibake,
    suspicious_reasons,
)

SAMPLES = ROOT / "data" / "samples"
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
)

# Текст урока, уже извлечённый постранично. На нём пайплайн обязан
# сойтись с авторским выводом: колонтитул снят частотой, перенос склеен.
LESSON_PDF_PAGES = [
    "ООО «СтройГарант» — Конфиденциально\n"
    "Отчёт описывает результаты обследования несущих конструк-\n"
    "ций здания. Работы выполнены в срок.\n"
    "Страница 1 из 2",
    "ООО «СтройГарант» — Конфиденциально\n"
    "Рекомендуется усилить фундамент и вести мониторинг осадок.\n"
    "Страница 2 из 2",
]
LESSON_PDF = (
    "Отчёт описывает результаты обследования несущих конструкций здания. "
    "Работы выполнены в срок. "
    "Рекомендуется усилить фундамент и вести мониторинг осадок."
)

LESSON_HTML = """<!doctype html>
<html><head>
<style>.note{color:red}</style>
<script>track("open");</script>
</head><body>
<nav><a href="/">Главная</a><a href="/faq">Помощь</a></nav>
<div class="cookie">Мы используем cookie. Принять</div>
<article>
<h1>Как сбросить пароль</h1>
<p>Откройте настройки профиля и нажмите «Сбросить пароль».</p>
<p>Письмо со ссылкой придёт в течение пяти минут.</p>
</article>
<footer>© 2025 Служба поддержки</footer>
</body></html>"""
LESSON_HTML_TEXT = (
    "Как сбросить пароль Откройте настройки профиля и нажмите «Сбросить пароль». "
    "Письмо со ссылкой придёт в течение пяти минут."
)

# В исходнике неразрывные пробелы и лишние цепочки. Файл на диске — CP1251.
LESSON_TXT = (
    "Инструкция по\xa0\xa0эксплуатации.   Перед  началом работы\n"
    "изучите   раздел   безопасности."
)
LESSON_TXT_TEXT = "Инструкция по эксплуатации. Перед началом работы изучите раздел безопасности."

# Корпус урока после парсинга. Вердикты зашиты в decide(): пустой слой
# скана восстанавливают, горстку символов выбрасывают, связный мусор OCR
# отправляют на повторное извлечение.
LESSON_CORPUS = [
    {"id": "doc-101", "text": "Гарантия на технику составляет 24 месяца с даты покупки."},
    {"id": "doc-102", "text": "   "},
    {
        "id": "doc-103",
        "text": (
            "Гар�нтийный �алон де�ствует *** "
            "при н@личии че�а %%% и ### штам"
            "�а ма?азина &&& в любом ц?нтре."
        ),
    },
    {"id": "doc-104", "text": "•••"},
]
LESSON_VERDICTS = {
    "doc-101": "ОК — оставить в корпусе",
    "doc-102": "ВОССТАНОВИТЬ — текст не извлёкся, вероятно скан → OCR",
    "doc-103": "ВОССТАНОВИТЬ — мусора 19%, переизвлечь парсером",
    "doc-104": "ФИЛЬТРОВАТЬ — содержимого нет, восстанавливать нечего",
}


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def show(label: str, text: str) -> None:
    print(f"\n[{label}]")
    print(text if text else "∅")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def find_font() -> str:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise SystemExit(
        "Не найден шрифт с кириллицей. Положите TTF и допишите путь в FONT_CANDIDATES."
    )


def write_lesson_files() -> Path:
    """Кладёт учебные HTML, TXT и двухстраничный PDF в data/samples.

    PDF нарочно собран так, чтобы в нём были артефакты урока:
    одна и та же шапка, номер «Страница N из 2», слово «конструк-» / «ций»
    на переносе, таблица с линейками и две колонки с общей базовой линией.
    """
    import fitz

    SAMPLES.mkdir(parents=True, exist_ok=True)
    (SAMPLES / "article.html").write_text(LESSON_HTML, encoding="utf-8")
    (SAMPLES / "manual_cp1251.txt").write_bytes(LESSON_TXT.encode("cp1251"))

    font = find_font()
    pdf_path = SAMPLES / "report.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname="arial", fontfile=font)

    def paint_frame(target, number: int) -> None:
        target.insert_text(
            (50, 40),
            "ООО «СтройГарант» — Конфиденциально",
            fontname="arial",
            fontsize=11,
        )
        target.insert_text((50, 810), f"Страница {number} из 2", fontname="arial", fontsize=11)

    paint_frame(page, 1)
    # Дефис стоит в конце визуальной строки. MuPDF при извлечении
    # превращает такой дефис в мягкий U+00AD — это живой вид артефакта,
    # который в учебном тексте записан как обычный «-» и перевод строки.
    page.insert_text(
        (50, 90),
        "Отчёт описывает результаты обследования несущих конструк-",
        fontname="arial",
        fontsize=12,
    )
    page.insert_text(
        (50, 110),
        "ций здания. Работы выполнены в срок.",
        fontname="arial",
        fontsize=12,
    )

    page2 = doc.new_page(width=595, height=842)
    page2.insert_font(fontname="arial", fontfile=font)
    paint_frame(page2, 2)
    page2.insert_text(
        (50, 90),
        "Рекомендуется усилить фундамент и вести мониторинг осадок.",
        fontname="arial",
        fontsize=12,
    )
    paint_table(page2)
    # Две колонки вставлены отдельными блоками. Блочное чтение сохранит
    # порядок «сначала левая, потом правая». Чтение по общей базовой
    # линии склеит их в одну строку.
    page2.insert_textbox(
        fitz.Rect(50, 250, 280, 360),
        "Срок устранения трещин фундамента — 30 дней.",
        fontname="arial",
        fontsize=12,
    )
    page2.insert_textbox(
        fitz.Rect(310, 250, 545, 360),
        "Мониторинг осадок ведут ежемесячно в течение года.",
        fontname="arial",
        fontsize=12,
    )
    # Arial встраивается целиком, около 750 КБ, с таблицей ширин на все
    # глифы. pdfminer разбирает эту таблицу посимвольно, и pdfplumber
    # на таком файле фактически встаёт. subset_fonts оставляет только
    # использованные буквы; текст страниц при этом не переписывается.
    doc.subset_fonts()
    doc.save(pdf_path, garbage=4, deflate=True)
    doc.close()
    return pdf_path


def paint_table(page) -> None:
    """Рисует таблицу линейками. pdfplumber и pymupdf4llm видят в них сетку."""
    rows = (
        ("Дефект", "Срок устранения"),
        ("Трещина фундамента", "30 дней"),
        ("Осадка стен", "90 дней"),
    )
    x0, y0 = 50, 130
    widths = (220, 160)
    row_height = 22
    total_width = sum(widths)
    for index in range(len(rows) + 1):
        y = y0 + index * row_height
        page.draw_line((x0, y), (x0 + total_width, y))
    for index in range(len(widths) + 1):
        x = x0 + sum(widths[:index])
        page.draw_line((x, y0), (x, y0 + row_height * len(rows)))
    for row_index, row in enumerate(rows):
        x = x0
        for column, cell in enumerate(row):
            page.insert_text(
                (x + 4, y0 + row_index * row_height + 16),
                cell,
                fontname="arial",
                fontsize=11,
            )
            x += widths[column]


def lesson_pipeline() -> None:
    section("1. Пайплайн урока на трёх готовых текстах")
    print(
        "Здесь парсер уже отработал. Проверяется общий хвост конвейера: "
        "частота колонтитулов, фильтр тегов, декодирование CP1251, нормализация."
    )
    pdf = load_pdf(LESSON_PDF_PAGES)
    html = load_html(LESSON_HTML)
    txt = load_txt(LESSON_TXT.encode("cp1251"), encoding="cp1251")
    show("PDF", pdf)
    show("HTML", html)
    show("TXT", txt)
    check(pdf == LESSON_PDF, f"PDF не сошёлся с текстом урока:\n{pdf}")
    check(html == LESSON_HTML_TEXT, f"HTML не сошёлся с текстом урока:\n{html}")
    check(txt == LESSON_TXT_TEXT, f"TXT не сошёлся с текстом урока:\n{txt}")
    print("\nТри формата сошлись с авторским выводом урока.")


def normalization_order() -> None:
    section("2. Порядок нормализации и одна форма для запроса")
    broken_source = "несущих конструк-\nций здания"
    too_early = collapse_whitespace(normalize_unicode(broken_source))
    # Перевод строки уже стал пробелом, шаблон дефенизации его не видит.
    too_early = defuse_line_hyphens(too_early)
    proper = normalize_text(broken_source)
    show("сначала схлопнули пробелы", too_early)
    show("сначала склеили перенос", proper)
    check("конструкций" in proper, "дефенизация не склеила учебный перенос")
    check("конструк-" in too_early, "раннее схлопывание всё ещё должно оставлять дефис")

    invisible = "\ufeffМяг\u00adкий\u200b перенос и\u00a0\u00a0слово эксплуата-\nция."
    cleaned = normalize_text(invisible)
    show("BOM, мягкий перенос, nbsp, zwsp", cleaned)
    check(cleaned == "Мягкий перенос и слово эксплуатация.", cleaned)

    # «край» — это U+0439. Разложенная запись — «и» и знак краткости U+0306.
    # «поиск» здесь не годится: в нём обычная «и», а не «й».
    decomposed = "краи\u0306"
    check(normalize_text(decomposed) == normalize_text("край"), repr(normalize_text(decomposed)))
    check(normalize_unicode("ﬁ", "NFC") == "ﬁ", "NFC не должен раскрывать лигатуру")
    check(normalize_unicode("ﬁ", "NFKC") == "fi", "NFKC должен раскрыть ﬁ в fi")
    check(normalize_unicode("\u00a0", "NFKC") == " ", "NFKC должен раскрыть неразрывный пробел")
    check(normalize_unicode("½", "NFKC") == "1\u20442", "NFKC дроби отличается от ожидаемого")

    # Корпус в NFC хранит лигатуру как один знак. Запрос в NFKC уже содержит «fi».
    # Буквы запроса в документе нет, хотя на экране слово выглядело одинаково.
    document = normalize_text("Раздел про ﬁльтры и краи\u0306", form="NFC")
    query_other = normalize_text("ﬁльтры", form="NFKC")
    query_same = normalize_text("ﬁльтры", form="NFC")
    print(f"\nДокумент NFC: {document}")
    print(f"Запрос NFKC:  {query_other}  входит в документ: {query_other in document}")
    print(f"Запрос NFC:   {query_same}  входит в документ: {query_same in document}")
    check(query_other not in document, "разная форма не должна случайно совпасть")
    check(query_same in document, "одна и та же форма должна совпасть")
    print(
        "\nNFC оставлен формой по умолчанию: он собирает «й» и не переписывает "
        "лигатуры. NFKC удобен для поиска по ﬁ и ½, но меняет сам текст, "
        "поэтому его включают и на индекс, и на запрос."
    )


def compare_pdf(pdf_path: Path) -> None:
    section("3. PDF: три парсера и один частотный фильтр")
    print(
        "Один и тот же report.pdf. У цифрового файла текстовый слой есть, "
        "поэтому pymupdf4llm вызван с use_ocr=False: OCR здесь добавил бы "
        "ошибки распознавания. Колонтитулы снимает drop_running_lines — "
        "текст шапки в коде фильтра не записан."
    )
    fitz_pages = pdf_pages_pymupdf(pdf_path)
    plumber_pages = pdf_pages_pdfplumber(pdf_path)
    llm_pages = pdf_pages_pymupdf4llm(pdf_path)
    llm_without_frame = pdf_pages_pymupdf4llm(pdf_path, header=False, footer=False)

    show("PyMuPDF, сырая 1-я страница", repr(fitz_pages[0]))
    show("pdfplumber, сырая 1-я страница", repr(plumber_pages[0]))
    show("pymupdf4llm, сырая 1-я страница", repr(llm_pages[0]))

    fitz_clean = load_pdf(fitz_pages)
    plumber_clean = load_pdf(plumber_pages)
    llm_clean = load_pdf(llm_pages)
    llm_frame_off = normalize_text(drop_running_lines(llm_without_frame))
    show("PyMuPDF после фильтра и нормализации", fitz_clean)
    show("pdfplumber после фильтра и нормализации", plumber_clean)
    show("pymupdf4llm после фильтра и нормализации", llm_clean)
    show("pymupdf4llm header=False, footer=False", llm_frame_off)

    for label, text in (
        ("PyMuPDF", fitz_clean),
        ("pdfplumber", plumber_clean),
        ("pymupdf4llm", llm_clean),
    ):
        check("конструкций" in text, f"{label} не склеил перенос «конструкций»")
        check("Конфиденциально" not in text, f"{label} оставил шапку")
        check("Страница" not in text, f"{label} оставил номер страницы")
        check("фундамент" in text, f"{label} потерял абзац про фундамент")

    # Модель раскладки pymupdf4llm помечает шапку и номер классом блока
    # и умеет не печатать их сама. Частотный фильтр приходит к тому же
    # на повторе строк и не требует этой разметки.
    raw_frame_off = "\n".join(llm_without_frame)
    check("Конфиденциально" not in raw_frame_off, "header=False не снял шапку")
    check("Страница" not in raw_frame_off, "footer=False не снял номер")
    print(
        "\nШапка ушла двумя путями. Частотный фильтр сработал на всех трёх "
        "парсерах. header=False / footer=False у pymupdf4llm снял её раньше, "
        "по классу блока раскладки."
    )

    section("4. PDF: две колонки")
    print(
        "Наивная склейка слов по вертикали — это стратегия чтения, "
        "её можно применить к координатам любого парсера. "
        "pdfplumber.extract_text на этой странице делает то же самое сам. "
        "PyMuPDF.get_text и pymupdf4llm оставляют колонки разными абзацами."
    )
    words = pdf_word_boxes_pymupdf(pdf_path)[1]
    # Полоса колонок, без номера страницы внизу листа: у него y около 800.
    column_words = [word for word in words if 240 <= word[1] <= 400]
    mixed = join_words_across_columns(column_words)
    show("склейка по базовой линии", mixed)
    first_line = mixed.splitlines()[0]
    check("трещин" in first_line and "Мониторинг" in first_line, mixed)
    check("Страница" not in mixed, mixed)
    check("— Мониторинг" in plumber_clean, "pdfplumber должен был смешать колонки")
    check("— Мониторинг" not in fitz_clean, "PyMuPDF смешал колонки, хотя читает блоками")
    check("— Мониторинг" not in llm_clean, "pymupdf4llm смешал колонки")
    check("30 дней. Мониторинг" in fitz_clean, fitz_clean)
    print(
        "\nНормализация не разнимает колонки: пробелы она только схлопывает. "
        "Порядок чтения фиксируется на парсинге. Для такой страницы в индекс "
        "берётся блочный текст PyMuPDF или Markdown pymupdf4llm."
    )

    section("5. PDF: таблица")
    print(
        "Одна сетка. PyMuPDF отдаёт ячейки отдельными строками, "
        "pdfplumber — и плоский текст, и настоящие ячейки, "
        "pymupdf4llm — таблицу Markdown."
    )
    tables = pdf_tables_pdfplumber(pdf_path)
    page_tables = tables[1]
    show("pdfplumber.extract_tables", repr(page_tables))
    check(
        page_tables
        == [[["Дефект", "Срок устранения"], ["Трещина фундамента", "30 дней"], ["Осадка стен", "90 дней"]]],
        repr(page_tables),
    )
    llm_kept = normalize_text("\n".join(llm_pages), keep_lines=True)
    # Колонтитулы в keep_lines-тексте ещё на месте: ниже сравнивается форма таблицы.
    show("pymupdf4llm, переносы строк сохранены", llm_kept)
    check("|Трещина фундамента|30 дней|" in llm_kept, "Markdown-таблица не собралась")
    check("Дефект\nСрок" in fitz_pages[1], "PyMuPDF неожиданно сохранил ячейки в одной строке")

    table_lines = "\n".join(line for line in llm_kept.splitlines() if line.startswith("|"))
    prose_junk = junk_ratio(llm_clean)
    table_junk = junk_ratio(table_lines)
    table_junk_with_pipes = junk_ratio(table_lines, allowed=".,!?;:()«»—-|")
    print(f"\nДоля мусора на всём Markdown-документе: {prose_junk:.0%}")
    print(f"Только строки таблицы, черта считается мусором: {table_junk:.0%}")
    print(f"Только строки таблицы, черта разрешена: {table_junk_with_pipes:.0%}")
    print(
        "На целой странице прозы много, и порог 15% из-за нескольких черт не срабатывает. "
        "На самих строках таблицы доля уже заметно выше: каждая «|» для эвристики — мусор, "
        "для Markdown — сетка. Чем шире таблица, тем легче она пересекает порог. "
        "Для такого корпуса черту добавляют в допустимые символы."
    )


def compare_html() -> None:
    section("6. HTML: наивный текст, структурный фильтр, trafilatura")
    raw = LESSON_HTML
    naive = normalize_text(html_to_text(raw))
    structural = load_html(raw)
    structural_lxml = load_html(raw, parser="lxml")
    extracted = load_html_trafilatura(raw)
    embedded = html_embedded_code(raw)
    show("script и style ещё в дереве", embedded)
    show("BeautifulSoup get_text без фильтра", naive)
    show("структурный фильтр, html.parser", structural)
    show("структурный фильтр, lxml", structural_lxml)
    show("trafilatura", extracted)

    check("track" in embedded and ".note" in embedded, embedded)
    for phrase in ("Главная", "cookie", "Служба поддержки"):
        check(phrase in naive, f"наивный текст потерял обвязку «{phrase}»")
        check(phrase not in structural, f"структурный фильтр оставил «{phrase}»")
    check("track" not in naive, "get_text этой версии BeautifulSoup внезапно включил script")
    check(structural == LESSON_HTML_TEXT, structural)
    check(structural_lxml == structural, "lxml изменил текст хорошо сформированного HTML")
    check(structural.count("Откройте настройки") == 1, structural)
    check("Сбросить пароль" in extracted, "trafilatura не достала статью")
    check("cookie" not in extracted and "Главная" not in extracted, extracted)
    check(extracted.count("Откройте настройки") > 1, extracted)
    print(
        "\nget_text в BeautifulSoup 4.14 уже не печатает script и style, "
        "но узлы в дереве остаются — их снимает decompose. "
        "Меню, cookie и футер get_text по-прежнему склеивает со статьёй.\n"
    )
    print(
        "lxml и html.parser дали одну строку: бэкенд разбирает дерево, "
        "список тегов решает, что выкинуть. trafilatura убрала обвязку "
        "без этого списка и на этой странице повторила абзацы статьи. "
        "На известной вёрстке базы знаний точный список тегов предсказуемее. "
        "На чужих сайтах, где меню каждый раз другое, trafilatura короче."
    )


def compare_txt() -> None:
    section("7. TXT: кодировка, mojibake, невидимые пробелы")
    raw = (SAMPLES / "manual_cp1251.txt").read_bytes()
    explicit = load_txt(raw, encoding="cp1251")
    detected_text, detected_name = decode_bytes(raw, encoding=None)
    detected = normalize_text(detected_text)
    as_latin1 = raw.decode("latin-1")
    ftfy_on_latin1 = normalize_text(repair_mojibake(as_latin1))
    undone = normalize_text(redecode(as_latin1, "latin-1", "cp1251"))
    show("явный cp1251", explicit)
    show(f"charset-normalizer → {detected_name}", detected)
    show("latin-1, как есть", as_latin1)
    show("latin-1, затем ftfy", ftfy_on_latin1)
    show("latin-1, затем encode/decode обратно в cp1251", undone)

    utf8_as_cp1251 = "Привет".encode("utf-8").decode("cp1251")
    cp1251_as_latin1 = "Привет".encode("cp1251").decode("latin-1")
    show("UTF-8, прочитанный как CP1251", utf8_as_cp1251)
    show("тот же текст после ftfy", repair_mojibake(utf8_as_cp1251))
    show("CP1251, прочитанный как Latin-1", cp1251_as_latin1)
    show("тот же текст после ftfy", repair_mojibake(cp1251_as_latin1))
    show("тот же текст после redecode", redecode(cp1251_as_latin1, "latin-1", "cp1251"))

    check(explicit == LESSON_TXT_TEXT, explicit)
    check(detected == LESSON_TXT_TEXT, f"{detected_name}: {detected}")
    check(detected_name.lower() in {"cp1251", "windows-1251"}, detected_name)
    check("ýêñïëóàòàöèè" in ftfy_on_latin1 or "Èíñòðóêöèÿ" in ftfy_on_latin1, ftfy_on_latin1)
    check(undone == LESSON_TXT_TEXT, undone)
    check(repair_mojibake(utf8_as_cp1251) == "Привет", repair_mojibake(utf8_as_cp1251))
    check(repair_mojibake(cp1251_as_latin1) == cp1251_as_latin1, repair_mojibake(cp1251_as_latin1))
    check(redecode(cp1251_as_latin1, "latin-1", "cp1251") == "Привет", cp1251_as_latin1)
    check(repair_mojibake(LESSON_TXT_TEXT) == LESSON_TXT_TEXT, "ftfy переписал уже верный текст")
    print(
        "\nКодировку известной выгрузки указывают явно. Детектор нужен, "
        "когда её нет в метаданных, и он срабатывает по исходным байтам.\n"
    )
    print(
        "ftfy 6.3 чинит UTF-8, который прочитали как CP1251: «РџСЂРёРІРµС‚» "
        "снова «Привет». CP1251, прочитанный как Latin-1, он не трогает — "
        "строка похожа на латинский текст. Если обе кодировки известны, "
        "ошибку разворачивают точно: encode обратно в latin-1 и decode как cp1251. "
        "На уже верном русском тексте ftfy ничего не меняет."
    )


def compare_quality() -> None:
    section("8. Оценка корпуса: оставить, переизвлечь или выбросить")
    print(
        "Метрики считаются после очистки. Вердикт урока смотрит на длину "
        "и долю мусора. Доля � и средняя длина слова печатаются рядом: "
        "это остальные эвристики того же раздела, на этих четырёх документах "
        "они подтверждают то же решение."
    )
    print(
        f"\n{'id':<8} {'длина':>6} {'мусор':>7} {'�':>6} {'слово':>6}  вердикт"
    )
    for doc in LESSON_CORPUS:
        text = doc["text"]
        metrics = measure(text)
        verdict = decide(text)
        reasons = suspicious_reasons(text)
        check(verdict == LESSON_VERDICTS[doc["id"]], f"{doc['id']}: {verdict}")
        print(
            f"{doc['id']:<8} {metrics.length:6d} {metrics.junk_ratio:7.0%} "
            f"{metrics.replacement_ratio:6.0%} {metrics.mean_word_length:6.1f}  {verdict}"
        )
        if reasons:
            print(f"         сигналы: {'; '.join(reasons)}")
    print(
        "\ndoc-102 и doc-104 оба короткие. Пустой doc-102 похож на скан "
        "без текстового слоя: содержание ещё можно достать OCR. "
        "doc-104 — одни маркеры, восстанавливать там нечего. "
        "doc-103 связный, поэтому его не выбрасывают, а извлекают заново."
    )


def main() -> None:
    pdf_path = write_lesson_files()
    lesson_pipeline()
    normalization_order()
    compare_pdf(pdf_path)
    compare_html()
    compare_txt()
    compare_quality()
    section("9. Что брать на каком документе")
    print(
        "Цифровой PDF с обычным текстом — PyMuPDF или pymupdf4llm. "
        "Второй сразу отдаёт Markdown и на этой таблице собрал строки ячеек; "
        "первый быстрее и даёт координаты, если порядок чтения нужно проверить. "
        "Таблицу с линейками забирает pdfplumber.extract_tables. "
        "Две колонки на этом файле правильно прочитали блочный PyMuPDF и pymupdf4llm; "
        "pdfplumber.extract_text склеил их по ширине страницы.\n"
    )
    print(
        "HTML известной базы знаний — BeautifulSoup и список тегов обвязки. "
        "Чужие сайты, где меню каждый раз другое, — trafilatura. "
        "lxml здесь не изменил текст: это ускоритель разбора, а не другой фильтр.\n"
    )
    print(
        "TXT — явная кодировка, иначе charset-normalizer по исходным байтам. "
        "ftfy возвращает «Привет» из «РџСЂРёРІРµС‚». "
        "«Ïðèâåò» при известных кодировках разворачивает redecode. "
        "Дальше у всех форматов одна normalize_text, и тот же вызов "
        "стоит на запросе пользователя.\n"
    )
    print(
        "Скан без текстового слоя этими парсерами не лечится: страница придёт "
        "пустой, decide отправит её восстанавливать. Туда подключают OCR "
        "(marker или pymupdf4llm с use_ocr=True). Docling берут на разнородный "
        "продакшен-корпус, где нужно сохранить заголовки и таблицы моделью "
        "раскладки. unstructured и markitdown — когда форматов десятки и важнее "
        "один вызов. Нарезку на чанки, в том числе chonkie, делают следующим "
        "шагом, уже по очищенному тексту."
    )


if __name__ == "__main__":
    main()

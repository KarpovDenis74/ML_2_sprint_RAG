"""Сравнение стратегий чанкинга и библиотек на текстах урока.

Свои fixed-size, sentence-based и recursive стоят рядом с chonkie,
LangChain и Rust-сплиттером. Метрики одни: длины, короткие чанки,
обрыв предложения, разрез слова. Время считается на том же отчёте,
повторённом много раз, чтобы разница в скорости была видна.

Запуск из корня проекта:

    .venv/bin/python 2_chunking_compare.py
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

logging.disable(logging.WARNING)
# Косинус внутри SemanticChunker делит на нулевую норму вектора и пишет warning.
# На нарезку это не влияет.
warnings.filterwarnings("ignore", message="invalid value encountered in divide")

from utils.chunk_docs import CORPUS, FAQ, NOTICE, POWER_REPORT, SURVEY_REPORT
from utils.chunking import (
    MIN_TOKENS,
    choose_strategy,
    chunk_documents,
    count_tokens,
    ends_mid_word,
    evaluate_chunks,
    fixed_size_chunks,
    get_encoder,
    index_overhead,
    recursive_chunks,
    sentence_chunks,
)
from utils.chunking_libs import (
    chonkie_fixed_chunks,
    chonkie_recursive_chunks,
    chonkie_sentence_chunks,
    langchain_fixed_chunks,
    langchain_recursive_chunks,
    rust_recursive_chunks,
)

# Сколько раз повторить заключение, чтобы замер скорости не утонул в шуме.
SPEED_COPIES = 30


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def show_stats(name: str, chunks: list[str]) -> None:
    stats = evaluate_chunks(chunks)
    sizes = sorted(stats.sizes)
    print(
        f"{name:<28} {stats.count:3d} чанков   "
        f"min/med/max {stats.minimum:4d}/{stats.median:6.0f}/{stats.maximum:<4d}  "
        f"коротких {stats.short}  оборванных {stats.truncated}  "
        f"посреди слова {stats.mid_word}"
    )
    print(f"{'':28} {sizes}")
    return None


def timed(name: str, run, text: str) -> float:
    """Время одного прохода. ``run`` уже собран: создание сплиттера сюда не входит."""
    run(SURVEY_REPORT)
    started = time.perf_counter()
    run(text)
    elapsed = time.perf_counter() - started
    tokens = count_tokens(text)
    print(f"{name:<28} {elapsed * 1000:8.1f} мс   {tokens / elapsed:,.0f} токенов/с")
    return elapsed


def lesson_fixed_and_sentence() -> None:
    section("1. Fixed-size и sentence-based на заключении из задания 3")
    tokens = count_tokens(SURVEY_REPORT)
    print(f"Документ: {tokens} токенов cl100k_base. Бюджет чанка 512, overlap fixed-size 50.")
    check(tokens == 1694, f"токены заключения {tokens}, в уроке 1694")

    fixed = fixed_size_chunks(SURVEY_REPORT, chunk_size=512, overlap=50)
    sentence = sentence_chunks(SURVEY_REPORT, max_tokens=512)
    fixed_sizes = [count_tokens(chunk) for chunk in fixed]
    sentence_sizes = [count_tokens(chunk) for chunk in sentence]
    check(fixed_sizes == [512, 512, 512, 308], str(fixed_sizes))
    check(sentence_sizes == [501, 512, 483, 198], str(sentence_sizes))

    print(f"\nfixed-size:   {fixed_sizes}, средний {sum(fixed_sizes) / len(fixed_sizes):.0f}")
    print(f"  чанк 0 кончается на: ...{fixed[0][-24:]!r}")
    print(f"  чанк 1 начинается с: {fixed[1][:24]!r}...")
    print(f"sentence-based: {sentence_sizes}, средний {sum(sentence_sizes) / len(sentence_sizes):.0f}")
    print(f"  чанк 0 кончается на: ...{sentence[0][-24:]!r}")
    print(f"  чанк 1 начинается с: {sentence[1][:24]!r}...")

    # Начало второго чанка — это overlap, на 50 токенов раньше конца первого.
    # Сам разрез виден на стыке конца первого окна и токенов сразу за ним.
    encoder = get_encoder()
    encoded = encoder.encode(SURVEY_REPORT)
    after_cut = encoder.decode(encoded[512:522])
    print(f"\nСразу за 512-м токеном: {after_cut!r}")
    print(
        "Fixed-size обрывает слово: чанк кончается на «эт», следующий токен "
        "продолжает «ажа». Строка «ного слоя» в начале второго чанка — не этот "
        "стык, а overlap: окно сдвинулось на 462 токена и захватило хвост первого."
    )
    check(after_cut.startswith("ажа"), after_cut)
    check(fixed[0].endswith("первого эт"), fixed[0][-40:])
    check(sentence[0].endswith("не обнаружено."), sentence[0][-40:])

    chunk_tokens = sum(fixed_sizes)
    overhead = index_overhead(tokens, chunk_tokens)
    print(
        f"\nТокенов в чанках fixed-size: {chunk_tokens}. "
        f"Исходник: {tokens}. Прирост индекса из-за overlap: {overhead:.0%}."
    )
    check(0.08 < overhead < 0.12, f"прирост {overhead}")


def snap_boundary() -> None:
    section("2. Отступ fixed-size до пробела")
    blind = fixed_size_chunks(SURVEY_REPORT, snap_to_whitespace=False)
    snapped = fixed_size_chunks(SURVEY_REPORT, snap_to_whitespace=True)
    print(f"слепой конец:  ...{blind[0][-28:]!r}")
    print(f"со сдвигом:    ...{snapped[0][-28:]!r}")
    print(f"размеры слепые:     {[count_tokens(chunk) for chunk in blind]}")
    print(f"размеры со сдвигом: {[count_tokens(chunk) for chunk in snapped]}")
    check(ends_mid_word(blind[0]), blind[0][-30:])
    check(not ends_mid_word(snapped[0]), snapped[0][-30:])
    print(
        "\nСлова больше не режутся. Размер уехал с ровных 512: где-то граница "
        "отступила на пару токенов, где-то дальше. Отступ до конца предложения "
        "превращает эту нарезку в sentence-based, отступ по абзацам — в recursive."
    )


def corpus_quality() -> None:
    section("3. Корпус из задания 5: длины и целостность")
    print(
        "Три документа нарезаны по отдельности: отчёт по электроснабжению, "
        "ответ FAQ и уведомление о работах. Порог короткого чанка — "
        f"{MIN_TOKENS} токенов."
    )
    fixed = chunk_documents(list(CORPUS), lambda text: fixed_size_chunks(text, 512, 50))
    sentence = chunk_documents(list(CORPUS), lambda text: sentence_chunks(text, 512))
    fixed_stats = evaluate_chunks(fixed)
    sentence_stats = evaluate_chunks(sentence)
    show_stats("fixed-size, корпус", fixed)
    show_stats("sentence-based, корпус", sentence)
    check(sorted(fixed_stats.sizes) == [51, 81, 200, 512, 512, 512], str(fixed_stats.sizes))
    check(fixed_stats.short == 2 and fixed_stats.truncated == 3, str(fixed_stats))
    check(sorted(sentence_stats.sizes) == [81, 200, 445, 495, 497], str(sentence_stats.sizes))
    check(sentence_stats.short == 1 and sentence_stats.truncated == 0, str(sentence_stats))

    print("\nКороткие чанки fixed-size:")
    for chunk in fixed:
        size = count_tokens(chunk)
        if size < MIN_TOKENS:
            print(f"  {size:3d} токенов  {chunk[:110]!r}")
    print("Короткий чанк sentence-based:")
    for chunk in sentence:
        size = count_tokens(chunk)
        if size < MIN_TOKENS:
            print(f"  {size:3d} токенов  {chunk}")
    check(count_tokens(NOTICE) == 81, str(count_tokens(NOTICE)))
    check(count_tokens(FAQ) == 200, str(count_tokens(FAQ)))
    print(
        "\n51 токен — хвост отчёта: он начинается с полуслова «ительного» и не дотянул "
        "до полного окна. Это огрызок нарезки. "
        "81 токен есть у обеих стратегий и совпадает с уведомлением целиком. "
        "Документ сам короткий, порог тут ничего не чинит. "
        "200 токенов — FAQ целиком, он выше порога и в индекс проходит как один чанк."
    )
    print(
        "В индекс этого корпуса можно отдать sentence-based: оборванных чанков нет. "
        "Fixed-size трижды режет предложение."
    )


def recursive_on_structure() -> None:
    section("4. Recursive: абзацы есть и абзацев нет")
    structured = recursive_chunks(SURVEY_REPORT)
    wall = SURVEY_REPORT.replace("\n", " ")
    sentences = sentence_chunks(wall)
    flat = wall.replace(".", ",").replace("!", ",").replace("?", ",")
    print("Заключение с абзацами. Чанки держатся около бюджета и кончаются точкой.")
    show_stats("recursive, абзацы", structured)
    check(evaluate_chunks(structured).truncated == 0, "recursive порвал предложение на абзацах")
    check(recursive_chunks(wall) == sentences, "без абзацев recursive не совпал с sentence-based")
    print(
        "\nТе же слова в одну строку, точки на месте. Абзацев нет, "
        "recursive опускается до предложений и совпадает с sentence-based."
    )
    show_stats("recursive, одна строка", recursive_chunks(wall))
    print(
        "Точки заменены запятыми. Предложений razdel уже не видит, "
        "остаются слова, а кусок длиннее бюджета дорезается окном токенов. "
        "Длины встают рядом с fixed-size, но не совпадают с ним: пока слова "
        "влезают в бюджет, recursive всё ещё клеит их, а не режет каждые 512."
    )
    show_stats("recursive, без точек", recursive_chunks(flat))
    show_stats("fixed-size, без точек", fixed_size_chunks(flat, overlap=0))


def library_quality() -> None:
    section("5. Библиотеки на том же заключении")
    print(
        "Fixed-size у chonkie TokenChunker и LangChain TokenTextSplitter "
        "получает тот же объект tiktoken. Recursive у LangChain и у "
        "semantic-text-splitter (это Rust, стратегия всё равно recursive) "
        "сверяется с нашей иерархией абзац → предложение → слово."
    )
    ours_fixed = fixed_size_chunks(SURVEY_REPORT)
    ours_sentence = sentence_chunks(SURVEY_REPORT)
    ours_recursive = recursive_chunks(SURVEY_REPORT)
    chonkie_fixed = chonkie_fixed_chunks(SURVEY_REPORT)
    langchain_fixed = langchain_fixed_chunks(SURVEY_REPORT)
    chonkie_sentence = chonkie_sentence_chunks(SURVEY_REPORT)
    chonkie_recursive = chonkie_recursive_chunks(SURVEY_REPORT)
    langchain_recursive = langchain_recursive_chunks(SURVEY_REPORT)
    rust = rust_recursive_chunks(SURVEY_REPORT)

    check(chonkie_fixed == ours_fixed, "TokenChunker разошёлся с учебным окном")
    check(langchain_fixed == ours_fixed, "TokenTextSplitter разошёлся с учебным окном")
    check(langchain_recursive == ours_recursive, "LangChain recursive разошёлся")
    check(rust == ours_recursive, "Rust recursive разошёлся")
    check(
        all(left == right.rstrip("\n") for left, right in zip(ours_recursive, chonkie_recursive)),
        "chonkie recursive отличается не только хвостовым переводом строки",
    )

    show_stats("свой fixed-size", ours_fixed)
    show_stats("chonkie TokenChunker", chonkie_fixed)
    show_stats("LangChain TokenTextSplitter", langchain_fixed)
    show_stats("свой sentence / razdel", ours_sentence)
    show_stats("chonkie SentenceChunker", chonkie_sentence)
    show_stats("свой recursive", ours_recursive)
    show_stats("chonkie RecursiveChunker", chonkie_recursive)
    show_stats("LangChain recursive", langchain_recursive)
    show_stats("Rust TextSplitter", rust)

    print(
        "\nTokenChunker и TokenTextSplitter повторили учебное окно байт в байт, "
        "включая разрез «этажа». SentenceChunker режет по символам «. ! ?», "
        "razdel — по своим правилам конца фразы, поэтому пачки предложений "
        "и длины чанков не совпали. Оборванных фраз нет ни там, ни там."
    )
    print(
        "Recursive у LangChain и Rust на этом заключении совпал с нашей "
        "иерархией. chonkie оставляет перевод строки абзаца в конце чанка "
        "(include_delim='prev'): текст тот же, на хвосте стоит пустая строка."
    )


def library_speed() -> None:
    section("6. Скорость на тридцати копиях заключения")
    long_text = "\n\n".join([SURVEY_REPORT] * SPEED_COPIES)
    tokens = count_tokens(long_text)
    print(
        f"{tokens} токенов. Сплиттер создаётся один раз, в таблицу входит "
        "только нарезка уже собранным объектом, после прогрева."
    )
    runs = _prepared_chunkers()
    timings = [(name, timed(name, run, long_text)) for name, run in runs]
    fastest_name, fastest = min(timings, key=lambda item: item[1])
    slowest_name, slowest = max(timings, key=lambda item: item[1])
    print(
        f"\nНа этом прогоне быстрее всех {fastest_name} ({fastest * 1000:.1f} мс), "
        f"дольше всех {slowest_name} ({slowest * 1000:.1f} мс). "
        "Свой recursive заново считает токены на каждой склейке кусков, "
        "поэтому на длинном тексте он в несколько раз медленнее RecursiveChunker. "
        "Учебные функции для этого и оставлены: в них видно окно и overlap."
    )


def _prepared_chunkers():
    """Готовые вызовы нарезки. Конструктор библиотеки вызывается здесь, не в таймере."""
    from chonkie import RecursiveChunker, SentenceChunker, TokenChunker
    from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter
    from semantic_text_splitter import TextSplitter

    encoder = get_encoder()
    token_chonkie = TokenChunker(tokenizer=encoder, chunk_size=512, chunk_overlap=50)
    sentence_chonkie = SentenceChunker(
        tokenizer=encoder,
        chunk_size=512,
        chunk_overlap=0,
        min_sentences_per_chunk=1,
        min_characters_per_sentence=1,
        delim=[". ", "! ", "? ", "\n"],
        include_delim="prev",
    )
    recursive_chonkie = RecursiveChunker(tokenizer=encoder, chunk_size=512)
    token_langchain = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=512, chunk_overlap=50)
    recursive_langchain = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=512,
        chunk_overlap=50,
    )
    rust = TextSplitter.from_tiktoken_model("gpt-3.5-turbo", 512)
    return (
        ("свой fixed-size", fixed_size_chunks),
        ("chonkie TokenChunker", lambda text: [chunk.text for chunk in token_chonkie.chunk(text)]),
        ("LangChain TokenTextSplitter", token_langchain.split_text),
        ("свой sentence / razdel", sentence_chunks),
        ("chonkie SentenceChunker", lambda text: [chunk.text for chunk in sentence_chonkie.chunk(text)]),
        ("свой recursive", recursive_chunks),
        ("chonkie RecursiveChunker", lambda text: [chunk.text for chunk in recursive_chonkie.chunk(text)]),
        ("LangChain recursive", recursive_langchain.split_text),
        ("Rust TextSplitter", rust.chunks),
    )


def semantic_cost() -> None:
    section("7. Semantic: эмбеддинги до нарезки")
    print(
        "SemanticChunker chonkie считает вектор каждого предложения моделью "
        "minishlab/potion-base-32M и ставит границу на смене темы. "
        "Первый запуск скачивает модель в кэш Hugging Face."
    )
    try:
        from chonkie import SemanticChunker
    except Exception as error:
        print(f"SemanticChunker не импортировался: {type(error).__name__}: {error}")
        return
    try:
        load_started = time.perf_counter()
        chunker = SemanticChunker(
            chunk_size=512,
            min_sentences_per_chunk=1,
            min_characters_per_sentence=1,
        )
        load_seconds = time.perf_counter() - load_started
        chunk_started = time.perf_counter()
        chunks = [chunk.text for chunk in chunker.chunk(SURVEY_REPORT)]
        chunk_seconds = time.perf_counter() - chunk_started
    except Exception as error:
        print(f"SemanticChunker не запустился: {type(error).__name__}: {error}")
        print(
            "Для этого прогона нужен пакет model2vec и доступ к модели. "
            "Остальные стратегии от эмбеддинга не зависят."
        )
        return
    show_stats("chonkie SemanticChunker", chunks)
    print(
        f"Загрузка модели: {load_seconds:.1f} с. "
        f"Нарезка одного документа в {count_tokens(SURVEY_REPORT)} токенов: {chunk_seconds * 1000:.0f} мс."
    )
    print("Первый чанк:")
    print(chunks[0][:400])
    print(
        "\nЭто дороже recursive на порядки, а выигрыш поиска урочные бенчмарки "
        "не обещают. Сюда переходят, когда дешёвая нарезка уже проверена "
        "и всё ещё смешивает темы."
    )


def strategy_for_corpus() -> None:
    section("8. Какая стратегия под какой корпус")
    cases = (
        (
            "поток реплик чата, без абзацев, нужна одинаковая длина",
            dict(has_markup=False, predictable_size=True, must_keep_sentences=False, topics_shift_without_markup=False),
            "fixed-size",
        ),
        (
            "расшифровки звонков сплошным текстом, дальше нужен предсказуемый размер",
            dict(has_markup=False, predictable_size=True, must_keep_sentences=False, topics_shift_without_markup=False),
            "fixed-size",
        ),
        (
            "руководство с оглавлением и разделами",
            dict(has_markup=True, predictable_size=False, must_keep_sentences=False, topics_shift_without_markup=False),
            "recursive",
        ),
        (
            "отзывы в две-три фразы, мысль автора нельзя рвать",
            dict(has_markup=False, predictable_size=False, must_keep_sentences=True, topics_shift_without_markup=False),
            "sentence-based",
        ),
        (
            "короткие ответы FAQ из законченных фраз",
            dict(has_markup=False, predictable_size=False, must_keep_sentences=True, topics_shift_without_markup=False),
            "sentence-based",
        ),
        (
            "энциклопедия почти без разметки, промах поиска дорог",
            dict(has_markup=False, predictable_size=False, must_keep_sentences=False, topics_shift_without_markup=True),
            "semantic",
        ),
        (
            "аналитический обзор, темы перетекают, смешивать их нельзя",
            dict(has_markup=False, predictable_size=False, must_keep_sentences=False, topics_shift_without_markup=True),
            "semantic",
        ),
        (
            "регламент из глав и статей, статью целиком в один чанк не кладут",
            dict(has_markup=True, predictable_size=False, must_keep_sentences=False, topics_shift_without_markup=False),
            "recursive",
        ),
    )
    for title, flags, expected in cases:
        chosen = choose_strategy(**flags)
        print(f"{chosen:<16} {title}")
        check(chosen == expected, f"{title}: {chosen}, ожидалось {expected}")
    print(
        "\nРасшифровки при всей связности речи уходят в fixed-size: "
        "в условии задан предсказуемый размер и нет разметки. "
        "Отзывы и FAQ — sentence-based, потому что нельзя порвать фразу. "
        "Регламент и руководство — recursive: есть главы, но главу ещё "
        "приходится дробить, чтобы вектор не размылся. "
        "Semantic остаётся для текстов, где темы сменяются без заголовков "
        "и цена промаха уже оправдала лишние эмбеддинги."
    )
    print(
        f"\nОтчёт по электроснабжению в этом файле: {count_tokens(POWER_REPORT)} токенов, "
        f"FAQ {count_tokens(FAQ)}, уведомление {count_tokens(NOTICE)}. "
        "На измеренном корпусе sentence-based не оставил оборванных чанков, "
        "fixed-size оставил. Это и есть проверка стратегии на своём тексте, "
        "а не выбор по названию."
    )


def main() -> None:
    lesson_fixed_and_sentence()
    snap_boundary()
    corpus_quality()
    recursive_on_structure()
    library_quality()
    library_speed()
    semantic_cost()
    strategy_for_corpus()


if __name__ == "__main__":
    main()

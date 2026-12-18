"""Build the instructor archive from an explicit allowlist. Keep personal notes separate."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

BASE = Path(__file__).resolve().parents[1]
GUIDE = """Закиров Тимур · ИТМО · Эффективные модели глубокого обучения
Прунинг MobileNetV5-300M на ImageNet
Результаты на 18 декабря 2026 года

01. В оглавлении отчёта на странице 2 можно выбрать раздел. В главе 4
    я разбираю ошибки исходного подхода, в главе 5 проверяю изменения.
    Итоговые результаты начинаются на странице 29, выводы на странице 35.
02. В презентации 14 слайдов. Первые результаты показаны на слайде 6,
    проверка метода на слайдах 7–9, итоговое сравнение на слайде 12.
03. В файле PowerPoint есть заметки к докладу. Для текста используется
    TT Interphases Pro, для формул Cambria Math. Если на компьютере
    нет этих шрифтов, можно открыть PDF.
04. Для интерактивных графиков распакуйте архив и откройте HTML в браузере.
    Файл работает без сети. Синяя линия на вкладке откатов учитывает только
    принятые удаления. Порог CE можно менять для одного исторического участка.

В папке с рисунками лежат 30 графиков в PNG. По данным из CSV и JSON их можно
построить заново. Исходные файлы и инструкция по сборке находятся в репозитории.
https://github.com/ZeusThunderer/mobilenetv5-pruning

Точность 81,57% измерена на holdout. Вариант 3,033× не прошёл ограничение
по кросс-энтропии. В основную таблицу включён результат 3,026×.
"""


def files():
    yield "00 — Как смотреть материалы.txt", GUIDE.encode("utf-8-sig")
    for name, local in [
        ("01 — Отчёт.pdf", "report.pdf"),
        ("02 — Презентация.pdf", "slides.pdf"),
        ("03 — Презентация.pptx", "slides.pptx"),
        ("04 — Интерактивные графики.html", "explorer.html"),
    ]:
        yield name, (BASE / local).read_bytes()
    for path in sorted((BASE / "figures/defense").glob("*.png")):
        yield "Графики/" + path.name, path.read_bytes()
    for path in sorted((BASE / "data/defense").iterdir()):
        if path.suffix in (".csv", ".json"):
            yield "Данные/" + path.name, path.read_bytes()
    for name in ("linearity", "matched_train", "single_cut"):
        yield f"Данные/{name}.csv", (BASE / "data" / f"{name}.csv").read_bytes()


def package(path):
    if path.exists():
        raise FileExistsError(path)
    entries = dict(files())
    if sum(name.endswith(".png") for name in entries) != 30:
        raise ValueError("Incomplete figure set")
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=8) as archive:
        for name, body in entries.items():
            if not body or any(
                x in body for x in (b"/mnt/d/", b"/home/timur/", b"DATA_TOKEN")
            ):
                raise ValueError(name)
            archive.writestr(name, body)
    with ZipFile(path) as archive:
        if archive.testzip() is not None or any(
            archive.read(k) != b for k, b in entries.items()
        ):
            raise ValueError("Archive verification failed")
    print(path, len(entries), "files", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    package(parser.parse_args().output)

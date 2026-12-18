"""Use the locally supplied AITH typefaces without redistributing font files."""

import os
from pathlib import Path

from matplotlib import font_manager

BRAND = Path(__file__).resolve().parent / "brand"
INK, ORANGE, BLUE, GREY, HAIRLINE, PAPER = (
    "111111",
    "FA5416",
    "003DDC",
    "5A5A61",
    "E6E6F0",
    "F5F5FA",
)


def face(file, family, fallback):
    folder = Path(os.environ.get("AITH_FONT_DIR", Path.home() / ".local/share/fonts"))
    path = folder / file
    if not path.is_file():
        try:
            path = Path(font_manager.findfont(family, fallback_to_default=False))
        except ValueError:
            print(f"Missing {family}. Using {fallback}. Set AITH_FONT_DIR to use the project fonts.")
            path = Path(font_manager.findfont(fallback))
    font_manager.fontManager.addfont(path)
    return font_manager.FontProperties(fname=path).get_name(), path


SANS, SANS_PATH = face("TT-Interphases-Pro-Regular.otf", "TT Interphases Pro", "Liberation Sans")
MONO, MONO_PATH = face("HelveticaMonospacedW1G-Rg.otf", "Helvetica Monospaced W1G", "Liberation Mono")

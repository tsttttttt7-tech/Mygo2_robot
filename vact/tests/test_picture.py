"""The scrolling wavelet picture: always the same pixels as if everything were painted
again, however far it has moved."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QRectF  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from scrolling_picture import ScrollingPicture  # noqa: E402

COLORS = np.stack([np.arange(256)] * 3, axis=1)
COLUMNS, ROWS = 50, 8
RECT = QRectF(0, 0, 1, 1)


@pytest.fixture(scope="module", autouse=True)
def app():
    yield QApplication.instance() or QApplication([])


def visible(picture):
    a = int(picture._part.x())
    return picture._pixels[:, a:a + COLUMNS].copy()


def test_scrolling_looks_like_painting_everything_again():
    rng = np.random.RandomState(0)
    levels = rng.uniform(-60, 0, (900, ROWS)).astype(np.float32)
    picture, first, top = ScrollingPicture(COLUMNS, ROWS, COLORS), 0, 0.0
    for step in range(120):
        first += int(rng.randint(0, 7))
        top = float(rng.choice([top, top, top, -3.0, 2.0]))
        part = levels[first:first + COLUMNS].copy()
        part[COLUMNS - 4:] = np.nan                      # not known yet
        picture.show_columns(part, first, top - 50, top, RECT)
        fresh = ScrollingPicture(COLUMNS, ROWS, COLORS)
        fresh.show_columns(part, 0, top - 50, top, RECT)
        assert np.array_equal(visible(picture), visible(fresh)), step


def test_loud_is_bright_and_unknown_is_dark():
    picture = ScrollingPicture(COLUMNS, ROWS, COLORS)
    level = np.full((COLUMNS, ROWS), -50.0, np.float32)
    level[10], level[20:] = 0.0, np.nan
    picture.show_columns(level, 0, -45.0, 0.0, RECT)
    red = visible(picture) >> 16 & 0xFF
    assert red[:, 10].min() > 240 and red[:, 9].max() == 0 and red[:, 20:].max() == 0

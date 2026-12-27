"""Draws the wavelet picture with little work for the processor.

The picture only ever moves to the left, so every column gets its colors once and
stays as it is until it leaves the screen. Only when the brightness changes (a new
loudest moment, or a slow fade) all visible columns are colored again.

There are few rows, one for each wavelet. Between them the levels are filled in
smoothly when a column gets its colors, so that no blocks are visible. (Letting Qt
smooth the whole picture 30 times per second looks the same, but needs half a
processor core on a high-resolution screen.)
"""
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QImage, QPainter


class ScrollingPicture(pg.GraphicsObject):
    FINER = 6               # rows painted for every row computed
    STEP_DB = 1.5           # the brightness changes in steps of this size

    def __init__(self, columns, rows, colors):
        """columns: how many are visible. rows: levels per column. colors: table
        with 256 x 3 values (0-255), from the faintest to the loudest."""
        super().__init__()
        red, green, blue = np.asarray(colors, dtype=np.uint32).T
        self._colors = 0xFF000000 | red << 16 | green << 8 | blue
        at = (np.arange(rows * self.FINER) + 0.5) / self.FINER - 0.5
        self._above = np.clip(np.floor(at), 0, rows - 2).astype(int)
        self._share = np.clip(at - self._above, 0.0, 1.0).astype(np.float32)
        # there is room for three screens: only now and then the visible part has
        # to be moved back to the beginning
        self._room = 3 * columns
        self._pixels = np.full((at.size, self._room), self._colors[0], np.uint32)
        self._done = np.zeros(self._room, dtype=bool)     # has its colors
        self._origin = 0                                  # number of the first column
        self._range = None                                # darkest, brightest level
        self._image = QImage(self._pixels.data, self._room, at.size,
                             4 * self._room, QImage.Format.Format_RGB32)
        self._part = QRectF()                             # visible part of it
        self._rect = QRectF()                             # ... and where it goes

    def show_columns(self, level, first, bottom, top, rect):
        """level: (columns, rows) in dB, the highest row on the screen first, NaN =
        not known yet. first: number of the first column. bottom, top: levels of the
        darkest and the brightest color. rect: place in the plot."""
        n = len(level)
        a = first - self._origin
        if a < 0 or a + n > self._room:                    # no room left: move back
            old = slice(a, self._room) if 0 <= a < self._room else slice(0, 0)
            keep = old.stop - old.start
            self._pixels[:, :keep] = self._pixels[:, old].copy()
            self._done[:keep] = self._done[old].copy()
            self._done[keep:] = False
            self._origin, a = first, 0
        shift = self.STEP_DB * np.ceil(top / self.STEP_DB) - top
        if self._range != (bottom + shift, top + shift):
            self._range = (bottom + shift, top + shift)
            self._done[:] = False
        known = np.isfinite(level[:, 0])
        new = np.flatnonzero(known & ~self._done[a:a + n])
        if new.size:
            self._pixels[:, a + new] = self._colored(level[new])
            self._done[a + new] = True
        empty = np.flatnonzero(~known)
        if empty.size:
            self._pixels[:, a + empty] = self._colors[0]
            self._done[a + empty] = False
        self._part = QRectF(a, 0, n, self._pixels.shape[0])
        if rect != self._rect:
            self.prepareGeometryChange()
            self._rect = rect
        self.update()

    def _colored(self, level):
        """Levels (columns, rows) -> colors (fine rows, columns)."""
        bottom, top = self._range
        x = (level.T - bottom) * np.float32(255.0 / (top - bottom))
        np.clip(x, 0.0, 255.0, out=x)
        up, share = x[self._above], self._share[:, None]
        fine = up + share * (x[self._above + 1] - up)
        return self._colors[fine.astype(np.uint8)]

    def boundingRect(self):
        return self._rect

    def paint(self, painter, *args):
        if self._rect.isEmpty():
            return
        painter.save()
        rect = painter.transform().mapRect(self._rect)      # row 0 is on top
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(rect, self._image, self._part)
        painter.restore()

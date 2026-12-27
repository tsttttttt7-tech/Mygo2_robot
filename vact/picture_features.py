"""What an IMAGE method sees in the wavelet picture (ROCKET, Dempster et al. 2020).

The 26 band levels of the last moments, side by side, are a small picture: one column
every 10 ms. 48 small random filters slide over it. How often, and how strongly, does each
of them respond?

These 144 numbers are brought down to the 7 that change most between stretches of sound
compared with how much they wobble anyway (slow feature analysis, Wiskott & Sejnowski
2002). The filters and these directions are fixed tables in picture_tables.npz. They were
found once, from needle recordings, WITHOUT telling which tissue was where. VA itself
(tissue_metric.py) does without such tables.

A filter needs up to 9 columns, so the numbers for a moment are ready a little later:
`LATE` frames.
"""
import os

import numpy as np

TABLES = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "picture_tables.npz")
LATE = 8                     # ready so many frames later
SILENT = 0.02                # what a silent moment still counts


class PictureFeatures:
    """noise     how much every number wobbles from frame to frame (variance)
    between      how far apart different tissues are (variance)"""

    def __init__(self, settings, frame_sec, bands=26):
        s = settings
        tables = np.load(TABLES)
        self.noise = tables["rocket_noise"].astype(float)
        self.between = tables["rocket_between"].astype(float)
        self._to = tables["rocket_directions"].astype(float)
        self._bands = bands
        self._last = max(1, int(round(s["PICTURE_MS"] / 1000.0 / frame_sec)))
        self._level = max(self._last,
                          int(round(s["PICTURE_LEVEL_MS"] / 1000.0 / frame_sec)))
        # all filters at all bands in one step: responses = filters @ columns
        filters = tables["filters"].astype(float)       # (filter, column, band shift)
        n, columns, shifts = filters.shape
        self._filters = np.zeros((n * bands, columns, bands))
        for band in range(bands):
            for j in range(shifts):                     # beyond the edge: the edge
                at = min(max(band + j - shifts // 2, 0), bands - 1)
                self._filters[band::bands, :, at] += filters[:, :, j]
        self._filters = self._filters.reshape(n * bands, -1).astype(np.float32)
        self._columns = columns
        self._limits = np.repeat(tables["limits"], bands).astype(np.float32)
        half = np.arange(bands) < bands // 2
        self._halves = np.array([half, ~half]) / np.array(
            [[half.sum()], [(~half).sum()]])
        self.reset()

    def reset(self):
        n = 2 * self._level                 # every row is written twice, so that the
        self._levels = np.zeros((n, self._bands))        # last ones are always in one
        self._weights = np.zeros(n)                      # piece
        self._relative = np.zeros((n, self._bands), dtype=np.float32)
        self._responses = np.zeros((n, self._to.shape[1]))
        self._i = 0
        self._now = np.zeros(self._to.shape[1])

    def _write(self, ring, back, row):
        """row of the frame `back` frames ago."""
        i = (self._i - back) % self._level
        ring[i] = ring[i + self._level] = row

    def _newest(self, ring, n, back=0):
        """The n rows that end `back` frames ago."""
        end = self._i % self._level + self._level + 1 - back
        return ring[end - n:end]

    def _average(self, ring, back):
        w = self._newest(self._weights, self._last, back)
        total = w.sum()
        return None if total <= 0.0 else \
            w @ self._newest(ring, self._last, back) / total

    def step(self, levels=None, weight=0.0):
        """One frame. levels: gated band levels (dB), weight: how much was heard. None =
        the needle is in the air. Returns 7 numbers, for the frame LATE frames back."""
        self._i += 1
        heard = levels is not None
        self._write(self._weights, 0, max(weight, SILENT) if heard else 0.0)
        self._write(self._levels, 0, levels if heard else 0.0)
        if heard:
            w = self._newest(self._weights, self._level)
            usual = w @ self._newest(self._levels, self._level) / w.sum()
            self._write(self._relative, 0, (levels - usual) / 8.0)
        else:
            self._write(self._relative, 0, 0.0)
        if self._newest(self._weights, 1, LATE)[0] > 0.0:
            self._write(self._responses, LATE, self._filter())
            self._now = self._average(self._responses, LATE)
        return self._now

    def not_heard(self, n):
        """The last n frames were no contact after all."""
        for back in range(min(n, self._level)):
            self._write(self._weights, back, 0.0)

    def _filter(self):
        """How do the random filters respond, starting at the frame 8 frames ago?"""
        r = self._filters @ self._newest(self._relative, self._columns).ravel()
        over = (r > self._limits).reshape(-1, self._bands) @ self._halves.T
        strong = np.abs(r).reshape(-1, self._bands).mean(axis=1)
        return np.column_stack([over, strong]).ravel() @ self._to

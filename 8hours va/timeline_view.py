"""The live timeline: one time axis for everything.

    top     the signal, drawn in the color of the tissue it came from
    bottom  the Morse-wavelet picture

Both plots are cut into the same columns (WAVELET_COL_MS wide), and a column
always means the same samples in both. The right edge is the playhead: the
sample you are hearing at this moment (see signal_store.Playhead). The time axis
counts backwards from there, so it stands still while the signal moves; hover
with the mouse to read the time since the start. A white line is a MARK: the
moment somebody pressed the BOOT button on the needle board.

This file only draws. The numbers come from tissue_worker (labels),
wavelet_worker (wavelet columns) and the shared signal store.
"""
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QGraphicsRectItem

import style
from config import (VIEW_MIN_RANGE, VIEW_SEC, WAVELET_CMAP, WAVELET_DB_FLOOR,
                    WAVELET_FADE_DB_S, WAVELET_FREQ_LIMITS, WAVELET_MIN_TOP_DB)

AXIS_WIDTH = 58                       # same for both plots, so they line up
NICE_RANGES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def color_table(name, n=256):
    """n x 3 uint8 lookup table of a matplotlib color map (jet if matplotlib
    is not installed)."""
    try:
        import matplotlib
        cmap = matplotlib.colormaps[name]
        return (cmap(np.linspace(0, 1, n))[:, :3] * 255).astype(np.ubyte)
    except Exception:  # noqa: BLE001
        x = np.linspace(0, 1, n)
        r = np.clip(np.minimum(4 * x - 1.5, -4 * x + 4.5), 0, 1)
        g = np.clip(np.minimum(4 * x - 0.5, -4 * x + 3.5), 0, 1)
        b = np.clip(np.minimum(4 * x + 0.5, -4 * x + 2.5), 0, 1)
        return (np.stack([r, g, b], axis=1) * 255).astype(np.ubyte)


class SmoothImage(pg.ImageItem):
    """Image without visible pixel blocks."""

    def paint(self, painter, *args):
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        super().paint(painter, *args)


class TimelineView(pg.GraphicsLayoutWidget):
    def __init__(self, store, tissue, wavelet):
        super().__init__()
        self._store, self._tissue, self._wavelet = store, tissue, wavelet
        self._rate = store.rate
        self._hop = wavelet.hop                         # samples per column
        self._cols = int(VIEW_SEC * self._rate / self._hop) + 2
        self.setBackground(style.SURFACE)
        self.ci.layout.setContentsMargins(0, 8, 0, 0)    # room for the top number
        self.ci.layout.setVerticalSpacing(6)

        self._build_signal_plot()
        self._build_wavelet_plot()
        self.ci.layout.setRowStretchFactor(0, 2)
        self.ci.layout.setRowStretchFactor(1, 3)

        # min / max of the signal per column, kept while visible
        self._size = self._cols + 8
        self._low = np.zeros(self._size, dtype=np.float32)
        self._high = np.zeros(self._size, dtype=np.float32)
        self._next = 0
        self._top_db = WAVELET_MIN_TOP_DB
        self._shown = None                    # what is on screen, for the hover
        self._mouse = pg.SignalProxy(self.scene().sigMouseMoved, rateLimit=30,
                                     slot=self._on_mouse)

    # ------------------------------------------------------------------
    #  Building the two plots
    # ------------------------------------------------------------------
    def _build_signal_plot(self):
        p = self._p1 = self.addPlot(row=0, col=0)
        style.style_plot(p)
        p.setLabel("left", "Amplitude")
        p.getAxis("left").enableAutoSIPrefix(False)
        p.getAxis("left").setWidth(AXIS_WIDTH)
        p.getAxis("bottom").setStyle(showValues=False)
        p.setMouseEnabled(x=False, y=False)
        p.hideButtons()
        p.setMenuEnabled(False)
        self._range = NICE_RANGES[-1]
        p.setYRange(-self._range, self._range, padding=0)

        self._bands = []                               # soft tissue background
        self._traces = []                              # one curve per label
        for label in range(style.N_TISSUE_COLORS + 2):
            curve = pg.PlotCurveItem(
                pen=pg.mkPen(style.tissue_color(label), width=1),
                connect="pairs", antialias=False)
            p.addItem(curve)
            self._traces.append(curve)
        self._tags = []                                # tissue numbers on top
        self._marks1 = self._mark_lines(p)
        self._mark_note = pg.TextItem("MARK", color=style.FG, anchor=(0, 1))
        self._mark_note.setZValue(31)
        self._mark_note.hide()
        p.addItem(self._mark_note, ignoreBounds=True)
        self._hover1 = self._hover_line(p)

    def _build_wavelet_plot(self):
        p = self._p2 = self.addPlot(row=1, col=0)
        style.style_plot(p)
        p.setLabel("left", "Frequency (Hz)")
        p.setLabel("bottom", "Seconds ago   (0 = now, what you are hearing)")
        p.getAxis("left").setWidth(AXIS_WIDTH)
        p.setMouseEnabled(x=False, y=False)
        p.hideButtons()
        p.setMenuEnabled(False)
        p.setXLink(self._p1)
        self._p1.setXRange(-VIEW_SEC, 0.0, padding=0)

        lo, hi = np.log10(WAVELET_FREQ_LIMITS)
        p.setYRange(lo, hi, padding=0)
        ticks, decade = [], 10 ** int(np.floor(lo))
        while decade <= WAVELET_FREQ_LIMITS[1]:
            for m in (1, 2, 5):
                f = m * decade
                if lo <= np.log10(f) <= hi:
                    ticks.append((float(np.log10(f)),
                                  f"{f / 1000:g}k" if f >= 1000 else f"{f:g}"))
            decade *= 10
        p.getAxis("left").setTicks([ticks])

        self._image = SmoothImage()
        self._image.setLookupTable(color_table(WAVELET_CMAP))
        p.addItem(self._image)
        y = np.log10(self._wavelet.frequencies)
        half = abs(y[0] - y[1]) / 2.0
        self._y0, self._y1 = float(y[-1] - half), float(y[0] + half)
        self._edges = pg.PlotCurveItem(                # where the tissue changes
            pen=pg.mkPen(255, 255, 255, 150, width=1,
                         style=Qt.PenStyle.DashLine),
            connect="pairs", antialias=False)
        p.addItem(self._edges)
        self._marks2 = self._mark_lines(p)
        self._hover2 = self._hover_line(p)
        self._note = pg.TextItem(color=style.FG, anchor=(0, 0),
                                 fill=pg.mkBrush(30, 30, 30, 210))
        self._note.setZValue(50)
        self._note.hide()
        p.addItem(self._note, ignoreBounds=True)

    @staticmethod
    def _mark_lines(plot):
        lines = pg.PlotCurveItem(pen=pg.mkPen("#FFFFFF", width=2),
                                 connect="pairs", antialias=False)
        lines.setZValue(25)
        plot.addItem(lines)
        return lines

    @staticmethod
    def _hover_line(plot):
        line = pg.InfiniteLine(angle=90, pen=pg.mkPen(style.FG_DIM, width=1))
        line.setZValue(40)
        line.hide()
        plot.addItem(line, ignoreBounds=True)
        return line

    def show_wavelet(self, on):
        self._p2.setVisible(on)
        self.ci.layout.setRowStretchFactor(1, 3 if on else 0)
        self.ci.layout.setRowMaximumHeight(1, 1e6 if on else 0)
        self._p1.getAxis("bottom").setStyle(showValues=not on)

    # ------------------------------------------------------------------
    #  Drawing (called about 30 times per second)
    # ------------------------------------------------------------------
    def refresh(self, now):
        """Draw everything up to sample number `now`."""
        last = int(now // self._hop)              # columns before `last` are
        first = last - self._cols                 # completely in the past
        if last <= 0:
            return
        cols = np.arange(first, last)
        self._update_envelope(first, last)
        labels = self._tissue.labels_at(cols * self._hop + self._hop / 2.0)
        dt = self._hop / self._rate
        t = (cols * self._hop - now) / self._rate     # left edges, 0 = now

        self._draw_signal(cols, t, dt, labels)
        level = None
        if self._p2.isVisible():
            level = self._draw_wavelet(first, last, t, dt, labels)
        self._draw_marks(first * self._hop, now)
        self._shown = (now, first, labels, level)

    def _update_envelope(self, first, last):
        a = max(self._next, first, 0)
        if last > a:
            x = self._store.read(a * self._hop, last * self._hop)
            x = x.reshape(-1, self._hop)
            i = np.arange(a, last) % self._size
            self._low[i], self._high[i] = x.min(axis=1), x.max(axis=1)
            self._next = last

    def _draw_signal(self, cols, t, dt, labels):
        i = cols % self._size
        low = np.where(cols >= 0, self._low[i], 0.0)
        high = np.where(cols >= 0, self._high[i], 0.0)
        self._fit_range(max(float(high.max()), float(-low.min())))
        thin = 0.004 * self._range                # keep a silent trace visible
        low, high = low - thin, high + thin

        top = len(self._traces) - 1
        for k, curve in enumerate(self._traces):
            mine = np.flatnonzero(np.clip(labels, 0, top) == k)
            if mine.size == 0:
                if curve.xData is not None and len(curve.xData):
                    curve.setData([], [])
                continue
            x = np.repeat(t[mine] + dt / 2.0, 2)
            y = np.empty(2 * mine.size)
            y[0::2], y[1::2] = low[mine], high[mine]
            curve.setData(x, y, connect="pairs")

        change = np.flatnonzero(np.diff(labels)) + 1
        stretches = [(t[a], t[b - 1] + dt, int(labels[a])) for a, b
                     in zip(np.r_[0, change], np.r_[change, labels.size])
                     if labels[a] > 0]
        self._draw_bands(stretches)
        self._draw_tags(stretches)

    def _fit_range(self, peak):
        """Amplitude axis in fixed steps, so it does not jump around."""
        need = next((r for r in NICE_RANGES if r >= max(peak, VIEW_MIN_RANGE)),
                    NICE_RANGES[-1])
        if need > self._range or peak < 0.35 * self._range:
            if need != self._range:
                self._range = need
                self._p1.setYRange(-need, need, padding=0)

    def _draw_bands(self, stretches):
        while len(self._bands) < len(stretches):
            band = QGraphicsRectItem()
            band.setPen(pg.mkPen(None))
            band.setZValue(-20)
            self._p1.addItem(band, ignoreBounds=True)
            self._bands.append(band)
        for i, band in enumerate(self._bands):
            if i < len(stretches):
                x0, x1, label = stretches[i]
                band.setRect(x0, -self._range, x1 - x0, 2 * self._range)
                band.setBrush(pg.mkBrush(style.band_color(label)))
            band.setVisible(i < len(stretches))

    def _draw_tags(self, stretches):
        """The tissue number above each stretch, so that color is never the
        only way to tell tissues apart."""
        spots = [((x0 + x1) / 2.0, label) for x0, x1, label in stretches
                 if x1 - x0 >= VIEW_SEC / 80.0]
        while len(self._tags) < len(spots):
            tag = pg.TextItem(color=style.FG, anchor=(0.5, 0.0))
            tag.setZValue(30)
            self._p1.addItem(tag, ignoreBounds=True)
            self._tags.append([tag, None])
        for i, slot in enumerate(self._tags):
            tag, showing = slot
            if i >= len(spots):
                tag.hide()
                continue
            x, label = spots[i]
            if showing != label:
                tag.setText(str(label))
                tag.fill = pg.mkBrush(30, 30, 30, 220)
                tag.border = pg.mkPen(style.tissue_color(label), width=1.5)
                slot[1] = label
            tag.setPos(x, self._range * 0.98)
            tag.show()

    def _draw_marks(self, first, last):
        marks = (np.array(self._store.marks(first, last), float) - last) \
            / self._rate
        x = np.repeat(marks, 2)                     # 0 = now
        self._marks1.setData(
            x, np.tile([-self._range, self._range], marks.size), connect="pairs")
        self._marks2.setData(
            x, np.tile([self._y0, self._y1], marks.size), connect="pairs")
        self._mark_note.setVisible(marks.size > 0)
        if marks.size:                              # name the newest one
            self._mark_note.setPos(marks[-1], -self._range)

    def _draw_wavelet(self, first, last, t, dt, labels):
        level = self._wavelet.read(first, last)            # dB, NaN = missing
        # brightness: the loudest visible point is the top color; it follows
        # quickly upwards and fades slowly downwards
        there = np.isfinite(level[:, 0])
        peak = float(level[there].max()) if there.any() else WAVELET_MIN_TOP_DB
        target = max(peak, WAVELET_MIN_TOP_DB)
        if target > self._top_db:
            self._top_db += 0.5 * (target - self._top_db)
        else:
            self._top_db = max(target, self._top_db - WAVELET_FADE_DB_S / 30.0)
        bottom = self._top_db - WAVELET_DB_FLOOR
        picture = np.where(np.isfinite(level), level, bottom)[:, ::-1]
        self._image.setImage(picture, autoLevels=False,
                             levels=(bottom, self._top_db))
        self._image.setRect(QRectF(t[0], self._y0, len(t) * dt,
                                   self._y1 - self._y0))
        change = np.flatnonzero(np.diff(labels)) + 1
        x = np.repeat(t[change], 2)
        y = np.tile([self._y0, self._y1], change.size)
        self._edges.setData(x, y, connect="pairs")
        return level

    # ------------------------------------------------------------------
    #  Mouse: read out time, tissue and frequency (also while frozen)
    # ------------------------------------------------------------------
    def _on_mouse(self, event):
        pos = event[0]
        plot = next((p for p in (self._p1, self._p2) if p.isVisible()
                     and p.getViewBox().sceneBoundingRect().contains(pos)), None)
        if plot is None or self._shown is None:
            self._leave()
            return
        point = plot.getViewBox().mapSceneToView(pos)
        now, first, labels, level = self._shown
        i = int((point.x() * self._rate + now) / self._hop) - first
        if not 0 <= i < labels.size:
            self._leave()
            return
        text = (f"{point.x() + now / self._rate:.2f} s   "
                f"{style.tissue_name(labels[i])}")
        if plot is self._p2 and level is not None:
            freqs = self._wavelet.frequencies
            j = int(np.argmin(np.abs(np.log10(freqs) - point.y())))
            text += f"   {freqs[j]:.0f} Hz"
            if np.isfinite(level[i, j]):
                text += f"   {level[i, j]:.0f} dB"
        for line in (self._hover1, self._hover2):
            line.setPos(point.x())
            line.show()
        view = self._p2 if self._p2.isVisible() else self._p1
        if self._note.scene() is None or self._note.getViewBox() is not \
                view.getViewBox():
            view.addItem(self._note, ignoreBounds=True)
        self._note.setText(text)
        (x0, _), (_, y1) = view.viewRange()
        self._note.setPos(x0 + 0.01 * VIEW_SEC, y1)
        self._note.show()

    def _leave(self):
        for item in (self._hover1, self._hover2, self._note):
            item.hide()

    def leaveEvent(self, event):
        self._leave()
        super().leaveEvent(event)

"""The live timeline: one time axis for everything.

    strip   "Desired": the labels of a person (only while labeling, or if a replayed
            recording has labels). A red line below them = the method is wrong there
    top     the signal, drawn in the color of the tissue the method has found
    bottom  the Morse-wavelet picture

The plots are cut into the same columns (WAVELET_COL_MS wide), and a column
always means the same samples in all of them. The right edge is the playhead: the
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
from PyQt6.QtWidgets import QGraphicsRectItem

import style
from config import (VIEW_MIN_RANGE, VIEW_SEC, VIEW_SPIKES, WAVELET_CMAP,
                    WAVELET_DB_FLOOR, WAVELET_FADE_DB_S, WAVELET_FREQ_LIMITS,
                    WAVELET_MIN_TOP_DB)
from scrolling_picture import ScrollingPicture
from tissue_methods import METHODS

AXIS_WIDTH = 58                       # same for all plots, so they line up
STRIP_HEIGHT = 32                     # of the labels
RED_LINE = 0.2                        # ... this part of it is for the red line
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


class TimelineView(pg.GraphicsLayoutWidget):
    def __init__(self, store, tissue, wavelet, marks, desired=lambda first, last: ()):
        """store: the signal to draw. marks(first, last): the marks in there.
        desired(first, last): the labels in there, as (tissue, first, last + 1)."""
        super().__init__()
        self._store, self._tissue, self._wavelet = store, tissue, wavelet
        self._marks, self._desired = marks, desired
        self.wrong = []                       # stretches in which the method is wrong:
        #                                       [(first sample, last + 1), ...]
        self._rate = store.rate
        self._hop = wavelet.hop                         # samples per column
        self._cols = int(VIEW_SEC * self._rate / self._hop) + 2
        self.setBackground(style.SURFACE)
        self.ci.layout.setContentsMargins(0, 8, 0, 0)    # room for the top number
        self.ci.layout.setVerticalSpacing(6)

        self._build_signal_plot()
        self._build_wavelet_plot()
        self._build_strip()
        self.ci.layout.setRowStretchFactor(1, 2)
        self.ci.layout.setRowStretchFactor(2, 3)
        self.show_labels(False)

        # min / max of the signal per column, kept while visible
        self._size = self._cols + 8
        self._low = np.zeros(self._size, dtype=np.float32)
        self._high = np.zeros(self._size, dtype=np.float32)
        self._next = 0
        self._top_db = WAVELET_MIN_TOP_DB
        self._shown = None                    # what is on screen, for the hover
        self._held = {}                       # frozen: the tissues of every method
        self._mouse = pg.SignalProxy(self.scene().sigMouseMoved, rateLimit=30,
                                     slot=self._on_mouse)

    # ------------------------------------------------------------------
    #  Building the plots
    # ------------------------------------------------------------------
    def _build_signal_plot(self):
        p = self._p1 = self.addPlot(row=1, col=0)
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
        p = self._p2 = self.addPlot(row=2, col=0)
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

        self._picture = ScrollingPicture(
            self._cols, len(self._wavelet.frequencies), color_table(WAVELET_CMAP))
        p.addItem(self._picture, ignoreBounds=True)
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

    def _build_strip(self):
        p = self._p0 = self.addPlot(row=0, col=0)
        style.style_plot(p)
        p.hideAxis("bottom")
        p.getAxis("left").setWidth(AXIS_WIDTH)
        p.getAxis("left").setTicks([[(0.6, "Desired")]])
        p.getAxis("left").setStyle(tickLength=0)
        p.setMouseEnabled(x=False, y=False)
        p.hideButtons()
        p.setMenuEnabled(False)
        p.setXLink(self._p1)
        p.setYRange(0.0, 1.0, padding=0)
        self._boxes = []                               # one box with its text per label
        self._red = []                                 # ... and the red line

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

    def show_labels(self, on):
        self._p0.setVisible(on)
        self.ci.layout.setRowFixedHeight(0, STRIP_HEIGHT if on else 0)

    def show_wavelet(self, on):
        self._p2.setVisible(on)
        self.ci.layout.setRowStretchFactor(2, 3 if on else 0)
        self.ci.layout.setRowMaximumHeight(2, 1e6 if on else 0)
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
        self._update_envelope(first, last)
        level = None
        if self._p2.isVisible():
            level = self._draw_wavelet(first, last, now)
        self._draw_marks(first * self._hop, now)
        self._draw_strip(first * self._hop, now)
        self._draw_tissues(now, first, level, self._labels(first))

    def _labels(self, first, method=None):
        """Tissue label of every column."""
        cols = np.arange(first, first + self._cols)
        return self._tissue.labels_at(cols * self._hop + self._hop / 2.0, method)

    def hold(self):
        """The picture is frozen. The needle goes on, and perhaps a new session begins:
        keep what every method says about the moments on the screen. Returns the sample
        number at the right edge, or None if nothing was shown yet."""
        if self._shown is None:
            return None
        now, first, _, _ = self._shown
        self._held = {m: self._labels(first, m) for m in METHODS}
        return now

    def relabel(self):
        """Something about the labels has changed while the picture is frozen."""
        if self._shown is not None:
            now, first, _, _ = self._shown
            self._draw_strip(first * self._hop, now)

    def recolor(self):
        """Another method was chosen while the picture is frozen."""
        if self._shown is not None:
            now, first, _, level = self._shown
            self._draw_tissues(now, first, level, self._held[self._tissue.method])

    def _draw_tissues(self, now, first, level, labels):
        """Everything that depends on the tissue."""
        cols = np.arange(first, first + self._cols)
        dt = self._hop / self._rate
        t = (cols * self._hop - now) / self._rate     # left edges, 0 = now
        self._draw_signal(cols, t, dt, labels)
        change = np.flatnonzero(np.diff(labels)) + 1
        x = np.repeat(t[change], 2)
        self._edges.setData(x, np.tile([self._y0, self._y1], change.size),
                            connect="pairs")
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
        # a few loud pops may stick out, so that the rest stays readable
        self._fit_range(float(np.quantile(np.maximum(high, -low),
                                          1.0 - VIEW_SPIKES)))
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
        spots = [((x0 + x1) / 2.0, label, x1 - x0) for x0, x1, label in stretches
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
            x, label, wide = spots[i]
            text = self._tissue.name(label) or str(label)
            if wide < VIEW_SEC * (len(text) + 1) / 140.0:         # no room for a whole name
                text = text[:1]
            if showing != (label, text):
                tag.setText(text)
                tag.fill = pg.mkBrush(30, 30, 30, 220)
                tag.border = pg.mkPen(style.tissue_color(label), width=1.5)
                slot[1] = label, text
            tag.setPos(x, self._range * 0.98)
            tag.show()

    def _draw_marks(self, first, last):
        marks = (np.array(self._marks(first, last), float) - last) \
            / self._rate
        x = np.repeat(marks, 2)                     # 0 = now
        self._marks1.setData(
            x, np.tile([-self._range, self._range], marks.size), connect="pairs")
        self._marks2.setData(
            x, np.tile([self._y0, self._y1], marks.size), connect="pairs")
        self._mark_note.setVisible(marks.size > 0)
        if marks.size:                              # name the newest one
            self._mark_note.setPos(marks[-1], -self._range)

    def _draw_strip(self, first, last):
        """What a person says, in the same colors as the tissues below."""
        if not self._p0.isVisible():
            return
        parts = self._desired(first, last)
        while len(self._boxes) < len(parts):
            self._boxes.append((self._box(), pg.TextItem(anchor=(0.5, 0.5))))
            self._p0.addItem(self._boxes[-1][1], ignoreBounds=True)
        for i, (box, text) in enumerate(self._boxes):
            there = i < len(parts)
            box.setVisible(there)
            text.setVisible(there and parts[i][2] - parts[i][1] > 0.25 * self._rate)
            if there:
                tissue, a, b = parts[i]
                x0, x1 = (a - last) / self._rate, (b - last) / self._rate
                box.setRect(x0, RED_LINE + 0.08, x1 - x0, 1.0)
                box.setBrush(pg.mkBrush(style.tissue_color(tissue)))
                text.setText(f"T{tissue}", color="#FFFFFF")
                text.setPos((x0 + x1) / 2.0, 0.6)
        red = [(a, b) for a, b in self.wrong if b > first and a < last]
        while len(self._red) < len(red):
            self._red.append(self._box())
            self._red[-1].setBrush(pg.mkBrush(style.WRONG_COLOR))
        for i, box in enumerate(self._red):
            box.setVisible(i < len(red))
            if i < len(red):
                a, b = red[i]
                box.setRect((a - last) / self._rate, 0.0, (b - a) / self._rate, RED_LINE)

    def _box(self):
        box = QGraphicsRectItem()
        box.setPen(pg.mkPen(None))
        self._p0.addItem(box, ignoreBounds=True)
        return box

    def _draw_wavelet(self, first, last, now):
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
        self._picture.show_columns(
            level, first, self._top_db - WAVELET_DB_FLOOR, self._top_db,
            QRectF((first * self._hop - now) / self._rate, self._y0,
                   (last - first) * self._hop / self._rate, self._y1 - self._y0))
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
                f"{self._tissue.name(labels[i]) or style.tissue_name(labels[i])}")
        at = int(point.x() * self._rate + now)
        for tissue, _, _ in self._desired(at, at + 1):
            text += f"   (desired: T{tissue})"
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

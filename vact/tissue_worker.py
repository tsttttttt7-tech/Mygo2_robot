"""Background thread that runs the live tissue clustering.

    shared signal ─┬─> FeatureExtractor (sound) ─┬─> TissueMethods -> labels of all
                   └─> its slow part (force) ────┘                   four methods

It also translates between the tracker's 10 ms frames and sample numbers, so
the display can ask "which tissue was at this sample?" and get an answer that
lines up with the sound and the wavelet.
"""
import threading
import time

import numpy as np

from config import LAYER_BY_BUTTON, MAINS_HZ, TISSUE_METHOD
from tissue_features import FeatureExtractor, measure_frame_noise
from tissue_methods import METHODS, TissueMethods
from tissue_tracker import UNKNOWN


class TissueWorker(threading.Thread):
    CHUNK_SEC = 0.25        # largest piece handled at once
    STOP_SEC = 0.3          # a shorter stop of the needle is not a new insertion
    CUT_SHARE = 0.005       # a frame is useless if more of it was cut off than this

    def __init__(self, store, known=None):
        """known: tissues that VACT was taught (teach.py), None = it only numbers them."""
        super().__init__(daemon=True)
        self._store = store
        self._features = FeatureExtractor(store.rate)
        self.hop = self._features.hop
        self._window = self._features.window
        self._mains = int(round(store.rate / (MAINS_HZ or 50.0)))    # one period
        self._methods = TissueMethods(measure_frame_noise(store.rate),
                                      self.hop / store.rate, known=known)
        self._tracker = self._methods.va       # it leads the others
        if TISSUE_METHOD not in METHODS:
            raise ValueError(f"TISSUE_METHOD must be one of {METHODS}")
        self.method = TISSUE_METHOD    # whose tissues are shown? Can be changed at any
        #                                moment, all methods run all the time
        self._lock = threading.Lock()
        self._quit = threading.Event()
        self._start = store.count      # sample number of the first frame
        self._next = store.count       # next sample to analyse
        self._by_button = LAYER_BY_BUTTON      # is a press of BOOT a new layer?
        self._pressed = store.count    # presses before this sample were passed on
        self.busy_ms = 0.0             # smoothed computing time per frame

    # --- buttons ---------------------------------------------------------------
    def new_session(self):
        """Forget all tissues and learn quiet again, starting now."""
        with self._lock:
            self._features.reset()
            self._methods.reset()
            self._start = self._next = self._pressed = self._store.count

    def relearn_quiet(self):
        """Learn quiet again from the next moments; the tissues stay."""
        with self._lock:
            self._methods.relearn_quiet()

    def find_layers(self, on):
        """May the tissue change inside one insertion? (from now on)"""
        with self._lock:
            self._methods.find_layers(on)

    def button_is_layer(self, on):
        """Does the BOOT button tell where a new layer begins? (from now on)"""
        with self._lock:
            self._by_button = bool(on)

    def stop(self):
        self._quit.set()

    # --- results ----------------------------------------------------------------
    @property
    def session_start(self):
        """Sample number at which the tissues began to be numbered."""
        return self._start

    def _frame_of(self, samples):
        """Frame whose sound is centred at these samples. A frame looks at
        TISSUE_WINDOW_MS of sound that ends with the frame, so its centre lies
        a little before the frame itself."""
        centre0 = self._start + self.hop - self._window / 2.0
        return np.floor((np.asarray(samples) - centre0) / self.hop + 0.5
                        ).astype(int)

    def labels_at(self, samples, method=None):
        """Tissue label at each sample number: -1 not analysed (yet), 0 quiet,
        1.. tissue number. method: None = the one chosen in the window."""
        with self._lock:
            labels = self._methods.labels(method or self.method)
            i = self._frame_of(samples)
            ok = (i >= 0) & (i < labels.size)
            out = np.full(i.shape, UNKNOWN, dtype=int)
            out[ok] = labels[i[ok]]
        return out

    def status(self, method=None):
        """What the tissue panel shows: (ready, tissues) where tissues maps
        number -> (seconds in contact, number of insertions)."""
        method = method or self.method
        with self._lock:
            ready = self._tracker.ready
            labels = self._methods.labels(method)
            frames = np.bincount(labels[labels > 0], minlength=1)
            insertions = self._methods.insertions(method)
        sec = self.hop / self._store.rate
        times, before, ended = {}, None, 0
        for number, first, last in insertions:
            if number != before or (first - ended) * sec > self.STOP_SEC:
                times[number] = times.get(number, 0) + 1
            before, ended = number, last
        return ready, {int(n): (float(frames[n] * sec), times.get(n, 0))
                       for n in np.flatnonzero(frames)}

    def name(self, number, method=None):
        """What this tissue is called, if VACT was taught it. Otherwise ""."""
        known = self._methods.known
        if number > 0 and known is not None and (method or self.method) == "vact":
            return (known.names + ["Something new"])[min(number - 1, len(known.names))]
        return ""

    def segments(self, first, last, method=None):
        """Stretches with one label between two sample numbers, for Save:
        list of (label, first sample, last sample + 1)."""
        with self._lock:
            labels = self._methods.labels(method or self.method).copy()
        edge = self._start + np.arange(labels.size + 1) * self.hop \
            + self.hop / 2.0 - self._window / 2.0
        change = np.flatnonzero(np.diff(labels)) + 1
        out = []
        for a, b in zip(np.r_[0, change], np.r_[change, labels.size]):
            lo, hi = max(edge[a], first), min(edge[b], last)
            if labels.size and hi > lo and labels[a] != UNKNOWN:
                out.append((int(labels[a]), int(lo), int(hi)))
        return out

    def _averages(self, read, length, n):
        """For the next n frames: the average of `read` over the last `length`
        samples before the end of the frame."""
        end = self._start + (self._tracker.frame + 1) * self.hop
        x = read(end - length, end + (n - 1) * self.hop)
        return [x[i * self.hop:i * self.hop + length].mean() for i in range(n)]

    def _cut_off(self, n):
        """For the next n frames: was the converter at its limit in there?"""
        return [bool(share > self.CUT_SHARE) for share in
                self._averages(self._store.read_cut, self._window, n)]

    def _slow(self, n):
        """For the next n frames: the slow part of the signal, that is its average
        over one period of the mains (no hum is left then). None = not known."""
        return [None if np.isnan(v) else float(v) for v in
                self._averages(self._store.read_slow, self._mains, n)]

    def _pass_on_presses(self, last):
        """Tell the tracker about the presses of the button before sample `last`."""
        presses = self._store.marks(self._pressed, last)
        if presses:
            self._pressed = presses[-1] + 1
            if self._by_button:
                for frame in self._frame_of(presses):
                    self._methods.press(frame)

    # --- thread -----------------------------------------------------------------
    def run(self):
        most = int(self.CHUNK_SEC * self._store.rate)
        while not self._quit.is_set():
            self._store.wait_beyond(self._next + self.hop - 1, 0.1)
            with self._lock:
                n = min(self._store.count - self._next, most)
                if n < self.hop:
                    continue
                t0 = time.perf_counter()
                rows = self._features.process(
                    self._store.read(self._next, self._next + n))
                n_rows = len(rows)
                self._pass_on_presses(self._next + n)
                for row, lost, slow in zip(rows, self._cut_off(n_rows),
                                           self._slow(n_rows)):
                    self._methods.step(row, lost, slow)
                self._next += n
                spent = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))
                self.busy_ms += 0.05 * (spent - self.busy_ms)

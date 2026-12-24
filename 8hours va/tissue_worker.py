"""Background thread that runs the live tissue clustering.

    shared signal -> FeatureExtractor -> TissueTracker -> labels

It also translates between the tracker's 10 ms frames and sample numbers, so
the display can ask "which tissue was at this sample?" and get an answer that
lines up with the sound and the wavelet.
"""
import threading
import time

import numpy as np

from tissue_features import FeatureExtractor, measure_frame_noise
from tissue_tracker import UNKNOWN, TissueTracker


class TissueWorker(threading.Thread):
    CHUNK_SEC = 0.25        # largest piece handled at once
    STOP_SEC = 0.3          # a shorter stop of the needle is not a new insertion

    def __init__(self, store):
        super().__init__(daemon=True)
        self._store = store
        self._features = FeatureExtractor(store.rate)
        self.hop = self._features.hop
        self._window = self._features.window
        self._tracker = TissueTracker(measure_frame_noise(store.rate),
                                      self.hop / store.rate)
        self._lock = threading.Lock()
        self._quit = threading.Event()
        self._start = store.count      # sample number of the first frame
        self._next = store.count       # next sample to analyse
        self.busy_ms = 0.0             # smoothed computing time per frame

    # --- buttons ---------------------------------------------------------------
    def new_session(self):
        """Forget all tissues and learn quiet again, starting now."""
        with self._lock:
            self._features.reset()
            self._tracker.reset()
            self._start = self._next = self._store.count

    def relearn_quiet(self):
        """Learn quiet again from the next moments; the tissues stay."""
        with self._lock:
            self._tracker.relearn_quiet()

    def find_layers(self, on):
        """May the tissue change inside one insertion? (from now on)"""
        with self._lock:
            self._tracker.find_layers = bool(on)

    def sensitivity(self, level):
        """-3 = far fewer tissues ... +3 = far more; regroups everything."""
        with self._lock:
            self._tracker.set_sensitivity(level)

    def hearing(self, level):
        """-3 = only very clear contact ... +3 = very faint contact, too (from
        now on)."""
        with self._lock:
            self._tracker.set_hearing(level)

    def stop(self):
        self._quit.set()

    # --- results ----------------------------------------------------------------
    def _frame_of(self, samples):
        """Frame whose sound is centred at these samples. A frame looks at
        TISSUE_WINDOW_MS of sound that ends with the frame, so its centre lies
        a little before the frame itself."""
        centre0 = self._start + self.hop - self._window / 2.0
        return np.floor((np.asarray(samples) - centre0) / self.hop + 0.5
                        ).astype(int)

    def labels_at(self, samples):
        """Tissue label at each sample number: -1 not analysed (yet), 0 quiet,
        1.. tissue number."""
        with self._lock:
            labels = self._tracker.labels
            i = self._frame_of(samples)
            ok = (i >= 0) & (i < labels.size)
            out = np.full(i.shape, UNKNOWN, dtype=int)
            out[ok] = labels[i[ok]]
        return out

    def status(self):
        """What the tissue panel shows: (ready, tissues) where tissues maps
        number -> (seconds in contact, number of insertions)."""
        with self._lock:
            ready = self._tracker.ready
            labels = self._tracker.labels
            frames = np.bincount(labels[labels > 0], minlength=1)
            insertions = self._tracker.insertions
        sec = self.hop / self._store.rate
        times, before, ended = {}, None, 0
        for number, first, last in insertions:
            if number != before or (first - ended) * sec > self.STOP_SEC:
                times[number] = times.get(number, 0) + 1
            before, ended = number, last
        return ready, {int(n): (float(frames[n] * sec), times.get(n, 0))
                       for n in np.flatnonzero(frames)}

    def segments(self, first, last):
        """Stretches with one label between two sample numbers, for Save:
        list of (label, first sample, last sample + 1)."""
        with self._lock:
            labels = self._tracker.labels.copy()
        edge = self._start + np.arange(labels.size + 1) * self.hop \
            + self.hop / 2.0 - self._window / 2.0
        change = np.flatnonzero(np.diff(labels)) + 1
        out = []
        for a, b in zip(np.r_[0, change], np.r_[change, labels.size]):
            lo, hi = max(edge[a], first), min(edge[b], last)
            if labels.size and hi > lo and labels[a] != UNKNOWN:
                out.append((int(labels[a]), int(lo), int(hi)))
        return out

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
                for row in rows:
                    self._tracker.step(row)
                self._next += n
                spent = (time.perf_counter() - t0) * 1000.0 / max(1, len(rows))
                self.busy_ms += 0.05 * (spent - self.busy_ms)

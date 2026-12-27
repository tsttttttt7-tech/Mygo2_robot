"""Background thread that computes the live wavelet picture.

The picture is made of columns, each WAVELET_COL_MS wide. Column `c` always
covers samples c*hop .. (c+1)*hop-1 of the shared signal, so the display knows
exactly where to draw it. Each column is computed once and kept in a ring
buffer that is long enough for the visible time span.
"""
import threading

import numpy as np

from config import STORE_SEC, VIEW_SEC
from wavelet_math import StreamingMorseCWT


class WaveletWorker(threading.Thread):
    BATCH = 32          # columns per round (keeps the thread responsive)

    def __init__(self, store, seconds=VIEW_SEC + 2.0):
        super().__init__(daemon=True)
        self._store = store
        self._cwt = StreamingMorseCWT(fs=store.rate)
        self.hop = self._cwt.hop
        self.frequencies = self._cwt.frequencies            # descending Hz
        self._size = int(min(seconds, STORE_SEC) * store.rate / self.hop) + 1
        self._ring = np.full((self._size, len(self.frequencies)), np.nan,
                             dtype=np.float32)
        self._lock = threading.Lock()
        self._next = 0                      # first column not computed yet
        self._epoch = 0                     # +1 at every restart
        self._running = threading.Event()   # set = compute, clear = idle
        self._quit = threading.Event()

    # --- on / off -----------------------------------------------------------
    @property
    def enabled(self):
        return self._running.is_set()

    @enabled.setter
    def enabled(self, on):
        if on and not self._running.is_set():
            with self._lock:                # refill the visible past as well
                newest = self._cwt.last_ready_column(self._store.count)
                self._next = max(0, newest - self._size + 1)
                self._ring[:] = np.nan
                self._epoch += 1
            self._running.set()
        elif not on:
            self._running.clear()

    def stop(self):
        self._quit.set()
        self._running.set()                 # wake it up so it can end

    # --- result ---------------------------------------------------------------
    def read(self, first, last):
        """Columns first..last-1 in dB, shape (columns, frequencies).
        NaN where a column is not computed yet or no longer kept."""
        out = np.full((max(0, last - first), len(self.frequencies)), np.nan,
                      dtype=np.float32)
        with self._lock:
            a = max(first, self._next - self._size, 0)
            b = min(last, self._next)
            if b > a:
                out[a - first:b - first] = self._ring[np.arange(a, b) % self._size]
        return out

    # --- thread ---------------------------------------------------------------
    def run(self):
        while not self._quit.is_set():
            self._running.wait()
            if self._quit.is_set():
                return
            with self._lock:
                epoch, first = self._epoch, self._next
            count = self._store.count
            ready = self._cwt.last_ready_column(count)
            if ready <= first:
                self._store.wait_beyond(count, 0.1)
                continue
            # if the computer cannot keep up, skip ahead instead of lagging
            first = max(first, ready - self._size + 1)
            last = min(ready, first + self.BATCH)
            power = self._cwt.columns(self._store.read, first, last)
            level = 10.0 * np.log10(np.maximum(power, 1e-14))
            with self._lock:
                if self._epoch == epoch:    # not restarted in the meantime
                    self._ring[np.arange(first, last) % self._size] = level
                    self._next = last

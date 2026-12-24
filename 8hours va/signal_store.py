"""The one shared copy of the live signal, addressed by SAMPLE NUMBER.

Why this file exists: sound, waveform, wavelet and tissue labels can only be
in sync if they all talk about the same sample. So the needle writes into this
store, and everything else (speaker, plots, wavelet, classifier, Save) reads
from it by sample number. Nobody keeps a private copy of the signal.

    sample 0            = first sample that arrived
    store.count         = how many samples have arrived so far
    store.read(a, b)    = samples a .. b-1  (0.0 where there is no data)

`Playhead` answers the question "which sample is NOW?" for the whole screen.
"""
import threading
import time

import numpy as np

from config import SAMPLE_RATE, STORE_SEC, VIEW_DELAY_MS


class SignalStore:
    """A ring buffer of the last STORE_SEC seconds, plus the complete signal
    while recording."""

    def __init__(self, seconds=STORE_SEC, rate=SAMPLE_RATE):
        self.rate = rate
        self._cap = int(seconds * rate)
        self._buf = np.zeros(self._cap, dtype=np.float32)
        self._lock = threading.Lock()
        self._arrived = threading.Condition(self._lock)
        self.count = 0                       # samples received so far

        self.source = None    # name of the only source allowed to write, or None
        self.writer = None    # name of the source that wrote last
        self._marks = []      # sample numbers of BOOT-button presses

        self.recording = False
        self._rec, self._raw = [], []
        self.recorded_samples = 0
        self.rec_start = 0                   # sample number where Record began

    def write(self, data, source=None, raw=None):
        """Append samples. `raw`: the original ADC codes of the same moment,
        only kept while recording. Returns the number of the first sample, or
        None if this source is not allowed to write now (while a WAV is being
        replayed, the needle must not write in between)."""
        if self.source is not None and source != self.source:
            return None
        chunk = np.asarray(data, dtype=np.float32).ravel()
        if chunk.size == 0:
            return None
        self.writer = source
        # a broken packet must never poison the filters further down
        if not np.isfinite(chunk).all():
            chunk = np.nan_to_num(chunk, nan=0.0, posinf=0.0, neginf=0.0)
        with self._lock:
            if self.recording:
                self._rec.append(chunk.copy())
                self.recorded_samples += chunk.size
                if raw is not None:
                    self._raw.append(np.array(raw))
            first = self.count
            tail = chunk[-self._cap:]
            i = (self.count + chunk.size - tail.size) % self._cap
            n = min(tail.size, self._cap - i)
            self._buf[i:i + n] = tail[:n]
            self._buf[:tail.size - n] = tail[n:]
            self.count += chunk.size
            self._arrived.notify_all()
        return first

    def wait_beyond(self, count, timeout):
        """Sleep until more than `count` samples have arrived (or `timeout`
        seconds have passed). Lets the workers react at once without polling."""
        with self._arrived:
            if self.count <= count:
                self._arrived.wait(timeout)
            return self.count

    def read(self, start, stop):
        """Samples start..stop-1 as float32. Anything not in the store (not
        arrived yet, or older than STORE_SEC) comes back as 0.0."""
        start, stop = int(start), int(stop)
        out = np.zeros(max(0, stop - start), dtype=np.float32)
        with self._lock:
            a = max(start, self.count - self._cap, 0)
            b = min(stop, self.count)
            if b > a:
                i, n = a % self._cap, b - a
                first = min(n, self._cap - i)
                out[a - start:a - start + first] = self._buf[i:i + first]
                out[a - start + first:b - start] = self._buf[:n - first]
        return out

    # --- marks --------------------------------------------------------------
    def add_mark(self, sample):
        with self._lock:
            self._marks = (self._marks + [int(sample)])[-10000:]

    def marks(self, first, last):
        with self._lock:
            return [m for m in self._marks if first <= m < last]

    # --- recording (for Save) -------------------------------------------------
    def start_recording(self):
        with self._lock:
            self._rec, self._raw = [], []
            self.recorded_samples = 0
            self.rec_start = self.count
            self.recording = True

    def stop_recording(self):
        with self._lock:
            self.recording = False

    def get_recording(self):
        with self._lock:
            if not self._rec:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._rec)

    def get_raw_recording(self):
        """The untouched ADC codes of the recording, or None (WAV replay)."""
        with self._lock:
            return np.concatenate(self._raw) if self._raw else None


class Playhead:
    """The sample that is "now" - the right edge of every plot.

    Sound ON : the sample that is leaving the speaker at this moment.
    Sound OFF: a smooth clock running VIEW_DELAY_MS behind the newest sample.
               (Data arrives in small bursts, so following the newest sample
               directly would make the picture jerk.)
    """

    def __init__(self, store, player=None, delay_ms=VIEW_DELAY_MS):
        self._store = store
        self._player = player
        self._delay = delay_ms / 1000.0 * store.rate
        self._pos = None
        self._t = None

    def reset(self):
        self._pos = None

    def now(self, clock=time.monotonic):
        t = clock()
        audible = self._player.audible_position() if self._player else None
        if audible is not None:
            self._pos, self._t = audible, t
            return audible
        target = self._store.count - self._delay
        if self._pos is None or self._t is None:
            self._pos = target
        else:
            dt = t - self._t
            pos = self._pos + dt * self._store.rate
            err = target - pos
            if abs(err) > 0.3 * self._store.rate:   # stream paused / restarted
                pos = target
            else:                                    # gentle steering, no jumps
                pos += err * min(1.0, dt / 0.5)
            # never show the future
            self._pos = min(pos, float(self._store.count))
        self._t = t
        return self._pos

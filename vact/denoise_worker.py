"""Background thread that fills the store with what you see and hear.

    store (what the clustering works with) -> denoiser -> clean store

Both stores use the same sample numbers, so picture, sound and tissue colors
stay in step. With "off", the samples are simply copied.

When is it quiet, so that the denoiser may learn the static? The clustering
knows. It needs a moment to be sure that a contact has begun, therefore a piece
of sound is learned only WAIT_SEC later. When another method is chosen in the
window, it learns from the quiet moments that are still in the store, so it
works at once.
"""
import threading
from collections import deque

import numpy as np

from config import DENOISE_METHOD
from denoise import make_denoiser


class DenoiseWorker(threading.Thread):
    WAIT_SEC = 0.3
    MOST_SEC = 0.25                 # largest piece handled at once
    LEARN_SEC = 1.5                 # a new method learns from so much quiet ...
    LOOK_BACK_SEC = 20.0            # ... that is not older than this

    def __init__(self, store, clean, tissue):
        super().__init__(daemon=True)
        self._store, self._clean, self._tissue = store, clean, tissue
        self._wait = int(self.WAIT_SEC * store.rate)
        self._lock = threading.Lock()
        self._quit = threading.Event()
        self._choose(DENOISE_METHOD)

    # --- buttons ---------------------------------------------------------------
    @property
    def method(self):
        """"wavelet", "gate", "wiener" or "off"."""
        return self._method

    @method.setter
    def method(self, name):
        with self._lock:
            self._choose(name)

    def forget(self):
        """Another source: its static has to be learned from nothing."""
        with self._lock:
            if self._denoiser:
                self._denoiser.forget()
            self._begin()

    def stop(self):
        self._quit.set()

    # --- thread -----------------------------------------------------------------
    def _choose(self, name):
        self._method = name
        self._denoiser = None if name == "off" \
            else make_denoiser(name, self._store.rate)
        if self._denoiser and self._store.count:
            self._learn_past()
        self._begin()

    def _begin(self):
        """(Re)start a little before the first sample still missing, so that the
        overlapping pieces are complete there."""
        self._next = self._clean.count            # next sample to put in
        if self._denoiser:
            self._denoiser.restart()
            self._next -= 2 * self._denoiser.window
        self._not_learned = deque()               # (middle of the piece, facts)

    def run(self):
        while not self._quit.is_set():
            hop = self._denoiser.hop if self._denoiser else 1
            self._store.wait_beyond(self._next + hop - 1, 0.1)
            with self._lock:
                if self._denoiser:
                    self._denoise()
                else:
                    self._copy()

    def _copy(self):
        a = self._clean.count
        b = min(self._store.count, a + int(self.MOST_SEC * self._store.rate))
        if b > a:
            self._write(self._store.read(a, b))
        self._next = self._clean.count

    def _denoise(self):
        it = self._denoiser
        n = min((self._store.count - self._next) // it.hop,
                int(self.MOST_SEC * self._store.rate / it.hop))
        if n <= 0:
            return
        out, facts = it.process(
            self._store.read(self._next, self._next + n * it.hop))
        begin = self._next - it.lag                # number of the first sample
        self._next += n * it.hop
        out = out[max(0, self._clean.count - begin):]
        if out.size:
            self._write(out)
        middle = begin + it.window // 2
        self._not_learned.extend(
            (middle + i * it.hop, row) for i, row in enumerate(facts))
        self._learn_quiet()

    def _learn_quiet(self):
        """Show the denoiser the pieces that are old enough and were quiet."""
        ready = []
        while self._not_learned and self._not_learned[0][0] \
                < self._store.count - self._wait:
            ready.append(self._not_learned.popleft())
        if ready:
            quiet = self._denoiser.may_learn(
                self._is_quiet, [middle for middle, _ in ready])
            if quiet.any():
                self._denoiser.learn(np.stack([facts for _, facts in ready])[quiet])

    def _is_quiet(self, samples):
        return np.asarray(self._tissue.labels_at(samples, "va")) == 0

    def _learn_past(self):
        """Learn from the last quiet moments, newest first."""
        it, count = self._denoiser, self._store.count
        n = 16                                     # pieces looked at together
        size = it.lag + n * it.hop
        left = int(self.LEARN_SEC * self._store.rate / it.hop)
        end = count - self._wait
        first = max(0, count - int(self.LOOK_BACK_SEC * self._store.rate))
        while left > 0 and end - size >= first:
            middles = end - size + it.window // 2 + it.hop * np.arange(n)
            if it.may_learn(self._is_quiet, middles).all():
                it.restart()
                sound = self._store.read(end - size, end)
                facts = it.process(sound)[1][it.lag // it.hop:]
                it.learn(facts)
                left -= n
            end -= size

    def _write(self, samples):
        self._clean.write(samples)
        self._clean.writer = self._store.writer

"""The volume sets itself (check box "Auto" next to the gain slider).

One tissue can be a hundred times fainter than the next one, and a pop is much
louder than both. A fixed volume is therefore always wrong for something. So the
volume follows three simple rules:

  1. The louder moments of the last seconds are brought to AUDIO_LOUD_DB.
  2. Only sounds that stick out of the background are used for that. So nothing
     changes while the needle is in the air, and static is never turned up.
  3. Sound is played a little late (VIEW_DELAY_MS), so the program already knows
     what comes next: before a loud moment the volume goes down in time.

It changes only what you hear, never the analysis or the saved signal.
"""
from collections import deque

import numpy as np

from config import (AUDIO_GAIN_DB, AUDIO_GAIN_LIMITS_DB, AUDIO_LOUD_DB,
                    AUDIO_MOST_DB, AUDIO_REMEMBER_SEC, AUDIO_RISE_DB_S,
                    AUDIO_STICKS_OUT_DB, VIEW_DELAY_MS)

PIECE_SEC = 0.05            # loudness is measured in pieces of this length
LOUDER = 80                 # "the louder moments": this percentile of the pieces
CALM_RISE_DB_S = 0.5        # how fast the background may become louder
ENOUGH = 4                  # so many pieces are needed before anything changes


class AutoVolume:
    def __init__(self, rate):
        self._rate = rate
        self._piece = max(1, int(PIECE_SEC * rate))
        self.forget()

    def forget(self):
        """Another source: start again with the standard volume."""
        self.gain_db = AUDIO_GAIN_DB
        self._next = None                    # first sample not measured yet
        self._calm = None                    # loudness of the background (dB)
        self._loud = deque(maxlen=max(ENOUGH, int(AUDIO_REMEMBER_SEC / PIECE_SEC)))
        self._coming = deque(maxlen=2 + int(VIEW_DELAY_MS / 1000.0 / PIECE_SEC))
        self._want = AUDIO_GAIN_DB

    def _measure(self, x):
        level = 10.0 * np.log10(np.mean(np.square(x, dtype=float)) + 1e-12)
        self._coming.append(level)
        if self._calm is None:
            self._calm = level
        self._calm = min(level, self._calm + CALM_RISE_DB_S * PIECE_SEC)
        if level > self._calm + AUDIO_STICKS_OUT_DB:
            self._loud.append(level)

    def follow(self, store, seconds):
        """Call this for every block of `seconds`. Returns the volume (dB) at its
        end."""
        newest = store.count
        if self._next is None or not 0 <= newest - self._next <= self._rate:
            self._next = max(0, newest - self._piece)       # start, or a jump
        while self._next + self._piece <= newest:
            self._measure(store.read(self._next, self._next + self._piece))
            self._next += self._piece
            if len(self._loud) >= ENOUGH:
                self._want = AUDIO_LOUD_DB - float(np.percentile(self._loud, LOUDER))
        low, high = AUDIO_GAIN_LIMITS_DB
        want = min(max(self._want, low), high)
        if self._coming and high > low:
            want = min(want, max(low, AUDIO_MOST_DB - max(self._coming)))
        # down at once, up slowly
        self.gain_db += min(want - self.gain_db, AUDIO_RISE_DB_S * seconds)
        return self.gain_db

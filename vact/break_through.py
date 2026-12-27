"""Step 3 of tissue clustering: did the needle BREAK THROUGH into a new layer?

When a needle goes from one layer into the next, one often hears it: first the
layer in front of the needle is only pressed (silence), then it gives way with a
"pop". So a pop after silence is a sign of a new layer - for materials such as
rubber or sponge, which make hardly any sound themselves, it is the only sign.

    loudness   how far a moment sticks out of the quiet (dB, above BREAK_MIN_HZ)
    jump       how much louder a pop is than the loudest moment of the last
               BREAK_SILENCE_MS before it
    proof      0 below BREAK_JUMP_DB, then BREAK_PER_DB for every dB more, at
               most BREAK_MOST

The proof is added to what the SOUND of the two sides says (tissue_tracker.py). A
pop alone is not enough for a new layer if both sides sound very much alike.
Crackling has pops, too, but no silence before them.
"""
import math

import numpy as np

SEE_FRAMES = 3               # a pop is judged when it is so many frames old


class BreakThrough:
    def __init__(self, settings, frame_sec, band_hz):
        """band_hz: the middle of every frequency band."""
        s = self._s = settings
        self._high = band_hz > s["BREAK_MIN_HZ"]
        self._silence = int(round(s["BREAK_SILENCE_MS"] / 1000.0 / frame_sec))
        self.reset()

    def reset(self):
        self.loud = np.zeros(4096, dtype=np.float32)     # loudness of every frame
        self.proof = np.zeros(4096, dtype=np.float32)    # proof of a break-through

    def step(self, t, levels, quiet, cut_off, look):
        """Frame number t. levels: its sound (dB per band), quiet: usual power of
        the quiet (same bands), look: is a break-through possible at all?"""
        s = self._s
        while t + 1 >= self.loud.size:
            self.loud = np.concatenate([self.loud, np.zeros_like(self.loud)])
            self.proof = np.concatenate([self.proof, np.zeros_like(self.proof)])
        over = 10.0 ** (levels / 10.0) / quiet - s["TISSUE_GATE_OVER"]
        self.loud[t] = 0.0 if cut_off else 10.0 * math.log10(
            1.0 + np.maximum(over, 0.0)[self._high].mean())
        a = t - SEE_FRAMES
        if look and a > self._silence // 2:
            pop = self.loud[a:t + 1].max()
            before = self.loud[max(0, a - self._silence):a].max()
            jump = pop - before
            if pop >= s["BREAK_LEAST_DB"] and jump > s["BREAK_JUMP_DB"]:
                silent = 1.0 - (before - s["BREAK_SILENT_DB"]) / 10.0
                self.proof[a] = min(max(silent, 0.0), 1.0) * min(
                    s["BREAK_PER_DB"] * (jump - s["BREAK_JUMP_DB"]), s["BREAK_MOST"])

    def found(self, first, last):
        """Frames first..last-1 at which a break-through is possible."""
        last = min(last, self.proof.size)
        return first + np.flatnonzero(self.proof[first:max(first, last)] > 0.0)

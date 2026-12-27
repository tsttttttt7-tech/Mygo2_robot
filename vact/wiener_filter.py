"""Wiener filter: every frequency is turned down by as much static as it holds.

For every short piece of sound (WIENER_WINDOW_MS) and every frequency:

    clean = what is louder than WIENER_OVER x static, compared with static
            (averaged with the piece before, so that it does not flicker)

    gain  = clean / (clean + 1)              (never below WIENER_DB)

Unlike the gate it knows no "open" and "closed": half static, half sound gives
a gain of one half. WIENER_MEMORY says how much the piece before counts ("decision
directed", Ephraim and Malah 1984).
"""
import numpy as np

from config import (SAMPLE_RATE, WIENER_DB, WIENER_MEMORY, WIENER_OVER,
                    WIENER_WINDOW_MS)
from denoise import Denoiser


class WienerFilter(Denoiser):
    def __init__(self, rate=SAMPLE_RATE):
        super().__init__(rate, WIENER_WINDOW_MS, WIENER_DB)

    def _start(self):
        self._last = 0.0                           # clean power of the last piece

    def _look(self, z):
        power = z.real ** 2 + z.imag ** 2
        return power, power

    def _clean(self, z, power):
        loud = power / (WIENER_OVER * self.static + 1e-30)
        gain = np.empty_like(loud)
        for i in range(len(loud)):
            clean = WIENER_MEMORY * self._last \
                + (1.0 - WIENER_MEMORY) * np.maximum(loud[i] - 1.0, 0.0)
            gain[i] = clean / (clean + 1.0)
            self._last = gain[i] ** 2 * loud[i]
        return z * np.maximum(gain, self._floor)

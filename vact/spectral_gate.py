"""Spectral gating: turns down everything that is not louder than static.

For every short piece of sound (GATE_WINDOW_MS) and every frequency:

    clearly louder than static (GATE_OPEN_DB)  ->  passes unchanged
    not louder                                 ->  turned down by GATE_DB

Neighbouring frequencies open and close together (GATE_SMOOTH_HZ), and the gate
opens at once but closes slowly (GATE_RELEASE_MS). Without this, single
frequencies would pop in and out all the time ("musical noise").

What no gate can do: a disturbance that is there only while the needle touches
(hum carried by the hand, a table that vibrates) is louder than the static in
the air, so it passes. Mains hum is therefore removed before (hum_filter.py), and
so is the static of the converter (static_filter.py).

The clustering has a gate of its own, on its 26 bands (tissue_tracker.py).
"""
import numpy as np
from scipy.ndimage import convolve1d

from config import (GATE_DB, GATE_MOST, GATE_OPEN_DB, GATE_RELEASE_MS,
                    GATE_SMOOTH_HZ, GATE_SOME, GATE_WINDOW_MS, SAMPLE_RATE)
from denoise import Denoiser


class SpectralGate(Denoiser):
    def __init__(self, rate=SAMPLE_RATE):
        super().__init__(rate, GATE_WINDOW_MS, GATE_DB)
        self._open = 10.0 ** (GATE_OPEN_DB / 10.0)
        step = 1000.0 * self.hop / rate
        self._fall = float(np.exp(-step / max(GATE_RELEASE_MS, 0.1)))
        width = max(1, int(round(GATE_SMOOTH_HZ * self.window / rate)))
        up = np.arange(1, 2 * width)
        near = np.minimum(up, up[::-1])            # a triangle
        self._near = near / near.sum()

    def _start(self):
        self._gain = 0.0                           # of the last piece

    def _look(self, z):
        power = z.real ** 2 + z.imag ** 2
        return power, power

    def _clean(self, z, power):
        loud = (power > self._open * self.static).astype(np.float32)
        around = convolve1d(loud, self._near, axis=1, mode="nearest")
        gain = np.clip((around - GATE_SOME) / (GATE_MOST - GATE_SOME), 0.0, 1.0)
        for i in range(len(gain)):
            gain[i] = np.maximum(gain[i], self._gain * self._fall)
            self._gain = gain[i]
        return z * (self._floor + (1.0 - self._floor) * gain)

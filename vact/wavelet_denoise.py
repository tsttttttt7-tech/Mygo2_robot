"""Wavelet denoising with blocks: the standard method of the platform.

Every piece of sound (WDENOISE_WINDOW_MS) is split into wavelet bands: narrow
ones for low notes, wide ones for high notes. A wide band can follow a crackle
of 1 ms, a narrow one separates low notes from each other. Every band has its
own course of time inside the piece.

For every band and every moment, two blocks of time are compared with static:

    short block (WDENOISE_SHORT_MS)   finds single crackles
    long block  (WDENOISE_LONG_MS)    finds soft, steady friction

Static itself flickers, in short blocks more than in long ones. While the
needle is in the air, both flickers are measured (they are never taken to be
smaller than those of perfectly even noise). So it is known how loud static
gets by chance:

    limit = static x (1 + WDENOISE_STRENGTH x flicker)

    gain  = 1 - limit / loudness of the block        (never below 0)

The bigger of the two gains is used. A block as loud as static vanishes, a block
ten times as loud stays almost as it is. (Block thresholding: Yu, Mallat and
Bacry 2008. The usual wavelet thresholding, which judges every single value,
was tried, too: it removes the crackle together with the static.)
"""
import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.ndimage import uniform_filter1d

from config import (SAMPLE_RATE, WDENOISE_DB, WDENOISE_LONG_MS, WDENOISE_MIN_HZ,
                    WDENOISE_SHORT_MS, WDENOISE_STRENGTH, WDENOISE_VPO,
                    WDENOISE_WINDOW_MS)
from denoise import Denoiser


class WaveletDenoiser(Denoiser):
    KNOCK = np.array([[6.0], [36.0], [36.0]])      # for loudness, 2 x loudness^2
    _even = {}              # flicker of perfectly even noise, for each rate

    def __init__(self, rate=SAMPLE_RATE):
        window = int(round(rate * WDENOISE_WINDOW_MS / 1000.0 / self.PARTS)
                     ) * self.PARTS
        self._make_bands(np.fft.rfftfreq(window, 1.0 / rate))
        # how strongly the piece itself is faded in and out at every point
        t = (np.arange(self._points) / self._points + 0.5 / window)
        self._fade = (np.sin(np.pi * t) ** 2).astype(np.float32)
        ms = 1000.0 * window / rate
        self._short = max(1, int(round(WDENOISE_SHORT_MS / ms * self._points)))
        self._short_fade = self._average(self._fade) + 1e-3
        # the long block: this piece and the ones before it
        self._long = max(1, int(round((WDENOISE_LONG_MS / ms - 1.0) * self.PARTS
                                      )) + 1)
        super().__init__(rate, WDENOISE_WINDOW_MS, WDENOISE_DB)
        if rate not in self._even:                 # measured once, with 4 s of it
            noise = np.random.RandomState(0).randn(4 * rate)
            facts = self.process(noise)[1][self.PARTS:]
            self._even[rate] = self._flicker(facts.mean(axis=0))
            self.restart()

    @staticmethod
    def _flicker(facts):
        """Standard deviation of the two blocks, compared with their average."""
        return np.sqrt(np.maximum(facts[1:] / (facts[0] ** 2 + 1e-30) - 1.0,
                                  0.0))

    def _make_bands(self, freqs):
        """Bands that fade into each other. Their squares add up to 1, so
        without any gain exactly the same signal comes out again."""
        centres = [0.0]
        while centres[-1] < freqs[-1]:
            step = centres[-1] * (2.0 ** (1.0 / WDENOISE_VPO) - 1.0)
            centres.append(centres[-1] + max(step, WDENOISE_MIN_HZ))
        at = np.interp(freqs, centres, np.arange(len(centres)))
        self._bands = []                           # (first, last + 1, weights)
        for k in range(len(centres)):
            inside = np.flatnonzero(np.abs(at - k) < 1.0)
            if inside.size:
                a, b = inside[0], inside[-1] + 1
                weights = np.cos(0.5 * np.pi * (at[a:b] - k))
                self._bands.append((a, b, weights.astype(np.float32)))
        # every band gets the same number of points in time
        self._points = next_fast_len(max(b - a for a, b, _ in self._bands))
        shape = (len(self._bands), self._points)
        self._pick = np.zeros(shape, dtype=int)
        self._weight = np.zeros(shape, dtype=np.float32)
        for k, (a, b, weights) in enumerate(self._bands):
            self._pick[k, :b - a] = np.arange(a, b)
            self._weight[k, :b - a] = weights

    def _average(self, x):
        """Average over the short block, along the time."""
        return uniform_filter1d(x, self._short, axis=-1, mode="constant")

    def _start(self):
        self._before = np.zeros((self._long - 1, len(self._bands)), np.float32)

    def _look(self, z):
        bands = ifft(z[:, self._pick] * self._weight, axis=2)   # piece,band,time
        power = bands.real ** 2 + bands.imag ** 2
        whole = power.sum(axis=2) / self._fade.sum()
        short = self._average(power) / self._short_fade
        past = np.concatenate([self._before, whole])
        self._before = past[len(whole):]
        total = np.cumsum(np.concatenate([0.0 * past[:1], past]), axis=0,
                          dtype=float)
        long = ((total[self._long:] - total[:-self._long]) / self._long
                ).astype(np.float32)
        facts = np.stack([whole, short ** 2 @ self._fade / self._fade.sum(),
                          long ** 2], axis=1)
        return facts, (bands, short, long[:, :, None])

    def _clean(self, z, work):
        bands, short, long = work
        static = self.static[0] + 1e-30
        flicker = np.maximum(self._flicker(self.static), self._even[self.rate])
        limit = (static * (1.0 + WDENOISE_STRENGTH * flicker))[:, :, None]
        gain = np.maximum(1.0 - limit[0] / np.maximum(short, 1e-30),
                          1.0 - limit[1] / np.maximum(long, 1e-30))
        gain = self._floor + (1.0 - self._floor) * np.maximum(gain, 0.0)
        bands = fft(bands * gain.astype(np.float32), axis=2)
        out = np.zeros_like(z)
        for k, (a, b, weights) in enumerate(self._bands):
            out[:, a:b] += bands[:, k, :b - a] * weights
        return out

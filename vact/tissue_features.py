"""Step 1 of tissue clustering: turn the sound into a few numbers every 10 ms.

Each 10 ms "frame" becomes one row of TISSUE_BANDS numbers: how loud each
frequency band is, in dB. The bands are spaced like musical notes (narrow at the
bottom, wide at the top), because that is how tissue sounds differ.

Everything is causal: a frame only uses sound that has already arrived. The
result does not depend on how the sound was cut into packets.
"""
import numpy as np
from scipy.fft import rfft
from scipy.signal import butter, sosfilt, sosfilt_zi

from config import (SAMPLE_RATE, TISSUE_BANDS, TISSUE_FLOOR_DB,
                    TISSUE_FRAME_MS, TISSUE_FREQ_LIMITS, TISSUE_HIGHPASS_HZ,
                    TISSUE_WINDOW_MS)


def band_edges():
    """Edges of the overlapping triangular bands; band i peaks at edge i+1."""
    return np.geomspace(*TISSUE_FREQ_LIMITS, TISSUE_BANDS + 2)


class FeatureExtractor:
    def __init__(self, rate=SAMPLE_RATE):
        self.rate = rate
        self.hop = int(round(rate * TISSUE_FRAME_MS / 1000.0))
        self.window = int(round(rate * TISSUE_WINDOW_MS / 1000.0))
        self._shape = np.hanning(self.window)
        self._norm = float((self._shape ** 2).sum())
        self._bank = self._make_bank().T
        self._sos = butter(2, TISSUE_HIGHPASS_HZ, "hp", fs=rate, output="sos")
        self._floor = 10.0 ** (TISSUE_FLOOR_DB / 10.0)
        self.reset()

    def _make_bank(self):
        edges = band_edges()
        f = np.arange(self.window // 2 + 1) * self.rate / self.window
        bank = np.zeros((TISSUE_BANDS, f.size))
        for i, (a, c, b) in enumerate(zip(edges, edges[1:], edges[2:])):
            bank[i] = np.clip(np.minimum((f - a) / (c - a), (b - f) / (b - c)),
                              0, None)
            if bank[i].sum() <= 1e-9:        # band narrower than one FFT bin
                bank[i, np.argmin(np.abs(f - c))] = 1.0
        return bank / bank.sum(axis=1, keepdims=True)

    def reset(self):
        self._zi = None                                  # high-pass memory
        self._tail = np.zeros(self.window - self.hop)    # last filtered samples
        self._rest = np.zeros(0)                         # not yet a full frame

    def process(self, samples):
        """New samples in, finished frames out: array (n_frames, TISSUE_BANDS).
        Leftover samples are kept for the next call."""
        x = np.concatenate([self._rest, np.asarray(samples, dtype=float)])
        n_frames = x.size // self.hop
        self._rest = x[n_frames * self.hop:]
        if n_frames == 0:
            return np.zeros((0, TISSUE_BANDS))
        x = x[:n_frames * self.hop]
        if self._zi is None:                 # start without a filter "thump"
            self._zi = sosfilt_zi(self._sos) * x[0]
        x, self._zi = sosfilt(self._sos, x, zi=self._zi)

        x = np.concatenate([self._tail, x])
        self._tail = x[x.size - (self.window - self.hop):]
        frames = np.lib.stride_tricks.sliding_window_view(
            x, self.window)[::self.hop]
        power = np.abs(rfft(frames * self._shape, axis=1)) ** 2 / self._norm
        return 10.0 * np.log10(power @ self._bank + self._floor)


def measure_frame_noise(rate=SAMPLE_RATE, seconds=20):
    """How much the band levels of a perfectly steady noise still wobble from
    frame to frame (a short frame can only measure roughly). Returns the
    covariance (bands x bands). The tracker must ignore wobble of this size."""
    noise = np.random.RandomState(0).randn(int(rate * seconds))
    return np.cov(FeatureExtractor(rate).process(noise)[10:].T)

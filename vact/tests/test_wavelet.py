"""The live wavelet must show the same numbers as the reference transform."""
import numpy as np

from config import SAMPLE_RATE, WAVELET_FREQ_LIMITS
from wavelet_math import MorseCWT, StreamingMorseCWT


def make_signal(seconds=1.2):
    rng = np.random.RandomState(0)
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    x = 0.02 * rng.randn(t.size) + 0.3 * np.sin(2 * np.pi * (300 + 900 * t) * t)
    x[int(0.6 * SAMPLE_RATE)] += 1.0                                # a click
    return (x - x.mean()).astype(np.float32)


def reader(x):
    def read(a, b):
        out = np.zeros(b - a, dtype=np.float32)
        lo, hi = max(a, 0), min(b, x.size)
        if hi > lo:
            out[lo - a:hi - a] = x[lo:hi]
        return out
    return read


def test_same_numbers_as_the_reference():
    x = make_signal()
    live = StreamingMorseCWT()
    freqs, amplitude = MorseCWT().transform(
        x, freq_limits=(live.frequencies[-1] * 0.999, live.frequencies[0]))
    assert np.allclose(freqs, live.frequencies[:freqs.size], rtol=1e-6)
    n = x.size // live.hop
    first, last = n // 4, 3 * n // 4                  # away from the ends
    got = live.columns(reader(x), first, last)
    step = live.hop // 4
    want = np.stack([
        (amplitude[:, c * live.hop + step // 2 + step * np.arange(4)] ** 2
         ).mean(axis=1) for c in range(first, last)])
    error = np.abs(got[:, :freqs.size] - want).max() / want.max()
    assert 10 * np.log10(error) < -45                # relative to the loudest


def test_covers_the_configured_range():
    f = StreamingMorseCWT().frequencies
    lo, hi = WAVELET_FREQ_LIMITS
    assert f[0] <= hi * 1.001 and f[0] > 0.9 * hi
    assert lo <= f[-1] * 1.001 and f[-1] < 1.1 * lo


def test_ready_column_never_reads_the_future():
    live = StreamingMorseCWT()
    for count in (0, 100, 5000, 5001, 20000, 20001, 20199, 20200):
        last = live.last_ready_column(count)
        seen = []
        if last:
            live.columns(lambda a, b: (seen.append(b), np.zeros(b - a))[1],
                         last - 1, last)
            assert max(seen) <= count
        seen.clear()
        live.columns(lambda a, b: (seen.append(b), np.zeros(b - a))[1],
                     last, last + 1)
        assert max(seen) > count                      # and none is held back

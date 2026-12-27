"""The filter against the steady tones of machines."""
import numpy as np
import pytest

from config import SAMPLE_RATE
from tone_filter import ToneFilter

RATE = SAMPLE_RATE


def level(x, hz):
    """Size of the tone at `hz` in x (dB)."""
    n = np.arange(x.size)
    w = np.hanning(x.size)
    return 20 * np.log10(np.abs((x * w) @ np.exp(-2j * np.pi * hz * n / RATE))
                         * 2 / w.sum() + 1e-12)


def noise(seconds, size=0.001, seed=0):
    return size * np.random.RandomState(seed).randn(int(seconds * RATE))


def tone(hz, seconds, size):
    return size * np.sin(2 * np.pi * hz * np.arange(int(seconds * RATE)) / RATE + 0.7)


def test_a_known_tone_disappears():
    x = noise(6.0) + tone(119.08, 6.0, 0.01)
    y = ToneFilter(RATE, tones=(119.08,), find=False).process(x)
    late = slice(2 * RATE, None)
    assert level(y[late], 119.08) < level(x[late], 119.08) - 25


def test_an_unknown_tone_is_found():
    x = noise(10.0) + tone(233.4, 10.0, 0.004)
    f = ToneFilter(RATE, tones=(), find=True)
    y = f.process(x)
    late = slice(6 * RATE, None)
    assert [round(t.hz) for t in f.tones] == [233]
    assert level(y[late], 233.4) < level(x[late], 233.4) - 15


@pytest.mark.parametrize("seed", [1, 2])
def test_friction_and_pops_are_no_tones(seed):
    """Rubbing with a resonance, and loud pops: nothing is taken away."""
    from scipy.signal import butter, sosfilt
    rng = np.random.RandomState(seed)
    rub = sosfilt(butter(1, (150, 400), "bandpass", fs=RATE, output="sos"),
                  rng.randn(8 * RATE)) * 0.05
    for at in rng.uniform(0.5, 7.5, 12):
        i = int(at * RATE)
        rub[i:i + 200] += 0.4 * rng.randn(200)
    f = ToneFilter(RATE)
    y = f.process(rub)
    assert len(f.tones) == 1                      # only the one from config.py
    assert np.std(y - rub) < 0.06 * np.std(rub)


def test_the_size_of_the_packets_does_not_matter():
    x = noise(3.0) + tone(119.08, 3.0, 0.01)
    whole = ToneFilter(RATE).process(x)
    f, parts, i = ToneFilter(RATE), [], 0
    for n in np.random.RandomState(1).randint(1, 2500, 400):
        parts.append(f.process(x[i:i + n]))
        i += n
    parts.append(f.process(x[i:]))
    assert np.allclose(np.concatenate(parts), whole, atol=1e-12)

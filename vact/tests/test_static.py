"""The static of the converter: gone, and the needle still there."""
import numpy as np
import pytest

from fake_board import FS, to_codes

from config import STATIC_STEPS
from learn_steps import learn
from static_filter import StaticFilter

MV = 4095.0 / 3105.0                       # numbers per millivolt


def run(codes, packet=400, **kw):
    """The whole recording, not late, and the filter."""
    f = StaticFilter(**kw)
    codes = np.append(codes, np.full(f.lag, codes[-1]))
    out = np.concatenate([f.process(codes[i:i + packet])
                          for i in range(0, codes.size, packet)])
    return out[f.lag:], f


def push(seconds, seed=0, size=60.0):
    """A hand that pushes slowly and unevenly (millivolts)."""
    t = np.arange(int(seconds * FS)) / FS
    phase = np.random.RandomState(seed).rand(4) * 6.28
    return sum(size * np.sin(2 * np.pi * f * t + p)
               for f, p in zip((0.13, 0.31, 0.7, 1.1), phase))


def loudness(x, low=300, high=12000):
    """Power between two frequencies."""
    f = np.fft.rfftfreq(x.size, 1.0 / FS)
    z = np.fft.rfft((x - x.mean()) * np.hanning(x.size))
    return float((np.abs(z[(f > low) & (f < high)]) ** 2).sum())


def crackle(seconds, size, seed=1):
    """Short clicks between 1 and 9 kHz (millivolts)."""
    rng = np.random.RandomState(seed)
    x = np.zeros(int(seconds * FS))
    t = np.arange(800) / FS
    for i in rng.randint(0, x.size - 800, int(60 * seconds)):
        x[i:i + 800] += size * rng.uniform(0.3, 1.0) * np.exp(
            -t / rng.uniform(0.0004, 0.002)) * np.sin(
            2 * np.pi * rng.uniform(1000, 9000) * t)
    return x


def test_most_of_the_static_is_gone():
    codes = to_codes(push(2.0))
    plain, _ = run(codes, steps=None, jump=0)          # only the low-pass
    clean, _ = run(codes)
    assert loudness(clean) < 0.25 * loudness(plain)                # -6 dB
    assert loudness(clean, 300, 1000) < 0.4 * loudness(plain, 300, 1000)


@pytest.mark.parametrize("size", [10.0, 100.0, 700.0])
def test_crackle_is_not_touched(size):
    """Without any static in it, almost nothing may change."""
    codes = 1900.0 + crackle(1.0, size) * MV
    even = np.zeros(64)
    plain, _ = run(np.round(codes), steps=even, jump=0)
    clean, _ = run(np.round(codes), steps=even)
    assert loudness(clean - plain) < 0.003 * loudness(plain)       # -25 dB


@pytest.mark.parametrize("freq", [1000, 4000, 8000, 12000])
def test_loud_tones_keep_their_level(freq):
    t = np.arange(FS // 2) / FS
    codes = np.round(1900.0 + 300.0 * np.sin(2 * np.pi * freq * t))
    clean, _ = run(codes, steps=None)
    assert clean[2000:-2000].std() == pytest.approx(300 / 2 ** 0.5, rel=0.03)


def test_result_does_not_depend_on_packets():
    codes = to_codes(push(1.0) + crackle(1.0, 100.0))
    a, _ = run(codes, 400)
    for packet in (1, 37, 5000):
        n = 4000 if packet == 1 else codes.size
        b, _ = run(codes[:n], packet)
        assert np.allclose(a[:n - 200], b[:n - 200])


def test_steps_of_another_board_are_noticed():
    mv = push(6.0)
    assert run(to_codes(mv))[1].steps_fit
    other = np.roll(STATIC_STEPS, 5)
    for steps in (None, other, -np.asarray(STATIC_STEPS)):
        clean, f = run(to_codes(mv, steps=steps))
        assert f.steps_fit is False
        # and from then on it is as good as without any correction
        without, _ = run(to_codes(mv, steps=steps), steps=None)
        end = slice(int(5.2 * FS), None)
        assert np.allclose(clean[end], without[end])


def test_learn_steps_finds_the_steps():
    error, seconds = learn([to_codes(push(6.0, seed, 250.0), seed=seed)
                            .astype(int) for seed in (1, 2)])
    assert seconds > 5.0
    assert np.corrcoef(error, STATIC_STEPS)[0, 1] > 0.9
    # a new recording becomes as quiet as with the right numbers
    codes = to_codes(push(2.0, 5, 250.0), seed=5)
    learned, right, without = (loudness(run(codes, steps=steps)[0], 300, 4000)
                               for steps in (error, STATIC_STEPS, None))
    assert learned < 1.1 * right and learned < 0.75 * without

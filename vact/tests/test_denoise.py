"""The denoisers: less static, the same needle, and never out of step."""
import time

import numpy as np
import pytest

from config import SAMPLE_RATE
from denoise import METHODS, denoise_recording, make_denoiser
from denoise_worker import DenoiseWorker
from signal_store import SignalStore

STATIC = 0.001
WORKING = [m for m in METHODS if m != "off"]


def recording(seed=0, seconds=4.0):
    """Static all the time; a loud crackle from 2.0 to 3.0 s."""
    rng = np.random.RandomState(seed)
    x = STATIC * rng.randn(int(seconds * SAMPLE_RATE))
    contact = x[2 * SAMPLE_RATE:3 * SAMPLE_RATE]
    contact += 0.05 * rng.randn(contact.size)
    return x.astype(np.float32)


def piece(first, last):
    return slice(int(first * SAMPLE_RATE), int(last * SAMPLE_RATE))


def denoised(x, method, learn_until=1.5, at_once=5):
    it, out = make_denoiser(method), []
    size = it.hop * at_once
    for i in range(0, x.size - size + 1, size):
        done, facts = it.process(x[i:i + size])
        if it.window < i < learn_until * SAMPLE_RATE:
            it.learn(facts)
        out.append(done)
    return np.concatenate(out)[it.lag:]


def same(y, x, share):
    return np.abs(y - x).std() < share * x.std()


@pytest.mark.parametrize("method", WORKING)
def test_static_is_turned_down_and_the_needle_is_not(method):
    x = recording()
    y = denoised(x, method)
    air, needle = piece(0.8, 1.9), piece(2.05, 2.9)
    assert y[air].std() < 0.05 * x[air].std()                    # -26 dB or more
    assert same(y[needle], x[needle], 0.05)


@pytest.mark.parametrize("method", WORKING)
def test_static_between_the_crackles_is_turned_down(method):
    """During contact: single clicks, and only static between them."""
    x, clean = recording(5), np.zeros(4 * SAMPLE_RATE, np.float32)
    a = 2 * SAMPLE_RATE
    x[a:a + SAMPLE_RATE] = x[:SAMPLE_RATE]
    t = np.arange(400) / SAMPLE_RATE
    for i in range(a + 1000, a + SAMPLE_RATE - 1000, 4000):          # every 100 ms
        clean[i:i + 400] = 0.03 * np.exp(-t / 0.001) * np.sin(6.28 * 3000 * t)
    y = denoised(x + clean, method)
    between = np.concatenate([np.arange(i + 2200, i + 3400) for i in range(
        a + 1000, a + SAMPLE_RATE - 5000, 4000)])
    assert y[between].std() < 0.15 * x[between].std()            # -16 dB or more
    clicks = np.flatnonzero(np.abs(clean) > 0.01)       # Wiener: a little dull
    assert same(y[clicks], clean[clicks], 0.2 if method == "wiener" else 0.1)


@pytest.mark.parametrize("method", WORKING)
def test_digital_silence_at_the_start_does_no_harm(method):
    """Many WAV files start with exact zeros: that is not the static."""
    x = recording(4)
    x[:SAMPLE_RATE // 2] = 0.0
    y = denoised(x, method)
    air = piece(1.2, 1.9)
    assert y[air].std() < 0.05 * x[air].std()


@pytest.mark.parametrize("method", WORKING)
def test_a_moment_of_quiet_is_enough(method):
    """0.35 s, as much as the clustering needs to learn quiet."""
    x = recording(10)
    it = make_denoiser(method)
    n = int(0.35 * SAMPLE_RATE) // it.hop
    it.learn(it.process(x[:n * it.hop])[1][3:])
    y = it.process(x[n * it.hop:2 * SAMPLE_RATE // it.hop * it.hop])[0]
    assert y[2 * it.window:].std() < 0.05 * STATIC


@pytest.mark.parametrize("method", WORKING)
def test_nothing_changes_before_quiet_is_known(method):
    x = recording(1)
    y = denoised(x, method, learn_until=0.0)
    n = 1024
    assert np.allclose(y[n:], x[n:y.size], atol=1e-6)


@pytest.mark.parametrize("method", WORKING)
def test_result_does_not_depend_on_the_packets(method):
    x = recording(6)
    first = make_denoiser(method)
    facts = first.process(x[:first.hop * 100])[1][8:]
    results = []
    for at_once in (1, 3, 40):
        it = make_denoiser(method)
        it.learn(facts)
        size = it.hop * at_once
        results.append(np.concatenate([it.process(x[i:i + size])[0] for i in
                                       range(0, x.size - size + 1, size)]))
    for y in results[1:]:
        n = min(y.size, results[0].size)
        assert np.allclose(y[:n], results[0][:n], atol=1e-6)


@pytest.mark.parametrize("method", WORKING)
def test_a_soft_beginning_is_not_learned_as_static(method):
    """The needle can be heard 0.1 s before the clustering notices the contact.
    Friction only a little louder than static must still come through."""
    rng, n = np.random.RandomState(6), SAMPLE_RATE
    x = STATIC * rng.randn(5 * n).astype(np.float32)
    x[2 * n:3 * n] += 0.02 * rng.randn(n)                 # first contact
    x[4 * n:] += 0.0035 * rng.randn(n)                    # a faint one, later

    def quiet_at(samples):
        return (samples < 2.1 * n) | ((samples > 2.9 * n) & (samples < 4.1 * n))

    y = denoise_recording(x, quiet_at, method)
    ideal = denoise_recording(x, lambda samples: samples < 1.5 * n, method)
    faint = slice(int(4.2 * n), int(4.9 * n))
    assert y[faint].std() > 0.97 * ideal[faint].std()
    assert y[int(0.5 * n):int(1.8 * n)].std() < 0.05 * STATIC


@pytest.mark.parametrize("method", METHODS)
def test_a_whole_recording(method):
    x = recording(7)
    y = denoise_recording(x, lambda i: (i < 1.9 * SAMPLE_RATE)
                          | (i > 3.1 * SAMPLE_RATE), method)
    assert y.size == x.size and y.dtype == np.float32
    needle, air = piece(2.05, 2.9), piece(0.2, 1.9)
    assert same(y[needle], x[needle], 0.05)
    assert y[air].std() < (0.05 if method != "off" else 1.01) * x[air].std()
    never = denoise_recording(x, lambda i: np.zeros(i.shape, bool), method)
    assert np.allclose(never, x, atol=1e-5)          # no quiet: nothing learned


class Tissue:
    """Pretends to be the clustering: contact between 2 and 3 s."""

    def labels_at(self, samples, method=None):
        assert method == "va"          # the sound must not depend on the chosen method
        t = np.asarray(samples) / SAMPLE_RATE
        return np.where(t < 0, -1, np.where((t > 1.95) & (t < 3.05), 1, 0))


@pytest.fixture
def setup():
    store, clean = SignalStore(), SignalStore()
    worker = DenoiseWorker(store, clean, Tissue())
    worker.start()
    yield store, clean, worker
    worker.stop()


def feed(store, x):
    for i in range(0, x.size, 700):
        store.write(x[i:i + 700], "test")
        if i % 7000 == 0:
            time.sleep(0.002)


def wait(until, seconds=5.0):
    end = time.monotonic() + seconds
    while not until():
        assert time.monotonic() < end, "the denoiser does not keep up"
        time.sleep(0.005)


def test_worker_keeps_the_sample_numbers(setup):
    store, clean, worker = setup
    x = recording(2)
    feed(store, x)
    wait(lambda: clean.count > x.size - 2000)
    assert clean.writer == "test"
    y = clean.read(0, clean.count)
    needle, air = piece(2.05, 2.9), piece(1.0, 1.9)
    assert same(y[needle], x[needle], 0.05)
    assert y[air].std() < 0.1 * x[air].std()


def test_changing_the_method_leaves_no_gap_and_works_at_once(setup):
    store, clean, worker = setup
    x = np.concatenate([recording(3)] * 3)[:10 * SAMPLE_RATE]
    second = SAMPLE_RATE
    for i, method in enumerate(("off", "wavelet", "gate", "wiener", "off")):
        a = i * 2 * second
        worker.method = method
        assert worker.method == method
        feed(store, x[a:a + 2 * second])
        wait(lambda: clean.count > a + 2 * second - 2000)
    y = clean.read(0, clean.count)
    assert np.allclose(y[:second], x[:second], atol=1e-6)             # off
    for i in (1, 2, 3):                              # 0.1 s after the change ...
        a = i * 2 * second + second // 10
        part = slice(a, a + second // 2)
        assert np.abs(y[part]).std() < 1.1 * np.abs(x[part]).std()
        assert np.isfinite(y[part]).all()
        # and nowhere a hole: the crackle has no silent moment
        loud = np.flatnonzero(np.abs(x[:y.size]) > 0.05)
        assert same(y[loud], x[loud], 0.1)


def test_a_new_method_already_knows_the_static(setup):
    store, clean, worker = setup
    x = recording(8, seconds=1.5)
    worker.method = "off"
    feed(store, x)
    wait(lambda: clean.count == store.count)
    worker.method = "wavelet"                        # hears no more quiet than this
    more = STATIC * np.random.RandomState(9).randn(SAMPLE_RATE // 5)
    store.write(more.astype(np.float32), "test")
    wait(lambda: clean.count > store.count - 2000)
    y = clean.read(int(1.52 * SAMPLE_RATE), clean.count)
    assert y.size > 5000 and y.std() < 0.05 * STATIC

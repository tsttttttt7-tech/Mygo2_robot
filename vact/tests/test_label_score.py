"""Comparing the methods with labels, and the fast run over a whole recording."""
import time

import numpy as np
import pytest

from config import LABEL_GAP_MS, SAMPLE_RATE
from label_score import compare
from offline import listen, run
from signal_store import SignalStore
from test_tissue import session
from tissue_methods import METHODS
from tissue_worker import TissueWorker
from usb_needle import Piece

TIMES = (np.arange(1200) + 0.5) / 100.0              # 12 s


def said(*stretches):
    """What a method says: (number, start, end) in seconds, quiet everywhere else."""
    out = np.zeros(TIMES.size, int)
    for number, a, b in stretches:
        out[(TIMES >= a) & (TIMES < b)] = number
    return out


def test_only_the_same_things_need_the_same_number():
    parts = [(1, 1, 3), (2, 3, 5), (1, 7, 9)]
    s = compare(parts, said((4, 1, 3), (7, 3, 5), (4, 7, 9)), TIMES)
    assert s.right == 1.0 and s.same == {4: 1, 7: 2} and s.wrong == []
    assert (s.found, s.borders, s.false) == (1, 1, 0)
    assert s.seconds == pytest.approx(6 - 3 * 0.2, abs=0.05)         # without the edges


def test_a_missed_layer():
    parts = [(1, 1, 3), (2, 3, 4), (3, 4, 8)]
    s = compare(parts, said((1, 1, 3), (2, 3, 8)), TIMES)
    assert s.same == {1: 1, 2: 3} and (s.found, s.borders, s.false) == (1, 2, 0)
    (a, b), = s.wrong                                                # exactly the layer
    assert a == pytest.approx(3.1, abs=0.02) and b == pytest.approx(3.9, abs=0.02)
    assert s.right == pytest.approx(1 - 0.8 / 6.4, abs=0.01)


def test_one_layer_with_two_numbers():
    parts = [(1, 1, 9)]
    s = compare(parts, said((1, 1, 6), (2, 6, 9)), TIMES)
    assert (s.found, s.borders, s.false) == (0, 0, 1)
    assert s.right == pytest.approx(4.9 / 7.8, abs=0.01) and s.same == {1: 1}
    s = compare(parts, said((1, 1, 4), (2, 5, 9)), TIMES)            # quiet in between
    assert s.false == 1 and s.same == {2: 1}
    (a, b), = s.wrong
    assert (b - a) / s.seconds == pytest.approx(1 - s.right, abs=0.01)
    # the key was up for a moment inside the same tissue: still one layer
    s = compare([(1, 1, 5.9), (1, 6.1, 9)], said((1, 1, 6), (2, 6, 9)), TIMES)
    assert s.borders == 0 and s.false == 1


def test_a_short_break_is_a_border_a_long_one_is_air():
    gap = LABEL_GAP_MS / 1000.0
    heard = said((1, 1, 4), (2, 4, 7))
    assert compare([(1, 1, 4), (2, 4 + 0.9 * gap, 7)], heard, TIMES).borders == 1
    assert compare([(1, 1, 4), (2, 4 + 1.5 * gap, 7)], heard, TIMES).borders == 0


def test_nothing_labeled():
    assert compare([], said((1, 1, 5)), TIMES) is None
    assert compare([(1, 20, 25)], said((1, 1, 5)), TIMES) is None
    assert compare([(1, 1, 5)], said(), TIMES).right == 0.0          # nothing was heard
    unknown = np.full(TIMES.size, -1)
    assert compare([(1, 1, 5)], unknown, TIMES).right == 0.0


def test_the_fast_run_is_the_same_as_live():
    """Also with a hand that pushes, and with a converter at its limit."""
    x, _ = session([(None, 1.0), ("a", 1.2), ("b", 1.0), (None, 0.7), ("a", 0.8),
                    (None, 0.6)])
    t = np.arange(x.size) / SAMPLE_RATE
    push = np.where((t > 1.0) & (t < 3.2) | (t > 3.9) & (t < 4.7),
                    0.4 * np.abs(np.sin(2.2 * t)), 0.0)
    recording = Piece(x.astype(np.float32), cut=np.abs(x) > np.quantile(np.abs(x), 0.9995),
                      slow=(x + push).astype(np.float32))
    heard = listen(recording)
    fast = run(heard)

    store = SignalStore()
    live = TissueWorker(store)
    store.write(recording.signal, "test", cut=recording.cut, slow=recording.slow)
    live.start()
    end = time.monotonic() + 30
    while live._next + live.hop <= store.count and time.monotonic() < end:
        time.sleep(0.02)
    time.sleep(0.1)
    live.stop()
    samples = np.round(heard.times * SAMPLE_RATE).astype(int)
    assert len(heard.levels) > 500 and fast["va"].end.max() >= 1
    for method in METHODS:
        assert np.array_equal(np.maximum(live.labels_at(samples, method), 0),
                              fast[method].end), method
        # what was on the screen can be corrected later, but contact stays contact
        assert ((fast[method].live > 0) == (fast["va"].live > 0)).all()
    alone = run(heard, methods=("va",))["va"]                        # a shorter way
    assert np.array_equal(alone.end, fast["va"].end)
    assert np.array_equal(alone.live, fast["va"].live)

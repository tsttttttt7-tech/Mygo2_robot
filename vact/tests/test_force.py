"""Feeling the needle: contact, pulling out, breaking through into a new layer.

A pretend hand pushes a pretend needle. Its force goes through the same kind of
amplifier as on the real board, which only passes on changes."""
import numpy as np
import pytest

import config
from config import (FORCE_FORGETS_SEC, SAMPLE_RATE, USB_DECIMATE,
                    USB_FULL_SCALE_MV)
from fake_board import FS, N, READY, to_codes
from needle_force import NeedleForce
from signal_store import SignalStore
from test_tissue import NOISE, tissue
from tissue_features import FeatureExtractor
from tissue_tracker import QUIET, UNKNOWN, TissueTracker
from tissue_worker import TissueWorker
from usb_needle import NeedleInput

STEP = {"air": 0.0, "rest": 0.0, "push": 2500.0, "pull": -9000.0}      # mV per s


def hand(plan, rate=100.0, seed=0, trembles=150.0, air=2.0):
    """plan: [("air", "push", "rest" or "pull", seconds), ...] -> what the
    amplifier makes of the force, and the force itself (mV). A hand trembles, but
    in the air the needle does not feel it. No needle is perfectly still there,
    though: `air` mV make it move about as much as in real recordings."""
    force, level, at = [], 0.0, 0.0
    for what, seconds in plan:
        t = np.arange(int(round(seconds * rate))) / rate
        f = level + STEP[what] * t
        if what == "pull":
            f = np.maximum(f, 0.0)
        level = 0.0 if what == "air" else f[-1]
        if what != "air":
            f = f + trembles * np.sin(2 * np.pi * 7.3 * (at + t) + seed)
        else:
            f = 0.0 * t
        force.append(f)
        at += seconds
    force = np.concatenate(force)
    keep, slow = np.exp(-1.0 / rate / FORCE_FORGETS_SEC), np.zeros(force.size)
    for i in range(1, force.size):
        slow[i] = keep * (slow[i - 1] + force[i] - force[i - 1])
    return slow + air * np.random.RandomState(seed).randn(slow.size), force


def sound(seconds, pops=(), loud=0.05, seed=1):
    """Silence of the needle board, with single pops at these times (s)."""
    rng = np.random.RandomState(seed)
    x = 0.0008 * rng.randn(int(seconds * SAMPLE_RATE))
    for at in pops:
        i = int(at * SAMPLE_RATE)
        x[i:i + 400] += loud * rng.randn(400) * np.hanning(400)
    return x


def run(x, slow, **settings):
    """Sound + slow signal (mV, push = down, as on the board) -> tracker, and what
    it showed while it happened."""
    tracker, live = TissueTracker(NOISE, settings=settings), []
    for row, d in zip(FeatureExtractor().process(x), slow):
        tracker.step(row, slow=(1480.0 - d) / USB_FULL_SCALE_MV)
        live.append(tracker.current)
    return tracker, np.array(live)


def runs(labels):
    """[(label, first frame, last frame + 1), ...]"""
    edge = np.flatnonzero(np.diff(np.r_[-9, labels, -9]))
    return [(int(labels[a]), int(a), int(b)) for a, b in zip(edge[:-1], edge[1:])]


INSERTION = [("air", 1.0), ("push", 3.0), ("rest", 0.5), ("pull", 1.0), ("air", 1.0)]


def test_the_force_is_rebuilt_behind_the_amplifier():
    slow, force = hand(INSERTION)
    feel = NeedleForce(vars(config), 0.01)
    got = []
    for d in slow:
        feel.step(d / USB_FULL_SCALE_MV)
        got.append(feel.force * USB_FULL_SCALE_MV)
    assert np.corrcoef(got, force)[0, 1] > 0.99
    assert max(got) == pytest.approx(force.max(), rel=0.1)


def test_a_silent_material_is_felt():
    slow, _ = hand(INSERTION)
    tracker, _ = run(sound(6.5), slow)
    (_, first, last), = [r for r in runs(tracker.labels) if r[0] > 0]
    assert abs(first - 100) <= 6 and abs(last - 550) <= 20      # the hand trembles
    #                                                             until 5.5 s
    # without the force nobody could know
    tracker, _ = run(sound(6.5), slow, CONTACT_BY_FORCE=False)
    assert np.all(tracker.labels == QUIET)


def test_a_pop_after_silence_is_a_new_layer():
    slow, _ = hand(INSERTION)
    tracker, live = run(sound(6.5, pops=(2.6,)), slow)
    found = [r for r in runs(tracker.labels) if r[0] > 0]
    assert [r[0] for r in found] == [1, 2]
    assert abs(found[1][1] - 260) <= 4
    assert np.all(live[270:400] == 2)                 # shown within 0.1 s


def test_crackling_is_not_many_layers():
    slow, _ = hand(INSERTION)
    pops = np.arange(1.1, 4.4, 0.19)
    tracker, _ = run(sound(6.5, pops), slow)
    assert {r[0] for r in runs(tracker.labels)} == {QUIET, 1}


def test_pops_on_the_way_out_are_not_layers():
    """The needle comes out slowly and pops on its way."""
    slow, _ = hand([("air", 1.0), ("push", 3.0), ("rest", 0.5)])
    out, _ = hand([("push", 3.0), ("pull", 0.8), ("rest", 1.0), ("air", 1.0)])
    slow = np.r_[slow, out[300:]]
    tracker, _ = run(sound(7.3, pops=(5.1, 6.0)), slow)
    assert {r[0] for r in runs(tracker.labels)} == {QUIET, 1}
    assert np.all(tracker.labels[655:] == QUIET)


@pytest.mark.parametrize("newest, lets_go", [
    ([0.0] * 24, False),                                 # the hand holds still
    ([-40.0] * 24, False),                               # the material gives in a little
    ([-150.0] * 12, True),                               # letting go
    ([-500.0] * 12 + [40.0] * 12, True),                 # clearly let go just before
    ([-150.0] * 12 + [40.0] * 12, False),                # a short tremble
])
def test_a_layer_only_begins_while_the_hand_pushes(newest, lets_go):
    force = NeedleForce(vars(config), 0.01)
    for d in [0.0] * 50 + [300.0] * 100 + newest:
        force.step((1480.0 - d) / USB_FULL_SCALE_MV)
        force.pulled_out()
    assert force.gives_way() == lets_go


def test_pushed_in_again():
    """Pulled back and pushed in again without leaving the material: what comes
    then is looked at like a new insertion."""
    slow, _ = hand([("air", 1.0), ("push", 3.0), ("pull", 0.7), ("push", 3.5),
                    ("pull", 1.2), ("air", 1.0)])
    tracker, _ = run(sound(10.4, pops=(7.4,)), slow)
    labels = tracker.labels
    assert labels[300] == 1 and labels[800] == 2
    assert np.all(labels[1010:] == QUIET)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_too_soft_to_be_felt(seed):
    """The force says "air" all the time, but there is a clear sound."""
    x = sound(4.0, seed=seed)
    x[SAMPLE_RATE:int(2.5 * SAMPLE_RATE)] += tissue(
        "a", 1.5, np.random.RandomState(seed), 0.02)
    tracker, _ = run(x, np.zeros(400))
    (label, first, last), = [r for r in runs(tracker.labels) if r[0] > 0]
    assert label == 1 and abs(first - 100) <= 5 and abs(last - 250) <= 10


def test_quiet_is_not_learned_while_the_needle_touches():
    slow, _ = hand([("push", 2.0), ("pull", 0.8), ("air", 1.0), ("push", 1.5),
                    ("pull", 0.7), ("air", 0.5)])
    x = sound(6.5)
    x[:2 * SAMPLE_RATE] += tissue("a", 2.0, np.random.RandomState(0), 0.02)
    tracker, _ = run(x, slow)
    assert np.all(tracker.labels[:200] == UNKNOWN)
    assert np.all(tracker.labels[330:375] == QUIET)
    assert np.all(tracker.labels[400:520] > 0)


def test_quiet_is_learned_anyway_after_a_while():
    """A hand that never lets go must not block the app."""
    slow, _ = hand([("push", 9.0)])
    tracker, _ = run(sound(9.0), slow, QUIET_WAIT_SEC=2.0)
    assert tracker.ready and tracker.in_contact


def test_the_way_from_the_board_to_the_label():
    """ADC codes -> input -> store -> thread: a silent material is felt, and hum
    is not taken for a force."""
    slow, _ = hand(INSERTION, rate=FS)
    t = np.arange(slow.size) / FS
    hum = 40.0 * np.sin(2 * np.pi * 50 * t) + 15.0 * np.sin(2 * np.pi * 150 * t)
    codes = to_codes(hum - slow, bias_mv=1480.0)
    needle, store = NeedleInput(), SignalStore()
    needle.set_calibration(READY.decode())
    worker = TissueWorker(store)
    for k in range(codes.size // N):
        new = needle.process([(k, FS, False, 0, codes[k * N:(k + 1) * N])])
        store.write(new.signal, "usb", new.raw, new.cut, new.slow)
    worker.start()
    try:
        for _ in range(500):
            if worker._next + worker.hop > store.count:
                break
            worker._quit.wait(0.02)
        lead = slow.size // USB_DECIMATE - store.count       # dropped at the start
        (label, first, last), = [s for s in worker.segments(0, store.count)
                                 if s[0] > 0]
    finally:
        worker.stop()
    assert label == 1
    assert abs((first + lead) / SAMPLE_RATE - 1.0) < 0.06
    assert abs((last + lead) / SAMPLE_RATE - 5.4) < 0.25


def test_contact_after_a_long_break():
    """Nothing happens for two minutes, then comes an insertion."""
    slow, _ = hand(INSERTION)
    rows = FeatureExtractor().process(sound(6.5, pops=(2.6,)))
    tracker, wait = TissueTracker(NOISE), 12000
    for i in range(wait):
        tracker.step(rows[10 + i % 80], slow=1480.0 / USB_FULL_SCALE_MV)
    for row, d in zip(rows[10:], slow[10:]):
        tracker.step(row, slow=(1480.0 - d) / USB_FULL_SCALE_MV)
    assert np.all(tracker.labels[50:wait] == QUIET)
    found = [r for r in runs(tracker.labels) if r[0] > 0]
    assert [r[0] for r in found] == [1, 2]


def test_a_layer_on_the_way_out_is_taken_back():
    """Two layers, and a third pop when the hand has already let go: the third one
    is taken back, and the second stays what it was."""
    slow, _ = hand([("air", 1.0), ("push", 3.0), ("rest", 0.4), ("pull", 1.5),
                    ("air", 1.0)])
    tracker, _ = run(sound(6.9, pops=(2.6, 4.45)), slow)
    layers = tracker._layers
    assert [a.number for a in layers] == [1, 2]
    assert layers[0].border == 0.0 and layers[1].border > 3.0


def test_a_thin_last_layer():
    """The needle breaks through only 0.4 s before the hand lets go."""
    slow, _ = hand([("air", 1.0), ("push", 3.0), ("pull", 1.0), ("air", 1.0)])
    tracker, _ = run(sound(6.0, pops=(3.6,)), slow)
    found = [r for r in runs(tracker.labels) if r[0] > 0]
    assert [r[0] for r in found] == [1, 2]
    assert abs(found[1][1] - 360) <= 4

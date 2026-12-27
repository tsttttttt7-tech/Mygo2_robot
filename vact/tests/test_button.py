"""The BOOT button as "here begins a new layer", and the slow look for faint contact."""
import csv
import threading
import time
import wave

import numpy as np
import pytest

from config import SAMPLE_RATE, USB_FULL_SCALE_MV
from replay import Replay, load_recording
from signal_store import SignalStore
from test_force import hand, run as run_with_force, runs, sound
from test_tissue import NOISE, session, tissue
from tissue_features import FeatureExtractor
from tissue_tracker import QUIET, TissueTracker
from tissue_worker import TissueWorker


def run(x, presses=(), **settings):
    """presses: in seconds."""
    tracker, frames = TissueTracker(NOISE, settings=settings), \
        [int(p * 100) for p in presses]
    for t, row in enumerate(FeatureExtractor().process(x)):
        if t in frames:
            tracker.press(t)
        tracker.step(row)
    return tracker


ONE_SOUND = [(None, 1.0), ("a", 4.0), (None, 1.0)]


def test_a_press_is_a_border():
    x, _ = session(ONE_SOUND)
    assert [n for n, _, _ in run(x).insertions] == [1]
    tracker = run(x, presses=[3.2])
    (one, _, border), (two, begin, _) = tracker.insertions
    assert (one, two) == (1, 2) and border == begin
    assert 260 <= border <= 335              # people press a little too late


def test_the_sound_says_where_exactly():
    """Whoever presses early or late: the border is where the sound changes."""
    x, _ = session([(None, 1.0), ("a", 2.0), ("b", 2.0), (None, 1.0)])
    for press in (3.05, 3.2, 3.4):
        tracker = run(x, presses=[press])
        assert [n for n, _, _ in tracker.insertions] == [1, 2]
        assert abs(tracker.insertions[1][1] - 301) <= 6


def test_after_a_press_only_presses_count():
    """The border that VA has found itself is taken back."""
    x, _ = session([(None, 1.0), ("a", 1.5), ("b", 3.0), (None, 1.0)])
    assert len(run(x).insertions) == 2
    tracker = run(x, presses=[4.4])
    assert len(tracker.insertions) == 2
    assert abs(tracker.insertions[1][1] - 420) <= 35


@pytest.mark.parametrize("press", [0.5, 1.2, 5.5])
def test_presses_that_mean_nothing(press):
    """In the air, or when the needle has only just touched."""
    x, _ = session(ONE_SOUND)
    assert run(x, presses=[press]).insertions == run(x).insertions


def test_an_insertion_without_a_press_is_cut_as_usual():
    plan = [("a", 1.5), ("b", 1.5), (None, 1.0)]
    x, _ = session([(None, 1.0)] + plan + plan)
    tracker = run(x, presses=[2.7])
    assert [n for n, _, _ in tracker.insertions] == [1, 2, 1, 2]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_press_wins_over_pulling_out(seed):
    """The needle breaks through into something soft and the force falls, as if it
    was being pulled out. The person says: still inside, in a new layer."""
    slow, _ = hand([("air", 1.0), ("push", 3.0), ("pull", 0.7), ("rest", 2.0),
                    ("pull", 0.5), ("air", 1.0)], seed=seed)
    x = sound(8.2, pops=(4.1, 5.2, 5.9))
    alone, _ = run_with_force(x, slow)
    assert {n for n, _, _ in runs(alone.labels)} == {QUIET, 1}

    tracker = TissueTracker(NOISE)
    for t, (row, d) in enumerate(zip(FeatureExtractor().process(x), slow)):
        if t == 490:
            assert tracker._leaving                  # what it believes by itself
            tracker.press(t)
        tracker.step(row, slow=(1480.0 - d) / USB_FULL_SCALE_MV)
    assert [n for n, _, _ in runs(tracker.labels)] == [QUIET, 1, 2, QUIET]


def test_faint_tissue_is_held_only_if_wanted():
    """Something loud, then something so faint that the quick look loses it."""
    rng = np.random.RandomState(2)
    rate = SAMPLE_RATE
    x = np.concatenate([np.zeros(2 * rate), tissue("c", 1.0, rng, 0.01),
                        tissue("c", 3.0, rng, 0.0004), np.zeros(4 * rate)])
    x = x + 0.0008 * rng.randn(x.size)
    usual, slow = run(x), run(x, CONTACT_HOLD_VOTES=10.0)
    faint, air = slice(330, 590), slice(800, 1000)
    assert (usual.labels[faint] > 0).mean() < 0.2
    assert (slow.labels[faint] > 0).mean() > 0.9
    assert (slow.labels[air] > 0).mean() < 0.1


def test_presses_are_replayed_and_reach_the_tracker(tmp_path):
    x, _ = session(ONE_SOUND)
    with wave.open(str(tmp_path / "signal.wav"), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    with open(tmp_path / "marks.csv", "w", newline="") as f:
        csv.writer(f).writerows([["time_s"], ["3.200"]])
    recording = load_recording(str(tmp_path / "signal.wav"))
    assert recording.held == ((int(3.2 * SAMPLE_RATE), True),)

    for wanted, layers in ((True, 2), (False, 1)):
        store = SignalStore()
        worker, done = TissueWorker(store), threading.Event()
        worker.button_is_layer(wanted)
        worker.start()
        replay = Replay(store)
        replay.on_finished = done.set
        try:
            replay.start(recording)
            assert done.wait(10.0)
            time.sleep(0.4)
            assert store.marks(0, store.count) == [int(3.2 * SAMPLE_RATE)]
            assert len(worker._tracker.insertions) == layers
        finally:
            replay.stop()
            worker.stop()
            worker.join(2.0)


def test_marks_of_other_folders_are_ignored(tmp_path):
    """marks.csv only belongs to files that VA has saved itself."""
    x, _ = session([(None, 0.5)])
    for name in ("signal.npy", "other.npy"):
        np.save(tmp_path / name, x.astype(np.float32))
    (tmp_path / "marks.csv").write_text("time_s\n0.100\n")
    assert len(load_recording(str(tmp_path / "signal.npy")).held) == 1
    assert load_recording(str(tmp_path / "other.npy")).held == ()

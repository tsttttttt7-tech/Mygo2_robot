"""The clustering, tried on made-up "tissues" (filtered noise) and on the demo
file (a real needle)."""
import os

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from config import SAMPLE_RATE, TISSUE_BANDS
from replay import load_for_platform
from signal_store import SignalStore
from tissue_features import FeatureExtractor, measure_frame_noise
from tissue_tracker import QUIET, TissueTracker
from tissue_worker import TissueWorker

NOISE = measure_frame_noise()
COLORS = {"a": (200, 1500), "b": (2500, 9000), "c": (90, 350)}


def tissue(kind, seconds, rng, level=0.05):
    sos = butter(1, COLORS[kind], "bandpass", fs=SAMPLE_RATE, output="sos")
    x = sosfilt(sos, rng.randn(int(seconds * SAMPLE_RATE)))
    return level * x / x.std()


def session(plan, seed=0, floor=0.0008):
    """plan: list of (kind or None for quiet, seconds). -> signal, truth"""
    rng, parts, truth = np.random.RandomState(seed), [], []
    for kind, seconds in plan:
        n = int(seconds * SAMPLE_RATE)
        parts.append(np.zeros(n) if kind is None else
                     tissue(kind, seconds, rng, 0.05 * rng.uniform(0.6, 1.5)))
        truth += [kind] * n
    x = np.concatenate(parts)
    return x + floor * rng.randn(x.size), np.array(truth, dtype=object)


def run(x):
    tracker = TissueTracker(NOISE)
    for row in FeatureExtractor().process(x):
        tracker.step(row)
    return tracker


def names(tracker, truth):
    """Which label covers most of each true stretch: {kind: set of labels}."""
    hop, found, a = FeatureExtractor().hop, {}, 0
    kinds = truth[::hop][:tracker.frame]
    change = [i for i in range(1, len(kinds)) if kinds[i] != kinds[i - 1]]
    for b in change + [len(kinds)]:
        labels = tracker.labels[a + 3:b]
        found.setdefault(kinds[a], set()).add(int(np.bincount(labels).argmax()))
        a = b
    return found


APPLE_ORANGE = [(None, 1.0)] + [(k, s) for kind in "abaabbab"
                                for k, s in ((kind, 0.9), (None, 0.7))]


def test_two_tissues_get_two_numbers():
    x, truth = session(APPLE_ORANGE)
    found = names(run(x), truth)
    assert found == {None: {QUIET}, "a": {1}, "b": {2}}


def test_the_demo_shows_two_tissues():
    """Real needle sounds: zucchini and chicken, in the order of demo/ABOUT.txt."""
    here = os.path.dirname(os.path.abspath(__file__))
    demo = os.path.join(here, "..", "demo", "needle_demo.wav")
    tracker = run(load_for_platform(demo))
    order = [number for number, _, _ in tracker.insertions]
    assert order == [1, 2, 1, 1, 1, 2, 2, 2]


def test_one_tissue_stays_one():
    x, truth = session([(None, 1.0)] + [("a", 0.8), (None, 0.6)] * 6)
    assert names(run(x), truth) == {None: {QUIET}, "a": {1}}


def test_layers_inside_one_insertion():
    x, truth = session([(None, 1.0), ("a", 1.2), ("b", 1.2), (None, 1.0),
                        ("a", 1.2), ("b", 1.2), (None, 1.0)])
    assert names(run(x), truth) == {None: {QUIET}, "a": {1}, "b": {2}}


def test_knocks_and_silence_are_not_tissues():
    rng = np.random.RandomState(3)
    x = 0.0008 * rng.randn(12 * SAMPLE_RATE)
    for at in range(2, 11):                          # nine 3 ms knocks
        i = at * SAMPLE_RATE
        x[i:i + SAMPLE_RATE * 3 // 1000] += 0.3 * rng.randn(SAMPLE_RATE * 3 // 1000)
    assert np.all(run(x).labels == QUIET)


def test_push_harder_same_tissue():
    rng = np.random.RandomState(4)
    parts = [np.zeros(SAMPLE_RATE)]
    for level in (0.05, 0.03, 0.08, 0.05, 0.1):
        parts += [tissue("a", 0.9, rng, level), np.zeros(int(0.7 * SAMPLE_RATE))]
    x = np.concatenate(parts)
    tracker = run(x + 0.0008 * rng.randn(x.size))
    assert set(np.unique(tracker.labels)) == {QUIET, 1}


def test_tissue_heard_in_one_region_only():
    """A quiet, dull tissue that only lifts the low bands must be found."""
    rng = np.random.RandomState(5)
    parts = [np.zeros(SAMPLE_RATE)]
    for _ in range(3):
        parts += [tissue("c", 0.9, rng, 0.0012), np.zeros(int(0.7 * SAMPLE_RATE))]
    x = np.concatenate(parts)
    tracker = run(x + 0.0008 * rng.randn(x.size))
    assert len(tracker.insertions) == 3
    assert set(np.unique(tracker.labels)) == {QUIET, 1}


def test_narrow_sound_is_contact():
    """A tissue that hums in one narrow region (like wet foam, 200-300 Hz) and
    leaves the rest of the spectrum untouched must be found, too."""
    rng = np.random.RandomState(7)
    sos = butter(4, (210, 270), "bandpass", fs=SAMPLE_RATE, output="sos")
    hum = sosfilt(sos, rng.randn(int(1.2 * SAMPLE_RATE)))
    parts = [np.zeros(SAMPLE_RATE)]
    for _ in range(3):
        parts += [0.0015 * hum / hum.std(), np.zeros(int(0.7 * SAMPLE_RATE))]
    x = np.concatenate(parts)
    tracker = run(x + 0.0008 * rng.randn(x.size))
    assert len(tracker.insertions) == 3
    assert set(np.unique(tracker.labels)) == {QUIET, 1}


def test_threshold_follows_the_usual_loudness():
    """A faint sound (about 11 dB above quiet) counts as contact as long as
    nothing louder is known. Between loud insertions it is only handling noise."""
    def heard(first_level):
        rng = np.random.RandomState(9)
        parts = [np.zeros(SAMPLE_RATE)]
        for _ in range(3):
            parts += [tissue("a", 0.9, rng, first_level),
                      np.zeros(int(0.7 * SAMPLE_RATE))]
        start = sum(p.size for p in parts)
        parts += [tissue("a", 0.9, rng, 0.0009), np.zeros(SAMPLE_RATE // 2)]
        x = np.concatenate(parts)
        tracker = run(x + 0.0008 * rng.randn(x.size))
        i = start // FeatureExtractor().hop
        return (tracker.labels[i + 10:i + 85] > 0).mean()

    assert heard(first_level=0.0009) > 0.9
    assert heard(first_level=0.08) < 0.1


def test_needle_already_touching_at_the_start():
    """Quiet is learned wrongly, but repairs itself at the first pause."""
    x, truth = session([("a", 1.0), (None, 1.2), ("a", 0.9), (None, 0.7),
                        ("b", 0.9), (None, 0.7)])
    skip = int(1.4 * SAMPLE_RATE)
    hop = FeatureExtractor().hop
    labels = run(x).labels[skip // hop:]
    kinds = truth[skip::hop][:labels.size]
    for kind in "ab":
        assert (labels[kinds == kind] > 0).mean() > 0.9
    assert (labels[[k is None for k in kinds]] == QUIET).mean() > 0.9


@pytest.mark.parametrize("louder", [7, 8, 9, 10, 11, 12, 14, 16, 20])
def test_a_fan_is_not_a_tissue(louder):
    """A machine is switched on for good, and quiet gets this many dB louder:
    that becomes the new quiet, and the tissues are still found on top of it."""
    rng = np.random.RandomState(6)
    x, truth = session([(None, 1.0), ("a", 0.9), (None, 5.5), ("a", 0.9),
                        (None, 0.8), ("b", 0.9), (None, 0.8)], seed=6)
    on = int(2.5 * SAMPLE_RATE)
    fan = 0.0008 * np.sqrt(10 ** (louder / 10) - 1)
    x[on:] += fan * rng.randn(x.size - on)
    hop = FeatureExtractor().hop
    tracker = run(x)
    assert len(tracker.insertions) == 3                      # not the fan itself
    labels = tracker.labels
    kinds = truth[::hop][:labels.size]
    late = np.arange(labels.size) > (on + 3.6 * SAMPLE_RATE) / hop
    quiet = np.array([k is None for k in kinds])
    assert (labels[late & quiet] == QUIET).mean() > 0.9
    for kind in "ab":
        assert (labels[late & (kinds == kind)] > 0).mean() > 0.9


def test_a_whistle_is_not_a_tissue():
    """A machine that whistles on one note is switched on for good: it fills
    only a few bands, but it is far too even for a needle."""
    x, truth = session([(None, 1.0), ("a", 0.9), (None, 5.5), ("a", 0.9),
                        (None, 0.8), ("b", 0.9), (None, 0.8)], seed=8)
    on = int(2.5 * SAMPLE_RATE)
    x[on:] += 0.01 * np.sin(2 * np.pi * 1030 * np.arange(x.size - on) / SAMPLE_RATE)
    hop = FeatureExtractor().hop
    labels = run(x).labels
    kinds = truth[::hop][:labels.size]
    late = np.arange(labels.size) > (on + 3.6 * SAMPLE_RATE) / hop
    quiet = np.array([k is None for k in kinds])
    assert (labels[late & quiet] == QUIET).mean() > 0.9
    for kind in "ab":
        assert (labels[late & (kinds == kind)] > 0).mean() > 0.9


def test_a_tap_does_not_start_a_tissue():
    """Short, loud and different from everything else: still not a tissue."""
    x, _ = session([(None, 1.0), ("a", 0.9), (None, 0.7), ("b", 0.12),
                    (None, 0.7), ("a", 0.9), (None, 0.7), ("b", 0.15),
                    (None, 0.7)])
    assert set(np.unique(run(x).labels)) <= {QUIET, 1}


def test_slider_fewer_and_more_tissues():
    """Moving the slider regroups what was already heard, at once."""
    x, _ = session(APPLE_ORANGE)
    tracker = run(x)

    def count(level):
        tracker.set_sensitivity(level)
        return len({number for number, _, _ in tracker.insertions})

    counts = [count(level) for level in (-6, -3, 0, 3)]
    assert counts == sorted(counts) and counts[0] == 1 and counts[2] == 2
    assert count(0) == 2


def test_a_long_session_does_not_invent_tissues():
    x, truth = session([(None, 1.0)] + [(k, s) for kind in "abbabaabab" * 3
                                        for k, s in ((kind, 0.5), (None, 0.5))])
    assert names(run(x), truth) == {None: {QUIET}, "a": {1}, "b": {2}}


def test_features_do_not_depend_on_packets():
    x, _ = session(APPLE_ORANGE[:4])
    whole = FeatureExtractor().process(x)
    parts, ex, i, rng = [], FeatureExtractor(), 0, np.random.RandomState(0)
    while i < x.size:
        n = rng.randint(1, 2000)
        parts.append(ex.process(x[i:i + n]))
        i += n
    assert whole.shape[1] == TISSUE_BANDS
    assert np.allclose(np.concatenate(parts), whole, atol=1e-8)


def test_worker_labels_line_up_with_the_sound():
    """The change of color must sit where the sound changes (+-30 ms)."""
    x, truth = session(APPLE_ORANGE[:5])
    store = SignalStore()
    worker = TissueWorker(store)
    worker.start()
    try:
        for i in range(0, x.size, 2000):
            store.write(x[i:i + 2000])
        for _ in range(200):
            if worker._next + worker.hop > store.count:
                break
            worker._quit.wait(0.02)
        labels = worker.labels_at(np.arange(x.size))
        starts = np.flatnonzero(np.diff((labels > 0).astype(int)) == 1)
        touching = np.array([kind is not None for kind in truth], dtype=int)
        real = np.flatnonzero(np.diff(touching) == 1)
        assert starts.size == real.size
        assert np.abs(starts - real).max() < 0.03 * SAMPLE_RATE
        cut = worker.segments(0, x.size)
        assert [s[0] for s in cut] == [0, 1, 0, 2, 0]
    finally:
        worker.stop()


def test_a_short_stop_is_the_same_insertion():
    """The needle stops for a moment: shown as quiet, but not counted twice."""
    x, _ = session([(None, 1.0), ("a", 0.9), (None, 0.2), ("a", 0.9), (None, 0.8),
                    ("a", 0.9), (None, 0.8)])
    worker = TissueWorker(SignalStore())
    for row in FeatureExtractor().process(x):
        worker._tracker.step(row)
    assert len(worker._tracker.insertions) == 3
    ready, tissues = worker.status()
    seconds, times = tissues[1]
    assert ready and times == 2 and seconds == pytest.approx(2.7, abs=0.15)


def test_new_session_starts_from_one():
    x, _ = session(APPLE_ORANGE[:4])
    tracker = TissueTracker(NOISE)
    rows = FeatureExtractor().process(x)
    for row in rows:
        tracker.step(row)
    tracker.reset()
    assert tracker.frame == 0 and not tracker.insertions
    for row in rows:
        tracker.step(row)
    assert 1 in tracker.labels


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_broken_numbers_do_no_harm(bad):
    x, _ = session(APPLE_ORANGE[:3])
    x[SAMPLE_RATE // 2:SAMPLE_RATE // 2 + 50] = bad
    store = SignalStore()
    store.write(x)
    assert np.isfinite(store.read(0, store.count)).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_faint_soft_tissue_is_heard(seed):
    """Soft tissue may be only 11 dB louder than the sensor's own noise."""
    rng = np.random.RandomState(seed)
    x = 0.0008 * rng.randn(6 * SAMPLE_RATE)
    x[2 * SAMPLE_RATE:4 * SAMPLE_RATE] += tissue("a", 2.0, rng, 0.0009)
    labels = run(x).labels
    assert np.mean(labels[205:395] > 0) > 0.8
    assert np.mean(labels[:195] == QUIET) > 0.95
    assert np.mean(labels[410:] == QUIET) > 0.95


@pytest.mark.parametrize("level, heard", [(-3, False), (3, True)])
def test_contact_slider(level, heard):
    """Hardly audible contact: only shown when the slider is on the right."""
    rng = np.random.RandomState(6)
    x = 0.0008 * rng.randn(6 * SAMPLE_RATE)
    x[2 * SAMPLE_RATE:4 * SAMPLE_RATE] += tissue("a", 2.0, rng, 0.0006)
    tracker = TissueTracker(NOISE)
    tracker.set_hearing(level)
    for row in FeatureExtractor().process(x):
        tracker.step(row)
    share = np.mean(tracker.labels[205:395] > 0)
    assert share > 0.8 if heard else share < 0.1


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gentle_start_is_heard(seed):
    """The needle enters so gently that the sound grows from nothing within a
    whole second. "Quiet" must not follow it."""
    rng = np.random.RandomState(seed)
    sound = tissue("a", 3.0, rng, 0.0010)
    sound *= np.minimum(np.arange(sound.size) / SAMPLE_RATE, 1.0)
    x = 0.0008 * rng.randn(6 * SAMPLE_RATE)
    x[2 * SAMPLE_RATE:5 * SAMPLE_RATE] += sound
    labels = run(x).labels
    assert np.mean(labels[310:490] > 0) > 0.9
    assert np.mean(labels[:195] == QUIET) > 0.95
    assert np.mean(labels[520:] == QUIET) > 0.95


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_steady_tone_does_not_erase_the_insertion(seed):
    """A faint steady tone (a motor) starts with the contact and stays. It is no
    tissue, but it must not take the insertion with it."""
    rng = np.random.RandomState(seed)
    x = 0.0008 * rng.randn(12 * SAMPLE_RATE)
    on, off = int(3.5 * SAMPLE_RATE), int(4.6 * SAMPLE_RATE)
    x[on:] += 0.0001 * np.sin(2 * np.pi * 125 * np.arange(x.size - on)
                              / SAMPLE_RATE)
    x[on:off] += tissue("a", 1.1, rng, 0.0015)
    tracker = run(x)
    assert np.mean(tracker.labels[365:450] > 0) > 0.9
    assert np.mean(tracker.labels[480:] == QUIET) > 0.95
    assert len(tracker.insertions) == 1


def test_a_machine_does_not_erase_the_insertion_before_it():
    """A motor starts while the needle is still in the tissue: the motor becomes
    "quiet", the insertion stays."""
    rng = np.random.RandomState(7)
    parts = [np.zeros(SAMPLE_RATE), tissue("a", 1.0, rng),
             tissue("c", 6.0, rng, 0.01)]
    x = np.concatenate(parts) + 0.0008 * rng.randn(8 * SAMPLE_RATE)
    tracker = run(x)
    assert np.all(tracker.labels[110:190] == 1)
    assert np.all(tracker.labels[600:] == QUIET)

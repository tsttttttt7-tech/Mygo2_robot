"""The clustering, tried on made-up "tissues" (filtered noise) and on the demo
file (a real needle)."""
import os

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from config import SAMPLE_RATE, TISSUE_BANDS, TISSUE_LEARN_MOST
from replay import load_for_platform
from signal_store import SignalStore
from tissue_features import FeatureExtractor, measure_frame_noise
from tissue_groups import keep_numbers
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


def run(x, **settings):
    tracker = TissueTracker(NOISE, settings=settings)
    for row in FeatureExtractor().process(x):
        tracker.step(row)
    return tracker


# the rule about machines, with 3 s instead of 10 s to keep the tests short
MACHINE = {"QUIET_EVEN_SEC": 3.0}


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
    order, ended = [], None                  # pieces that touch count once
    for number, first, last in tracker.insertions:
        if not order or number != order[-1] or first != ended:
            order.append(number)
        ended = last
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
    tracker = run(x, **MACHINE)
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
    labels = run(x, **MACHINE).labels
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


@pytest.mark.parametrize("groups, before, after", [
    ([1, 2, 1, 2], [1, 2, 1, 2], [1, 2, 1, 2]),        # nothing new
    ([2, 1, 2, 1], [1, 2, 1, 2], [1, 2, 1, 2]),        # the group's name is no matter
    ([1, 1, 1, 2], [3, 1, 3, 2], [1, 1, 1, 2]),        # 3 and 1 are one: 1 stays
    ([1, 1, 1, 1], [1, 2, 2, 2], [2, 2, 2, 2]),        # ... unless it was a small part
    ([1, 2, 2, 2], [1, 1, 1, 1], [2, 1, 1, 1]),        # split: the larger part stays
])
def test_numbers_stay(groups, before, after):
    length = [30, 100, 100, 100]
    assert keep_numbers(np.array(groups), np.array(before), length, 8).tolist() \
        == after


def test_fewer_and_more_tissues():
    """TISSUE_SENSITIVITY: a change regroups what was already heard, at once."""
    x, _ = session(APPLE_ORANGE)
    tracker = run(x)

    def count(level):
        tracker.set_sensitivity(level)
        return len({number for number, _, _ in tracker.insertions})

    counts = [count(level) for level in (-6, -3, 0, 3)]
    assert counts == sorted(counts) and counts[0] == 1 and counts[2] == 2
    assert count(0) == 2


def test_a_short_contact_follows_its_tissue():
    """It is too short to start a tissue of its own, so it is shown as the one it
    sounds like - also after everything was regrouped."""
    x, _ = session(APPLE_ORANGE + [("b", 0.18), (None, 0.7)])
    tracker = run(x)
    first = int(100 * sum(seconds for _, seconds in APPLE_ORANGE))
    short = slice(first + 3, first + 16)
    assert np.all(tracker.labels[short] == 2)
    tracker.set_sensitivity(-6)                       # only one tissue is left
    assert np.all(tracker.labels[short] == 1)
    tracker.set_sensitivity(0)
    assert np.all(tracker.labels[short] == 2)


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
        worker._methods.step(row)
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
def test_contact_sensitivity(level, heard):
    """Hardly audible contact: only shown with a high CONTACT_SENSITIVITY."""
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
    tracker = run(x, **MACHINE)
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
    tracker = run(x, **MACHINE)
    assert np.all(tracker.labels[110:190] == 1)
    assert np.all(tracker.labels[600:] == QUIET)


def test_layers_on_a_shaking_table():
    """While the needle touches, a 120 Hz vibration of the table is much louder
    than anything the tissue does. The crackling layer in between two silent
    ones must be found all the same - and also shown while it happens."""
    rng = np.random.RandomState(11)
    x = 0.0008 * rng.randn(9 * SAMPLE_RATE)
    a, b, c, d = (int(t * SAMPLE_RATE) for t in (1.5, 3.5, 5.0, 7.0))
    t = np.arange(d - a) / SAMPLE_RATE
    x[a:d] += 0.02 * np.sin(2 * np.pi * 120 * t) * (1 + 0.3 * np.sin(9 * t))
    x[b:c] += tissue("a", 1.5, rng, 0.003)
    tracker = TissueTracker(NOISE)
    live = []
    for row in FeatureExtractor().process(x):
        tracker.step(row)
        live.append(tracker.current)
    labels, live = tracker.labels, np.array(live)
    assert set(labels[165:340]) == {1} and set(labels[515:690]) == {1}
    assert np.mean(labels[355:495] == 2) > 0.97        # the borders fit
    assert np.mean(live[400:500] == 2) > 0.95          # noticed within 0.5 s
    assert np.mean(labels[715:] == QUIET) > 0.95


def test_a_crackling_layer_does_not_flicker():
    """Pops about every half second: one layer, not 1, 2, 1, 2, 1 ..."""
    rng = np.random.RandomState(12)
    parts = [np.zeros(SAMPLE_RATE), tissue("c", 1.5, rng, 0.01)]
    for _ in range(7):                                 # short pieces, taking turns
        parts += [tissue("b", 0.4, rng, 0.02), tissue("c", 0.4, rng, 0.01)]
    parts += [np.zeros(SAMPLE_RATE)]
    x = np.concatenate(parts) + 0.0008 * rng.randn(sum(p.size for p in parts))

    def layers(**settings):
        return len(run(x, **settings).insertions)

    assert layers(TISSUE_FLICKER_MS=0) > 6
    assert layers() <= 3


def test_saturated_moments_change_nothing():
    """The hand presses so hard that the converter is at its limit: the signal
    is dead flat, far below "quiet". That is not a new kind of silence."""
    x, truth = session([(None, 1.0), ("a", 2.4), (None, 1.0), ("a", 1.0),
                        (None, 1.0)], seed=13)
    a, b = int(1.8 * SAMPLE_RATE), int(2.6 * SAMPLE_RATE)
    x[a:b] = 0.0
    hop, window = FeatureExtractor().hop, FeatureExtractor().window
    tracker = TissueTracker(NOISE)
    for i, row in enumerate(FeatureExtractor().process(x)):
        end = (i + 1) * hop
        tracker.step(row, cut_off=a < end and end - window < b)
    labels = tracker.labels
    assert set(labels[110:335]) == {1}                 # goes on through the gap
    kinds = truth[::hop][:labels.size]
    quiet = np.array([k is None for k in kinds])
    assert np.mean(labels[quiet][40:] == QUIET) > 0.93


def test_the_worker_passes_on_what_was_cut_off():
    x, _ = session([(None, 1.0), ("a", 2.4), (None, 1.0)], seed=13)
    a, b = int(1.8 * SAMPLE_RATE), int(2.6 * SAMPLE_RATE)
    x[a:b] = 0.0
    cut = np.zeros(x.size, dtype=bool)
    cut[a:b] = True
    store = SignalStore()
    worker = TissueWorker(store)
    worker.start()
    try:
        for i in range(0, x.size, 2000):
            store.write(x[i:i + 2000], cut=cut[i:i + 2000])
        for _ in range(300):
            if worker._next + worker.hop > store.count:
                break
            worker._quit.wait(0.02)
        inside = worker.labels_at(np.arange(int(1.1 * SAMPLE_RATE),
                                            int(3.3 * SAMPLE_RATE), 400))
        assert set(inside) == {1}
    finally:
        worker.stop()


def test_a_machine_becomes_quiet_after_the_standard_time():
    rng = np.random.RandomState(14)
    x = 0.0008 * rng.randn(14 * SAMPLE_RATE)
    x[SAMPLE_RATE:] += 0.004 * rng.randn(x.size - SAMPLE_RATE)
    labels = run(x).labels
    assert np.mean(labels[1250:] == QUIET) > 0.95


# --- how even is the sound inside the layers? ------------------------------------------
def heard_so_far(rows):
    """A tracker that has just heard these rows (frames x bands) in one contact."""
    tr = TissueTracker(NOISE)
    tr._sums_start = 0
    tr._weights = np.arange(len(rows) + 1.0)
    tr._sums = np.concatenate([np.zeros((1, rows.shape[1])), np.cumsum(rows, axis=0)])
    return tr


def test_a_border_is_not_unevenness():
    """An even layer, a crackling one, and two even layers one after the other."""
    rng, cuts = np.random.RandomState(0), np.arange(40, 361, 4)
    even, high = 40.0 + rng.randn(400, len(NOISE)), np.linspace(-25.0, 25.0, len(NOISE))
    waves = even + np.sin(np.arange(400) / 13.0)[:, None] * high
    step = even + (np.arange(400) >= 208)[:, None] * high
    of = {name: heard_so_far(x)._unevenness(0, cuts, 400)
          for name, x in (("even", even), ("waves", waves), ("step", step))}
    assert (of["even"] == 1.0).all() and of["waves"].min() > 2.0
    assert of["step"][list(cuts).index(208)] == 1.0             # the right border ...
    assert of["step"].max() > 1.3                               # ... and a wrong one


def test_unevenness_is_remembered_but_not_for_ever():
    waves = np.sin(np.arange(3000) / 13.0)[:, None] * np.linspace(-25.0, 25.0, len(NOISE))
    tr, cut = heard_so_far(40.0 + waves), np.array([40])
    before = float(tr._unevenness(0, cut, 80)[0])
    for first in range(0, 2901, 100):
        tr._learn_unevenness(first, first + 100)
    assert tr._uneven[1] == TISSUE_LEARN_MOST                   # not more than so many
    assert float(tr._unevenness(0, cut, 80)[0]) > before + 0.5
    tr.reset()
    assert not tr._uneven.any()                                 # another session
    off = TissueTracker(NOISE, settings={"TISSUE_LEARN_BLOCKS": 0.0})
    assert off._unevenness(0, cut, 80) == 1.0

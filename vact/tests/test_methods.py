"""The four methods side by side: they share the contact, and each one finds the tissues."""
import numpy as np
import pytest

import config
from border_finders import BayesianBorders, Cusum
from picture_features import LATE, SILENT, TABLES, PictureFeatures
from signal_store import SignalStore
from test_tissue import NOISE, names, session
from tissue_features import FeatureExtractor
from tissue_methods import METHODS, TissueMethods
from tissue_tracker import QUIET, TissueTracker
from tissue_worker import TissueWorker

PLAN = [(None, 1.0), ("a", 1.5), (None, 0.8), ("b", 1.5), (None, 0.8), ("a", 1.5),
        (None, 0.8), ("b", 1.5), (None, 1.0)]


def run(x, presses=(), layers=True):
    """presses: in seconds."""
    methods = TissueMethods(NOISE)
    methods.find_layers(layers)
    for t, row in enumerate(FeatureExtractor().process(x)):
        if t in [int(p * 100) for p in presses]:
            methods.press(t)
        methods.step(row)
    return methods


@pytest.fixture(scope="module")
def two_tissues():
    x, truth = session(PLAN)
    return x, truth, run(x)


class Shown:
    """The labels of one method, in the form that names() wants."""

    def __init__(self, methods, name):
        self.labels = methods.labels(name)
        self.frame = self.labels.size


def test_every_method_finds_a_new_layer():
    for seed in range(3):
        x, _ = session([(None, 1.0), ("a", 1.5), ("b", 1.5), (None, 1.0)], seed)
        methods = run(x)
        for name in METHODS:
            (one, _, border), (two, begin, _) = methods.insertions(name)
            assert (one, two) == (1, 2) and border == begin, name
            assert abs(border - 251) <= 15, name


@pytest.mark.parametrize("name", [m for m in METHODS if m != "rocket"])
def test_the_same_tissue_again_gets_the_same_number(two_tissues, name):
    """Not asked from "rocket": it needs the crackles of a real needle, this made-up even
    noise confuses it."""
    _, truth, methods = two_tissues
    assert names(Shown(methods, name), truth) == {None: {0}, "a": {1}, "b": {2}}
    assert [n for n, _, _ in methods.insertions(name)] == [1, 2, 1, 2]


def test_va_is_the_same_as_alone(two_tissues):
    x, _, methods = two_tissues
    alone = TissueTracker(NOISE)
    for row in FeatureExtractor().process(x):
        alone.step(row)
    assert np.array_equal(alone.labels, methods.labels("va"))
    assert alone.insertions == methods.insertions("va")


def test_all_have_the_same_contact(two_tissues):
    _, _, methods = two_tissues
    touching = methods.labels("va") > QUIET
    for name in METHODS:
        labels = methods.labels(name)
        assert labels.size == touching.size
        assert np.array_equal(labels > QUIET, touching)


@pytest.mark.parametrize("name", METHODS)
def test_borders_that_were_told(name):
    """One sound, but the person has pressed: a border for every method. And the borders
    that the method has found itself do not count any more."""
    x, _ = session([(None, 1.0), ("a", 4.0), (None, 1.0)])
    (_, _, border), (_, begin, _) = run(x, presses=[3.2]).insertions(name)
    assert border == begin and 260 <= border <= 335
    x, _ = session([(None, 1.0), ("a", 1.5), ("b", 3.0), (None, 1.0)])
    pieces = run(x, presses=[4.4]).insertions(name)
    assert len(pieces) == 2 and abs(pieces[1][1] - 420) <= 35


def test_find_layers_off():
    x, _ = session([(None, 1.0), ("a", 1.5), ("b", 1.5), (None, 1.0)])
    for layers in (True, False):
        methods = run(x, layers=layers)
        for name in METHODS:
            assert len(methods.insertions(name)) == (2 if layers else 1), name


def test_new_session_forgets_everything(two_tissues):
    x, _, methods = two_tissues
    before = {name: methods.labels(name).copy() for name in METHODS}
    again = run(x)
    again.reset()
    assert all(again.labels(name).size == 0 for name in METHODS)
    assert not any(again.insertions(name) for name in METHODS)
    for row in FeatureExtractor().process(x):
        again.step(row)
    for name in METHODS:
        assert np.array_equal(again.labels(name), before[name]), name


def test_the_worker_can_switch_at_any_time():
    """What is over already changes, too, and nothing is lost by switching."""
    x, _ = session(PLAN)
    worker = TissueWorker(SignalStore())
    assert worker.method == config.TISSUE_METHOD == "vact"
    rows = FeatureExtractor().process(x)
    for k, row in enumerate(rows):
        worker.method = METHODS[(k // 37) % len(METHODS)]           # somebody plays with the list
        worker._methods.step(row)
    alone, at = run(x), np.arange(0, x.size - 3000, 100)
    for name in METHODS:
        worker.method = name
        labels = worker.labels_at(at)
        assert np.array_equal(labels, worker.labels_at(at, name))
        assert np.array_equal(worker._methods.labels(name), alone.labels(name))
        ready, tissues = worker.status()
        assert ready and worker.status(name) == (ready, tissues)
        pieces = [s[0] for s in worker.segments(0, x.size)]
        if name != "rocket":
            assert [times for _, times in tissues.values()] == [2, 2]
            assert pieces == [0, 1, 0, 2, 0, 1, 0, 2, 0]


# --- the parts -----------------------------------------------------------------------
def test_picture_features_are_what_they_say():
    """The quick way with prepared tables = the definition, written down with loops."""
    rng, tables = np.random.RandomState(3), np.load(TABLES)
    picture = PictureFeatures(vars(config), 0.01)
    levels = np.cumsum(rng.randn(30, 26), axis=0) * 2.0 + 40.0
    weights = rng.uniform(0.1, 1.0, 30)
    for row, w in zip(levels, weights):
        got = picture.step(row, w)
    n, bands = 30, 26

    def mean(rows, late):                                # all are younger than 0.4 s
        w = weights[:n - late]
        return w @ rows / w.sum()

    # rocket: the filter lies on the 9 columns that begin with this moment
    late, rows = LATE, []
    w = np.cumsum(weights)[:, None]
    relative = (levels - np.cumsum(weights[:, None] * levels, axis=0) / w) / 8.0
    filters = tables["filters"].astype(float)
    for t in range(n - late):
        row = []
        for f, limit in zip(filters, tables["limits"]):
            answer = np.array([sum(
                f[c, j] * relative[t + c, min(max(b + j - f.shape[1] // 2, 0), bands - 1)]
                for c in range(f.shape[0]) for j in range(f.shape[1]))
                for b in range(bands)])
            row += [(answer[:13] > limit).mean(), (answer[13:] > limit).mean(),
                    np.abs(answer).mean()]
        rows.append(np.array(row) @ tables["rocket_directions"])
    assert np.allclose(got, mean(np.array(rows), late), atol=1e-4)
    assert SILENT < weights.min()


@pytest.mark.parametrize("finder", [
    Cusum(np.full(7, 4.0), 2.0, 40.0, 40),
    BayesianBorders(np.full(7, 4.0), np.full(7, 9.0), 0.001, 0.02, 250)])
def test_border_finders(finder):
    """A step is found where it is. In one sound there is nothing to be found, also when
    it lasts longer (8 s) than the memory of the Bayesian finder (2.5 s)."""
    rng = np.random.RandomState(0)
    for step, length in ((0.0, 800), (4.0, 200), (4.0, 600)):
        finder.start()
        x = 2.0 * rng.randn(length + 200, 7)
        x[length:] += step
        found = [(t, cut) for t in range(length + 200)
                 for cut in [finder.step(t, x[t], 1.0)] if cut is not None]
        if step:
            noticed, cut = found[0]
            assert abs(cut - length) <= 25 and length < noticed < length + 100
        else:
            assert not found

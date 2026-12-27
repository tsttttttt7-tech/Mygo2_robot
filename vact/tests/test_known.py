"""VACT with known tissues: it learns names from marked recordings, tests itself before it is
trusted, and never looks ahead."""
import numpy as np
import pytest

import teach
from config import SAMPLE_RATE
from known_tissues import (LAG, START, TRIES, Known, KnownMethod, averaged, backward, follow,
                           forward, named, sorted_right, tries)
from known_tissues import teach as learn_all
from offline import Heard, run
from test_tissue import session
from tissue_features import FeatureExtractor
from tissue_methods import TissueMethods

ORDER = ("abab", "ba", "aab", "bba")


def heard(x):
    extract = FeatureExtractor()
    rows = extract.process(x)
    n = len(rows)
    middle = (np.arange(1, n + 1) * extract.hop - extract.window / 2.0) / SAMPLE_RATE
    return Heard(rows, np.zeros(n, bool), np.full(n, np.nan), middle)


def recording(order, seed):
    """One insertion through several layers."""
    plan = [(None, 1.0)] + [(k, 1.2) for k in order] + [(None, 0.8)]
    x, _ = session(plan, seed)
    parts = [(k, 1.0 + 1.2 * i, 2.2 + 1.2 * i) for i, k in enumerate(order)]
    return heard(x), parts


@pytest.fixture(scope="module")
def lessons():
    recordings = [recording(o, i) for i, o in enumerate(ORDER)]
    return recordings, [teach.hear(h, parts) for h, parts in recordings]


@pytest.fixture(scope="module")
def taught(lessons):
    return learn_all([s for s, _ in lessons[1]], [u for _, u in lessons[1]])


def test_it_learns_names_and_is_trusted(taught):
    assert taught.model.names == ["a", "b"]
    assert taught.trusted and taught.names_right > 0.9
    h, parts = recording("baba", 9)                      # never heard before
    sound, _ = teach.hear(h, parts)
    assert named(sound, taught.model.names, follow(taught.model, sound)[1]) > 0.9


def test_wrong_marks_are_not_trusted(lessons):
    """Names that were given by chance teach nothing. It has to notice that itself."""
    heard_, untaught = zip(*lessons[1])
    rng = np.random.RandomState(1)
    wrong = [s._replace(parts=[(str(rng.choice(["x", "y", "z"])), a, b)
                               for _, a, b in s.parts]) for s in heard_]
    assert not learn_all(wrong, untaught).trusted


def test_live_is_the_same_as_all_at_once(lessons, taught):
    """KnownMethod inside the app, frame by frame = follow(), which the self-test uses."""
    for (h, _), (sound, untaught) in zip(*lessons):
        said = run(h, None, ("vact",), known=taught.model)["vact"]
        end, live = follow(taught.model, sound)
        assert np.array_equal(said.live, live) and np.array_equal(said.end, end)
        assert np.array_equal(run(h, None, ("vact",))["vact"].live, untaught)


def test_nothing_looks_ahead(lessons, taught):
    h, _ = lessons[0][0]
    whole = run(h, None, ("vact",), known=taught.model)["vact"].live
    for n in (180, 333, 420):
        cut = Heard(*(part[:n] for part in h))
        shown = run(cut, None, ("vact",), known=taught.model)["vact"].live
        assert np.array_equal(shown[:n - LAG], whole[:n - LAG])


def test_the_markov_model_is_right():
    """Against the definition: the sum over all possible ways through the tissues."""
    import itertools
    rng = np.random.RandomState(0)
    e, chance, first = rng.uniform(0.1, 1.0, (6, 3)), rng.uniform(0.1, 0.5, 6), \
        np.array([0.5, 0.3, 0.2])

    class Model:
        pass
    model = Model()
    model.first = first
    total = np.zeros((6, 3))
    for way in itertools.product(range(3), repeat=6):
        p = first[way[0]] * e[0, way[0]]
        for q in range(1, 6):
            p *= (1 - chance[q] if way[q] == way[q - 1] else chance[q] / 2) * e[q, way[q]]
        for q, k in enumerate(way):
            total[q, k] += p
    assert np.array_equal(backward(forward(model, e, chance), e, chance), total.argmax(1))
    for lag in (1, 3):                                    # and with a limited view
        short = backward(forward(model, e, chance), e, chance, lag)
        for q in range(6):
            stop = min(q + lag + 1, 6)
            assert short[q] == backward(forward(model, e[:stop], chance[:stop]), e[:stop],
                                        chance[:stop])[q]


def test_average_counts_loud_moments_more(lessons):
    sound, _ = lessons[1][0]
    first, _, over = sound.visits[0]
    got, keep = averaged(sound, 20.0), np.exp(-1.0 / 20.0)
    q = first + 60
    w = sound.w[first:q + 1] * keep ** np.arange(60, -1, -1)
    assert np.allclose(got[q], w @ sound.x[first:q + 1] / w.sum())
    assert not got[:first].any()


def test_saved_and_loaded(tmp_path, taught, lessons):
    path = str(tmp_path / "known.npz")
    assert Known.load(path) is None
    taught.model.save(path)
    again, sound = Known.load(path), lessons[1][0][0]
    assert again.names == taught.model.names and again.settings == taught.model.settings
    assert np.array_equal(follow(again, sound)[0], follow(taught.model, sound)[0])


def test_a_person_tells_the_border(taught, lessons):
    """From the first press on, only the presses are borders. And without "find layers",
    an insertion has one tissue."""
    sound, _ = lessons[1][1]                              # b, then a
    first, last, _ = sound.visits[0]

    def go(layers=True, press=None):
        method = KnownMethod(taught.model)
        method.find_layers = layers
        method.begin(first)
        for q in range(first, last):
            method.step(q, sound.x[q], sound.w[q], sound.pop[q])
            if q == press:
                method.border(q - 10, q)
        method.end(last, last)
        return method.labels[first:last]
    share = np.bincount(go(), minlength=4) / (last - first)      # 3 = something new: only
    assert min(share[1], share[2]) > 0.3 and share[3] < 0.1       # for a moment at an edge
    assert len(set(go(layers=False))) == 1
    told = go(press=first + 60)
    assert set(np.flatnonzero(np.diff(told))) <= {49}


def test_scores():
    class S:
        times, parts = np.arange(100) / 10.0, [("a", 0.0, 5.0), ("b", 5.0, 10.0)]
    half = np.r_[np.full(50, 2), np.full(50, 1)]
    assert named(S, ["b", "a"], half) == 1.0 and named(S, ["a", "b"], half) == 0.0
    assert named(S, ["a"], np.ones(100, int)) == 0.5
    assert sorted_right(S, half) == 1.0 and sorted_right(S, np.ones(100, int)) == 0.5
    assert sorted_right(S, np.zeros(100, int)) == 0.0


def test_tries():
    assert len(tries()) == TRIES and tries()[0] == START and tries() == tries()


def test_names_from_the_folder():
    name = teach.names_for
    assert name("x/apple & squishy 3.5/raw_adc.npy", {1, 2}) == {1: "apple", 2: "squishy"}
    assert name("x/apple and squishy/raw_adc.npy", {1, 2}) == {1: "apple", 2: "squishy"}
    assert name("x/needle in apple and squishy/raw_adc.npy", {1, 2}) == {1: "T1", 2: "T2"}
    assert name("x/apple 1/raw_adc.npy", {1, 2}, ("skin",)) == {1: "skin", 2: "T2"}


def test_the_window_says_the_names(taught):
    from signal_store import SignalStore
    from tissue_worker import TissueWorker
    worker = TissueWorker(SignalStore(), taught.model)
    worker.method = "vact"
    assert [worker.name(k) for k in (0, 1, 2, 3)] == ["", "a", "b", "Something new"]
    assert worker.name(1, "va") == "" and TissueWorker(SignalStore()).name(1) == ""


def test_the_app_uses_what_it_was_taught(taught, monkeypatch, tmp_path):
    import known_tissues
    monkeypatch.setattr(known_tissues, "FILE", str(tmp_path / "vact_known.npz"))
    assert Known.load() is None
    taught.model.save()
    assert Known.load().names == ["a", "b"]


def test_new_session_forgets_nothing_it_was_taught(taught):
    from test_tissue import NOISE
    methods = TissueMethods(NOISE, known=taught.model)
    methods.reset()
    assert methods._simple["vact"].model is taught.model

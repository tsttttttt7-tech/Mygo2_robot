"""VACT: the texture numbers, the border finders, the second look, and: no look ahead."""
import numpy as np
import pytest

import config
from config import SAMPLE_RATE
from test_methods import PLAN, run
from test_tissue import NOISE, session
from texture_features import FLOOR, GREYS, PAIRS, SILENT, STEP, TABLES, TOP, TextureFeatures
from tissue_features import FeatureExtractor
from tissue_methods import METHODS, TissueMethods
from vact import FULL, VactEars, VactMethod


def test_texture_is_what_it_says():
    """The quick way, frame by frame = the definition, written down with loops. Also when
    the picture is full and old columns are forgotten."""
    rng, tables = np.random.RandomState(3), np.load(TABLES)
    levels = np.cumsum(rng.randn(100, 26), axis=0) + 40.0
    weights, quiet = rng.uniform(0.001, 1.0, 100), np.full(26, 25.0)
    ears = TextureFeatures()
    for n, (row, w) in enumerate(zip(levels, weights), 1):
        got = ears.step(row, w, quiet)
        if n not in (1, 30, 100):
            continue
        p = np.clip(levels[:n] - quiet + FLOOR, 0.0, TOP)
        grey = np.minimum(p / STEP, GREYS - 1).astype(int)
        w, numbers = np.maximum(weights[:n], SILENT), []
        seen = range(max(0, n - 40), n)
        for back, up in PAIRS:
            share = np.zeros((GREYS, GREYS))
            for t in seen:
                for b in range(26 - up):
                    share[grey[t, b], grey[max(t - back, 0), b + up]] += \
                        w[t] / w[seen].sum() / (26 - up)
            a, b = np.mgrid[:GREYS, :GREYS]
            ma, mb = (share * a).sum(), (share * b).sum()
            sa = np.sqrt((share * a * a).sum() - ma ** 2 + 1e-3)
            sb = np.sqrt((share * b * b).sum() - mb ** 2 + 1e-3)
            numbers += [(share * (a - b) ** 2).sum(), (share / (1.0 + (a - b) ** 2)).sum(),
                        (share ** 2).sum(), -(share * np.log(share + 1e-6)).sum(),
                        ((share * a * b).sum() - ma * mb) / (sa * sb), ma, sa]
        want = np.clip((np.array(numbers) - tables["mean"]) @ tables["directions"],
                       tables["low"], tables["high"])
        assert np.allclose(got, want, atol=1e-6), n
    ears.reset()
    first = ears.step(levels[0], weights[0], quiet)      # nothing is left of before
    assert np.array_equal(first, TextureFeatures().step(levels[0], weights[0], quiet))


def test_nothing_looks_ahead():
    """What is shown at a moment is the same whether or not the recording goes on."""
    x, _ = session([(None, 1.0), ("a", 1.0), ("b", 1.0), (None, 0.8), ("a", 1.0),
                    (None, 0.6)])
    whole = [None] * 2000

    def shown(signal, keep):
        methods = TissueMethods(NOISE)
        rows = FeatureExtractor().process(signal)
        for t, row in enumerate(rows):
            methods.step(row)
            keep[t] = methods.labels("vact").copy()
        return len(rows)

    n = shown(x, whole)
    for part in (0.35, 0.6, 0.85):
        piece = [None] * 2000
        m = shown(x[:int(part * x.size)], piece)
        assert 0 < m < n
        assert all(np.array_equal(a, b) for a, b in zip(piece[:m], whole[:m]))


def a_method(order=0.01):
    ears = VactEars(np.eye(26)[:, :7] / 5.0, np.full(7, 1.0), np.full(7, 9.0), 1.0)
    return ears, VactMethod(ears, (1.3, 0.6), (20.0, 30.0), 43, 30, 2.0, order,
                            2.0, 60, 10.0, 4.0, 8, 25, 10)


def listen(method, t, frames, sound, wobble=0.3, seed=0):
    rng = np.random.RandomState(seed + t)
    for _ in range(frames):
        method.step(t, sound + wobble * rng.randn(sound.size), 1.0)
        t += 1
    return t


def test_a_converter_at_its_limit_is_no_new_texture():
    """VA repeats the last sound then, which would look perfectly even."""
    x, _ = session([(None, 1.0), ("a", 3.0), (None, 1.0)])
    x[int(2.0 * SAMPLE_RATE):int(2.8 * SAMPLE_RATE)] = 0.0
    extract = FeatureExtractor()
    methods = TissueMethods(NOISE)
    for t, row in enumerate(extract.process(x)):
        end = (t + 1) * extract.hop
        methods.step(row, 2.0 * SAMPLE_RATE < end
                     and end - extract.window < 2.8 * SAMPLE_RATE)
    assert [n for n, _, _ in methods.insertions("vact")] == [1]


def test_the_first_frames_count_less():
    """... of every layer, also if the border was noticed later."""
    ears, method = a_method()
    x = np.zeros(ears.size)
    method.begin(0)
    t = listen(method, 0, 150, x, 0.0)
    x[ears.texture] = 8.0
    t = listen(method, t, 150, x, 0.0)
    method.end(t, t)
    first, second = method._layers
    for layer in (first, second):
        n = layer.last - layer.first
        assert layer.weight == pytest.approx(
            n - FULL + sum((k + 1) / FULL for k in range(FULL)))


def test_each_sign_is_a_border():
    """Texture, color or a pop: every one of them alone is enough. And without a sign,
    there is no border."""
    for sign in ("texture", "color", "pop", None):
        ears, method = a_method()
        before = np.zeros(ears.size)
        after = before.copy()
        if sign in ("texture", "color"):
            after[getattr(ears, sign)] = 8.0
        method.begin(0)
        t = listen(method, 0, 150, before)
        if sign == "pop":
            method.step(t, before, 1.0, pop=9.0)
            t += 1
        t = listen(method, t, 150, after)
        method.end(t, t)
        cuts = [a.first for a in method._layers[1:]]
        if sign is None:
            assert cuts == []
        else:
            assert len(cuts) == 1 and abs(cuts[0] - 150) <= 25, sign


def test_color_never_names_a_tissue():
    """It is only for borders."""
    ears, method = a_method()
    t = 0
    for color in (0.0, 50.0):
        x = np.zeros(ears.size)
        x[ears.color] = color
        method.begin(t)
        t = listen(method, t, 100, x)
        method.end(t, t)
        t += 10
    assert [a.number for a in method._layers] == [1, 1]


def test_the_second_look_repairs():
    """Two layers were called different tissues, but later ones show that it is one."""
    ears, method = a_method()
    t = 0
    for kind in (0, 1, 0, 1):
        x = np.zeros(ears.size)
        x[kind] = 30.0
        method.begin(t)
        t = listen(method, t, 80, x)
        method.end(t, t)
        t += 10
    assert [a.number for a in method._layers] == [1, 2, 1, 2]
    method._layers[2].number = 3                         # a mistake
    method._learn_again()
    assert method._known == 3
    method._second_look()
    assert [a.number for a in method._layers] == [1, 2, 1, 2] and method._known == 2
    for a in method._layers:                             # on the screen, too
        assert (method.labels[a.first:a.last] == a.number).all()


def test_the_numbers_have_no_gaps():
    """When a layer is taken back, the tissues behind it move up."""
    ears, method = a_method()
    t = 0
    for kind in (0, 1, 2):
        x = np.zeros(ears.size)
        x[kind] = 30.0
        method.begin(t)
        t = listen(method, t, 80, x)
        method.end(t, t)
        t += 10
    assert [a.number for a in method._layers] == [1, 2, 3]
    method._layers = method._layers[1:]                  # tissue 1 is gone
    method._before = method._number = 3
    method._learn_again()
    assert [a.number for a in method._layers] == [1, 2]
    assert method._before == method._number == method._known == 2


def test_it_is_the_standard():
    assert METHODS[0] == config.TISSUE_METHOD == "vact"
    x, _ = session(PLAN)
    assert [n for n, _, _ in run(x).insertions("vact")] == [1, 2, 1, 2]

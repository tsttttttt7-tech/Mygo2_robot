"""VACT: Vibro-Acoustic Clustering of Tissue. The method that came out of comparing 100
online methods on the same recordings.

The comparison showed two things. First, the TEXTURE of the wavelet picture tells tissues
apart better than its colors: is the sound even, crackling, cloudy? The best description was
one of the oldest, Haralick's (1973). Second, methods that first look for borders and then
compare whole layers beat all methods that judge every moment alone. So VACT takes the
contact, the force, the gate and the pops of VA (tissue_tracker.py), and puts on top of them:

  1. WHERE does a new layer begin? Three signs: the texture changes (CUSUM, Page 1954), the
     needle breaks through (a clear pop after silence), or the color changes. The last one is
     for the rare case that the texture stays the same.
  2. WHICH tissue is it? The average texture of the layer so far is compared with all
     tissues known, and with "this is a new one" (layer_method.py).
  3. At every pause a SECOND LOOK: all layers so far are grouped again from scratch, with
     VA's own grouping (tissue_groups.py). Early mistakes are repaired this way.

Everything happens frame by frame, and nothing looks ahead.
"""
import numpy as np

from border_finders import Cusum
from layer_method import LayerMethod
from texture_features import TextureFeatures
from tissue_groups import regroup

MEMORY = 100                 # so many layers are looked at again at a pause
FULL = 10                    # so many frames into a layer, a frame counts in full


class VactEars:
    """The numbers that VACT works with: texture, then color. One row per frame."""

    def __init__(self, to_color, color_noise, color_between, scale):
        self._to_color, self._scale = to_color, scale
        self._texture = TextureFeatures(to_color.shape[0])
        n = self._texture.size
        self.texture, self.color = slice(0, n), slice(n, n + color_noise.size)
        self.noise = np.concatenate([self._texture.noise, color_noise]) * scale ** 2
        self.between = np.concatenate([self._texture.between, color_between]) * scale ** 2
        self.size = self.noise.size

    def reset(self):
        self._texture.reset()

    @property
    def described(self):
        """All 28 numbers of the newest texture (for known_tissues.py)."""
        return self._texture.described

    def step(self, levels, weight, quiet):
        """levels: gated band levels, None = nobody listened. weight: how much was heard.
        quiet: usual level of every band while it is quiet."""
        color = np.zeros(self.size - self._texture.size) if levels is None \
            else levels @ self._to_color
        return self._scale * np.concatenate(
            [self._texture.step(levels, weight, quiet), color])


class LayerCusum(Cusum):
    """CUSUM on some of the numbers. The texture is an average over 0.4 s: at the beginning
    of a layer it rests on a few moments only, or still contains the layer before, and
    drifts. So nothing is measured in the first `settle` frames."""

    def __init__(self, part, noise, limit, votes, smooth, settle=0):
        super().__init__(noise[part], limit, votes, smooth)
        self._part, self._settle = part, settle

    def start(self):
        super().start()
        self._frames = 0

    def step(self, t, x, w):
        self._frames += 1
        if self._frames <= self._settle:
            self._calm = t
            return None
        cut = super().step(t, x[self._part], w)
        # Cusum looks half of `smooth` back. That is too far for the texture: it begins to
        # change with the very first new column
        return None if cut is None else min(cut + self._smooth // 4, t - 1)


class SeveralFinders:
    """Border finders side by side. When one has found a border, all begin a new layer."""
    memory = None
    heard = None                                 # all numbers of the newest frame

    def __init__(self, *finders):
        self._finders = finders

    def start(self):
        for one in self._finders:
            one.start()

    def step(self, t, _, w):
        cuts = [one.step(t, self.heard, w) for one in self._finders]
        found = [c for c in cuts if c is not None]
        if not found:
            return None
        self.start()
        return min(found)


class VactMethod(LayerMethod):
    def __init__(self, ears, limits, votes, smooth, settle, look_new, order, *rest):
        """limits, votes: for the texture and for the color, smooth: see Cusum. look_new,
        order: for the second look, readiness for a new tissue, and what a new order of the
        layers costs (see tissue_groups.py). rest: new, shortest, again, pop, most, least,
        least_match (see LayerMethod)."""
        self._texture = ears.texture
        self._look_new, self._order = look_new, order
        finder = SeveralFinders(
            LayerCusum(ears.texture, ears.noise, limits[0], votes[0], smooth, settle),
            LayerCusum(ears.color, ears.noise, limits[1], votes[1], smooth))
        super().__init__(finder, ears.noise[self._texture], ears.between[self._texture],
                         *rest)
        self.size = ears.size

    def step(self, t, x=None, w=0.0, pop=0.0):
        """Only the texture says which tissue it is; for the borders, the color counts,
        too."""
        self._finder.heard = x
        if x is not None:
            x = x[self._texture]
            w *= self._share(t - self._start)
        self._frames.append((x, w))
        super().step(t, x, w, pop)

    @staticmethod
    def _share(age):
        """At the beginning of a layer the texture rests on a few moments only, or still on
        the layer before. So these frames count less."""
        return min(1.0, (age + 1) / FULL)

    def begin(self, first):
        super().begin(first)
        self._frames = []                        # texture and weight of every frame

    def _close(self, last, noticed):
        """What came after the border was counted as part of the old layer. Now it is the
        beginning of a new one."""
        old = self._start
        super()._close(last, noticed)
        for i in range(last - self._first, len(self._frames)):
            x, w = self._frames[i]
            self._sum[i + 1], self._weight[i + 1] = self._sum[i], self._weight[i]
            if x is not None:
                w *= self._share(i + self._first - last) / self._share(i + self._first - old)
                self._sum[i + 1] += w * x
                self._weight[i + 1] += w
            self._frames[i] = x, w

    # --- the second look ---------------------------------------------------------------
    def end(self, last, t):
        super().end(last, t)
        if len(self._layers) > 1:
            self._second_look()

    def _second_look(self):
        """All finished layers once more: which grouping fits best?"""
        layers = self._layers[-MEMORY:]
        old = np.array([a.number for a in layers])
        weight = np.array([a.weight for a in layers])
        new = regroup(np.array([a.sound for a in layers]),
                      1.0 + self._noise / weight[:, None], old,
                      np.array([a.last - a.first for a in layers], float), self._centre,
                      self._between, self._look_new, self._most,
                      [a.insertion for a in layers], self._again, self._order)
        if np.array_equal(new, old):
            return
        earlier = {a.number for a in self._layers[:-MEMORY]}      # these keep their numbers
        for number in sorted(set(new) - set(old)):                # a new one needs a free one
            free = set(range(1, self._most + 1)) - earlier - set(new)
            if number in earlier and free:
                new = np.where(new == number, min(free), new)
        for a, number in zip(layers, new):
            a.number = int(number)
        self._learn_again()

    def _learn_again(self):
        """Numbers have changed, or layers were taken back. The numbers must have no gaps, so
        the tissues behind a gap move up."""
        used = sorted({a.number for a in self._layers})
        now = {number: k for k, number in enumerate(used, 1)}
        self._forget_tissues()
        for a in sorted(self._layers, key=lambda a: a.number):    # (keeps the order in time)
            a.number = now[a.number]
            self._learn(a)
            self._put(a.first, a.last, a.number)
        self._before = now.get(self._before, 0)
        if self._number:             # the layer in progress: known, or a new tissue
            self._number = now.get(self._number, min(len(used) + 1, self._most))

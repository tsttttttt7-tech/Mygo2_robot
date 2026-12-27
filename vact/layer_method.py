"""A complete simple method: first the borders, then "which tissue is this layer?".

VA itself (tissue_tracker.py) decides both in one go and looks at everything again at every
pause. The simple methods here do not. They get from VA where there is contact, and then

  1. a border finder (border_finders.py) says where a new layer begins. A clear pop after
     silence (break_through.py) counts as a border, too;
  2. the average sound since the last border is compared with all tissues known so far, and
     with "this is a new one". The best match is shown and checked again in every frame.

When a layer has ended, the average of its tissue is updated. Nothing is changed later.
"""
from dataclasses import dataclass

import numpy as np

from break_through import SEE_FRAMES

HOLD = 0.8                   # advantage of the tissue already shown (no flicker)


@dataclass
class Done:
    """A finished layer."""
    first: int                   # first frame
    last: int                    # last frame + 1
    number: int                  # tissue number
    sound: np.ndarray            # average sound
    weight: float                # how much was heard of it
    noticed: int                 # when it was noticed that it had ended (frame)
    insertion: int


class LayerMethod:
    def __init__(self, finder, noise, between, new, shortest, again, pop, most,
                 least, least_match):
        """noise, between: variance of one frame, and of different tissues, measured in
        "usual change of one tissue". new: readiness to call something a new tissue.
        shortest: shortest layer (frames). again: so much more proof is needed for the
        same tissue right after a border. pop: a pop with more proof than this is a border.
        most: most tissues. least: a shorter contact cannot start a tissue, and below
        least_match it is not shown at all (frames)."""
        self._finder, self._noise, self._between = finder, noise, between
        self.size = noise.size                   # so many numbers describe a frame
        self._new, self._shortest = np.log(new), shortest
        self._again, self._pop, self._most = again, pop, most
        self._least, self._least_match = least, least_match
        self.find_layers = True
        self.reset()

    def reset(self):
        """Forget everything."""
        self.labels = np.zeros(4096, dtype=np.int8)
        self.insertion = 0                       # number of the one in progress, or 0
        self._insertions = 0
        self._layers = []
        self._forget_tissues()
        if hasattr(self._finder, "reset"):
            self._finder.reset()

    # --- the tissues known so far -------------------------------------------------
    def _forget_tissues(self):
        d = self._noise.size
        self._known = 0
        self._mean = np.zeros((self._most, d))
        self._var = np.zeros((self._most, d))
        self._centre, self._heard = np.zeros(d), 0       # average of all layers

    def _learn(self, layer):
        i, var = layer.number - 1, 1.0 + self._noise / layer.weight
        if layer.number > self._known:
            self._known = layer.number
            self._mean[i], self._var[i] = layer.sound, var
        else:
            share = self._var[i] / (self._var[i] + var)
            self._mean[i] += share * (layer.sound - self._mean[i])
            self._var[i] *= 1.0 - share
        self._heard += 1
        self._centre = self._centre + (layer.sound - self._centre) / self._heard

    def _learn_again(self):
        """Some layers were taken back."""
        self._forget_tissues()
        for layer in self._layers:
            self._learn(layer)

    def _which(self, end):
        """The tissue that fits best to the sound from the last border up to `end`."""
        a, b = self._start - self._first, end - self._first
        weight = self._weight[b] - self._weight[a]
        if weight <= 1e-9:
            return max(self._number, 1)
        sound = (self._sum[b] - self._sum[a]) / weight
        wobble, k = 1.0 + self._noise / weight, self._known
        scores = np.full(k + 1, -np.inf)
        if k:
            var = self._var[:k] + wobble
            scores[:k] = -0.5 * (np.log(var)
                                 + (sound - self._mean[:k]) ** 2 / var).sum(axis=1)
            if self._before:
                scores[self._before - 1] -= self._again
        if k < self._most:
            var = self._between + wobble
            scores[k] = self._new - 0.5 * (np.log(var) + (sound - self._centre) ** 2
                                           / var).sum() if k else 0.0
        if 0 < self._number <= k + 1:
            scores[self._number - 1] += HOLD
        return int(np.argmax(scores)) + 1

    # --- one insertion ------------------------------------------------------------
    def begin(self, first):
        """The needle has touched something at this frame."""
        self._insertions += 1
        self.insertion = self._insertions
        self._first = self._start = first
        self._number = self._before = 0
        self._told = False
        self._sum = np.zeros((257, self._noise.size))
        self._weight = np.zeros(257)
        self._finder.start()
        self._memory = [self._finder.memory]     # ... of the finder before every frame

    def step(self, t, x=None, w=0.0, pop=0.0):
        """Frame number t of this insertion. x: its sound (None = nothing was heard), w: how
        much was heard, pop: proof that the needle broke through SEE_FRAMES ago."""
        i = t - self._first
        if i + 1 >= self._weight.size:
            self._sum = np.concatenate([self._sum, np.zeros_like(self._sum)])
            self._weight = np.concatenate([self._weight, np.zeros_like(self._weight)])
        self._sum[i + 1], self._weight[i + 1] = self._sum[i], self._weight[i]
        if x is not None:
            self._sum[i + 1] += w * x
            self._weight[i + 1] += w
            cut = self._finder.step(t, x, w)
            if cut is None and pop > self._pop and i >= SEE_FRAMES:
                cut = t - SEE_FRAMES
            if cut is not None and self.find_layers and not self._told \
                    and self._start + self._shortest <= cut < t:
                self._close(cut, t)
            self._number = self._which(t + 1)
        self._memory.append(self._finder.memory)
        self._put(self._start, t + 1, self._number)

    def show_until(self, end):
        """The label for the newest frames, which were not looked at yet."""
        self._put(self._start, end, self._number)

    def border(self, cut, t):
        """A person has told (at frame t) that a new layer began at frame `cut`. From the
        first time on, the own borders of this insertion do not count any more."""
        if not self._told:
            self._told = True
            self._take_back(self._first)
        if self._start < cut <= t:
            self._number = self._which(cut)
            self._close(cut, t)
            self._number = self._which(t + 1)
            self._put(self._start, t + 1, self._number)

    def end(self, last, t):
        """The needle is in the air again since frame `last`; now it is frame t."""
        self._take_back(last)
        length = last - self._first
        real = length >= self._least
        self._finder.memory = self._memory[length if real else 0]
        if real:
            self._number = self._which(last)
            self._close(last, last)
        else:                       # too short: at most "sounds like one we know"
            known = 0 < self._number <= self._known and length >= self._least_match
            self._put(self._first, max(last, self._first),
                      self._number if known else 0)
        self._put(max(last, self._first), t + 1, 0)
        self.insertion = 0

    def _close(self, last, noticed):
        a, b = self._start - self._first, last - self._first
        weight = self._weight[b] - self._weight[a]
        if weight > 0.0:
            layer = Done(self._start, last, self._number,
                         (self._sum[b] - self._sum[a]) / weight, weight, noticed,
                         self.insertion)
            self._layers.append(layer)
            self._learn(layer)
        self._put(self._start, last, self._number)
        self._start, self._before, self._number = last, self._number, 0

    def _take_back(self, frame):
        """Borders of this insertion that were noticed at this frame or later do not
        count."""
        mine = [a for a in self._layers if a.insertion == self.insertion
                and a.noticed >= frame]
        if mine:
            self._layers = self._layers[:-len(mine)]
            self._start, self._number = mine[0].first, mine[0].number
            before = self._layers[-1] if self._layers else None
            self._before = before.number if before \
                and before.insertion == self.insertion else 0
            self._learn_again()

    def forget_since(self, frame):
        """What was heard from this frame on was a machine, not a needle."""
        self._layers = [a for a in self._layers
                        if min(a.last, frame) - a.first >= self._least]
        self._learn_again()
        self.labels[frame:] = 0

    def _put(self, first, last, number):
        while last > self.labels.size:
            self.labels = np.concatenate([self.labels, np.zeros_like(self.labels)])
        self.labels[first:last] = number

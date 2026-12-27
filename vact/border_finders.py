"""Two simple ways to notice live that the needle has entered another layer.

Both get two things every 10 ms: `x`, some numbers that describe the sound, measured in
"usual change of one tissue", and `w`, how much was heard (0 = silence, 1 = clear). They
answer with the frame at which a new layer began, or with None.

`Cusum` (Page 1954)
    How far is the sound of the last moments away from the average of this layer so far?
    What is more than `limit` is added up as votes, what is less is taken off again.
    Enough votes = a new layer. It began where the votes started to rise.

`BayesianBorders` (Adams & MacKay 2007)
    "Since how many frames has this layer been going on?" Every answer (0, 1, 2 ... up to
    `memory` frames, and one for "longer") has its own average and its own probability, and
    with every frame all of them are updated. When a short answer becomes the most likely
    one, a new layer has begun that many frames ago.
"""
import math

import numpy as np

FIRST = 5.0                  # Cusum: so much sound has to be known of a layer first
SURE = 0.3                   # ... and with less than this share of the votes needed, a
#                              frame still belongs to the layer so far


class Cusum:
    memory = None            # it keeps nothing from one insertion to the next

    def __init__(self, noise, limit, votes, smooth):
        """noise: how much x wobbles from frame to frame (variance). smooth: "the last
        moments" are about so many frames."""
        self._noise, self._limit, self._need = noise, limit, votes
        self._smooth, self._keep = smooth, math.exp(-1.0 / max(smooth, 0.05))

    def start(self):
        """An insertion begins."""
        self._now, self._now_w = np.zeros(self._noise.size), 0.0
        self._layer, self._layer_w = np.zeros(self._noise.size), 0.0
        self._votes, self._calm = 0.0, 0

    def step(self, t, x, w):
        """Frame number t."""
        self._now = self._now * self._keep + w * x
        self._now_w = self._now_w * self._keep + w
        if self._layer_w < FIRST:
            self._layer = self._layer + w * x
            self._layer_w += w
            self._calm = t
            return None
        away = self._now / self._now_w - self._layer / self._layer_w
        usual = 1.0 + self._noise / self._now_w + self._noise / self._layer_w
        self._votes = max(0.0, self._votes + w * (
            float((away * away / usual).mean()) - self._limit))
        if self._votes == 0.0:
            self._calm = t
        if self._votes > self._need:
            began = max(0, self._calm - int(self._smooth / 2))
            self._layer, self._layer_w = self._now, self._now_w
            self._votes, self._calm = 0.0, t
            return began
        if self._votes < SURE * self._need:
            self._layer = self._layer + w * x
            self._layer_w += w
        return None


class BayesianBorders:
    def __init__(self, noise, between, chance, evidence, memory):
        """noise: as above. between: how far apart different tissues are (variance).
        chance: how likely a new layer is in any one frame. evidence: how much one frame
        counts. memory: longest answer with a number of its own (frames)."""
        self._wobble, self._wide = noise / evidence, 1.0 + between
        self._begins, self._goes_on = math.log(chance), math.log(1.0 - chance)
        self._memory = memory
        self.reset()

    def reset(self):
        """Another session: nothing is known about the usual sound."""
        self._usual, self._heard = np.zeros(self._wobble.size), 0.0
        self.start()

    @property
    def memory(self):
        """What it keeps from one insertion to the next: the usual sound."""
        return self._usual, self._heard

    @memory.setter
    def memory(self, memory):
        self._usual, self._heard = memory

    def start(self):
        self._chance = None
        self._before = 0

    def step(self, t, x, w):
        if self._chance is None:              # the first frame: only "0 frames"
            self._mean, self._var = self._usual[None], self._wide[None]
            self._chance = np.zeros(1)
        wobble = self._wobble / w
        spread = self._var + wobble
        away = x - self._mean
        fits = self._chance - 0.5 * (np.log(spread)
                                     + away * away / spread).sum(axis=1)
        most = self._chance.max()
        total = most + math.log(np.exp(self._chance - most).sum())
        spread0, away0 = self._wide + wobble, x - self._usual
        new = total + self._begins - 0.5 * float(
            (np.log(spread0) + away0 * away0 / spread0).sum())
        # every answer gets one frame older, and "0 frames" is added in front
        learn, learn0 = self._var / spread, self._wide / spread0
        mean = np.concatenate([(self._usual + learn0 * away0)[None],
                               self._mean + learn * away])
        var = np.concatenate([(self._wide * (1.0 - learn0))[None],
                              self._var * (1.0 - learn)])
        chance = np.concatenate([[new], fits + self._goes_on])
        if chance.size > self._memory + 2:    # too many: of the two oldest answers, the
            for kept in (mean, var, chance) if chance[-1] > chance[-2] else ():   # more
                kept[-2] = kept[-1]                                     # likely one stays
            mean, var, chance = mean[:-1], var[:-1], chance[:-1]
        self._mean, self._var, self._chance = mean, var, chance - chance.max()
        best = int(np.argmax(self._chance))
        self._heard += w
        self._usual = self._usual + away0 * min(1.0, w / max(self._heard, 1.0))
        began = t - best if best < self._before - 3 else None
        self._before = best
        return began

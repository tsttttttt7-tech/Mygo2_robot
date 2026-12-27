"""VACT with known tissues: it was shown marked recordings (teach.py), so it can say NAMES.

Without this, VACT only numbers what it finds: 1, 2, 3 ... With it:

  1. SOUND. The same two things as always, before they are boiled down: 28 numbers for the
     texture of the wavelet picture, 26 band levels. Averaged over the last moments.
  2. ONE CLOUD PER TISSUE. The marked recordings show where each tissue lies and how much it
     varies, also from recording to recording (Fisher 1936, with shrinkage). What is far
     from all clouds is called "something new", but do not count on it: in the test with a
     tissue that was not taught (rubber), it got the name of a known one.
  3. WHERE DOES IT CHANGE? A hidden Markov model (Baum 1966): a tissue lasts for a while, a
     change is rare, and a pop of the needle makes it more likely. What is shown was judged
     120 ms later, with everything heard since then. Nothing looks further ahead.

It does not trust itself blindly. teach() leaves out each marked recording once, learns from
the others, and tries 24 settings. Only if the best one names MORE time correctly in the
recordings left out than VACT can sort without help, the known tissues are used.
"""
import json
import math
import os
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import LABEL_EDGE_MS

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vact_known.npz")
TEXTURE, SIZE = 28, 54
PARTS = {"both": slice(0, SIZE), "texture": slice(0, TEXTURE), "color": slice(TEXTURE, SIZE)}
LAG = 12                     # a moment is judged so many frames later
TRIES, MARGIN = 24, 0.02     # settings tried; so much better it must be to be trusted
AT_FIRST_NEW = 0.03          # chance that an insertion begins with something new
LEAST_FRAMES = 10            # a shorter layer teaches nothing
START = dict(sound="both", smooth=25.0, shrink=0.1, evidence=0.1, change=0.003, pop=1.0,
             new=6.0)
LIMITS = dict(smooth=(5.0, 60.0), shrink=(0.01, 0.9), evidence=(0.01, 0.6),
              change=(1e-5, 0.03), pop=(0.1, 4.0), new=(2.0, 12.0))


class Sound(NamedTuple):
    """What was heard in one recording, frame by frame."""
    x: np.ndarray              # frames x SIZE
    w: np.ndarray              # how much was heard (0 = nothing)
    pop: np.ndarray            # proof that the needle broke through (3 frames ago)
    visits: list               # insertions: (first frame, end, frame when the end was noticed).
    #                            End = None: the recording was over first
    live: np.ndarray           # contact, as shown on the screen
    end: np.ndarray            # contact, in the end
    times: np.ndarray          # the middle of every frame (s)
    parts: list                # marks: [(name, start, end), ...] (s), [] = none


# --- learning --------------------------------------------------------------------------------
def truth(sound):
    """Which mark belongs to every frame? 0 = none, or close to its edge."""
    names, edge = sorted({p[0] for p in sound.parts}), LABEL_EDGE_MS / 1000.0
    y = np.zeros(sound.times.size, int)
    for name, a, b in sound.parts:
        y[(sound.times >= a + edge) & (sound.times < b - edge)] = 1 + names.index(name)
    return y, names


def averaged(sound, smooth):
    """The running average of the sound since the needle went in."""
    keep, out = math.exp(-1.0 / smooth), np.zeros_like(sound.x)
    for first, _, over in sound.visits:
        total, weight = np.zeros(SIZE), 0.0
        for q in range(first, over):
            total = total * keep + sound.w[q] * sound.x[q]
            weight = weight * keep + sound.w[q]
            if weight > 0.0:
                out[q] = total / weight
    return out


class Known:
    """The known tissues."""

    def __init__(self, names, mean, inverse, unit, settings):
        self.names, self.settings = [str(n) for n in names], dict(settings)
        self._mean, self._inverse, self._unit = mean, inverse, unit
        self._part = PARTS[settings["sound"]]
        k = len(self.names)
        self.first = np.r_[np.full(k, (1.0 - AT_FIRST_NEW) / k), AT_FIRST_NEW]
        self._change = math.log(settings["change"] / (1.0 - settings["change"]))

    @classmethod
    def learn(cls, sounds, settings, averages=None):
        """Every recording counts the same, whatever its length."""
        part, seen = PARTS[settings["sound"]], {}
        for i, s in enumerate(sounds):
            x = (averages[i] if averages else averaged(s, settings["smooth"]))[:, part]
            inside = np.zeros(s.w.size, bool)
            for first, _, over in s.visits:
                inside[first:over] = True
            y, names = truth(s)
            for k, name in enumerate(names, 1):
                at = (y == k) & (s.w > 0.05) & inside
                if at.sum() >= LEAST_FRAMES:
                    seen.setdefault(name, []).append(x[at])
        if not seen:
            return None
        names = sorted(seen)
        mean = np.array([np.mean([g.mean(0) for g in seen[n]], 0) for n in names])
        spread = np.mean([np.mean([(g - m).T @ (g - m) / len(g) for g in seen[n]], 0)
                          for n, m in zip(names, mean)], 0)
        unit = np.sqrt(np.diag(spread)) + 0.05
        together = spread / np.outer(unit, unit)
        together = (1 - settings["shrink"]) * together + settings["shrink"] * np.eye(unit.size)
        return cls(names, mean / unit, np.linalg.inv(together), unit, settings)

    def evidence(self, average, w):
        """How well does the sound fit to every known tissue, and to something new? (best = 1)
        average: one row per frame."""
        x = np.atleast_2d(average)[:, self._part] / self._unit
        fit = np.full((len(x), len(self.names) + 1), -0.5 * self._unit.size
                      * self.settings["new"])
        for k, mean in enumerate(self._mean):
            d = x - mean
            fit[:, k] = -0.5 * ((d @ self._inverse) * d).sum(1)
        fit = (fit - fit.max(1, keepdims=True)) * self.settings["evidence"]
        return np.exp(np.maximum(fit * np.atleast_1d(w)[:, None], -300.0))

    def chance(self, pop):
        """How likely is a change of the tissue at this moment?"""
        return 1.0 / (1.0 + np.exp(-(self._change + self.settings["pop"] * pop)))

    def save(self, path=None, note=""):
        np.savez(path or FILE, names=np.array(self.names), mean=self._mean, inverse=self._inverse,
                 unit=self._unit, settings=json.dumps(self.settings), note=note)

    @classmethod
    def load(cls, path=None):
        """None if nothing was taught."""
        path = path or FILE
        if not os.path.isfile(path):
            return None
        with np.load(path, allow_pickle=False) as f:
            return cls(list(f["names"]), f["mean"], f["inverse"], f["unit"],
                       json.loads(str(f["settings"])))


# --- the hidden Markov model ------------------------------------------------------------------
def move(p, chance):
    """One frame later: the tissue stays, or it changes to one of the others."""
    others = p.shape[-1] - 1
    return (1.0 - chance) * p + chance * (p.sum(-1, keepdims=True) - p) / others


def forward(model, e, chance):
    """Chance of every tissue in every frame, from what was heard up to it."""
    p = np.empty_like(e)
    now = model.first * e[0]
    for q in range(len(e)):
        if q:
            now = move(now, chance[q]) * e[q]
        now = now / now.sum() + 1e-12
        p[q] = now
    return p


def backward(p, e, chance, lag=None):
    """The most likely tissue (0, 1 ...) of every frame, with what was heard after it: `lag`
    more frames, or everything."""
    n = len(p)
    if lag is None:
        out, later = np.empty(n, int), np.ones(p.shape[1])
        for q in range(n - 1, -1, -1):
            out[q] = np.argmax(p[q] * later)
            later = move(later * e[q], chance[q])
            later /= later.max()
        return out
    later = np.ones_like(p)                      # all frames at the same time
    for step in range(lag, 0, -1):
        q = np.arange(n) + step
        ok = q < n
        later[ok] = move(later[ok] * e[q[ok]], chance[q[ok]][:, None])
        later[ok] /= later[ok].max(1, keepdims=True)
    return np.argmax(p * later, axis=1)


def follow(model, sound, average=None):
    """The whole recording at once. -> labels (1 ... = model.names, the last one = something
    new) in the end, and as they were on the screen. The same as KnownMethod below."""
    average = averaged(sound, model.settings["smooth"]) if average is None else average
    n = sound.w.size
    end, live = np.zeros(n, int), np.zeros(n, int)
    pop = np.where(sound.w > 0, sound.pop, 0.0)
    for first, last, over in sound.visits:
        if over <= first:
            continue
        e = model.evidence(average[first:over], sound.w[first:over])
        chance = model.chance(pop[first:over])
        p = forward(model, e, chance)
        late = backward(p, e, chance, LAG) + 1
        shown = max(over - LAG, first)
        live[first:shown] = late[:shown - first]
        if last is None:
            end[first:over] = late
        elif last > first:
            k = last - first
            end[first:last] = backward(p[:k], e[:k], chance[:k]) + 1
        live[shown:over] = end[shown:over]
    return np.where(sound.end, end, 0), np.where(sound.live, live, 0)


class KnownMethod:
    """The same, live: frame by frame. Used like a LayerMethod (layer_method.py)."""
    size = SIZE

    def __init__(self, model):
        self.model = model
        self.find_layers = True
        self._keep = math.exp(-1.0 / model.settings["smooth"])
        self.reset()

    def reset(self):
        self.labels = np.zeros(4096, dtype=np.int8)
        self.insertion, self._insertions = 0, 0

    def begin(self, first):
        self._insertions += 1
        self.insertion, self._first = self._insertions, first
        self._total, self._weight = np.zeros(SIZE), 0.0
        self._p, self._e, self._chance = [], [], []
        self._told = False

    def step(self, t, x=None, w=0.0, pop=0.0):
        self._total *= self._keep
        self._weight *= self._keep
        if x is not None and w > 0.0:
            self._total += w * x
            self._weight += w
        average = self._total / self._weight if self._weight > 0.0 else self._total
        e = self.model.evidence(average, w)[0]
        chance = float(self.model.chance(pop)) if self.find_layers and not self._told else 0.0
        self._e.append(e)
        self._chance.append(chance)
        now = move(self._p[-1], chance) * e if self._p else self.model.first * e
        self._p.append(now / now.sum() + 1e-12)
        self._show(max(0, len(self._p) - 1 - LAG))

    def _show(self, start, stop=None):
        """Judge the frames from `start` on again, with everything heard since."""
        p, e = np.array(self._p[start:stop]), np.array(self._e[start:stop])
        if len(p):
            self._put(self._first + start, self._first + start + len(p), backward(
                p, e, np.array(self._chance[start:stop])) + 1)

    def show_until(self, end):
        if self._p:
            self._put(self._first + len(self._p), end, self.labels[self._first
                                                                   + len(self._p) - 1])

    def border(self, cut, t):
        """A person has told that a new layer began at frame `cut`. From the first time on,
        only such borders count in this insertion."""
        if not self._told:
            self._told = True
            self._chance = [0.0] * len(self._chance)
        if 0 < cut - self._first < len(self._chance):
            self._chance[cut - self._first] = 1.0
        if self._e:
            self._p = list(forward(self.model, np.array(self._e), np.array(self._chance)))
            self._show(0)

    def end(self, last, t):
        self._show(0, max(last - self._first, 0))
        self._put(max(last, self._first), t + 1, 0)
        self.insertion = 0

    def forget_since(self, frame):
        self.labels[frame:] = 0

    def _put(self, first, last, number):
        while last > self.labels.size:
            self.labels = np.concatenate([self.labels, np.zeros_like(self.labels)])
        if last > first:
            self.labels[first:last] = number


# --- may it be trusted? -------------------------------------------------------------------------
def named(sound, names, labels):
    """Share of the marked time with the right name. Every tissue counts the same."""
    y, wanted = truth(sound)
    got = [np.mean(labels[y == k] == names.index(name) + 1) if name in names else 0.0
           for k, name in enumerate(wanted, 1) if (y == k).any()]
    return float(np.mean(got)) if got else 0.0


def sorted_right(sound, labels):
    """The same for a method without names: every tissue may choose one of its numbers."""
    y, wanted = truth(sound)
    table = np.array([np.bincount(labels[y == k], minlength=max(labels.max(), len(wanted)) + 1)
                      / (y == k).sum() for k in range(1, len(wanted) + 1) if (y == k).any()])
    if not len(table):
        return 0.0
    i, j = linear_sum_assignment(-table[:, 1:])
    return float(table[:, 1:][i, j].sum() / len(table))


def tries(n=TRIES, seed=0):
    """First the settings as they are, then others by chance."""
    dice, out = np.random.RandomState(seed), [dict(START)]
    while len(out) < n:
        s = {"sound": list(PARTS)[dice.randint(len(PARTS))]}
        for name, (low, high) in LIMITS.items():
            u = dice.rand()
            s[name] = float(low + u * (high - low) if name == "new"
                            else low * (high / low) ** u)
        out.append(s)
    return out


class Taught(NamedTuple):
    model: Known               # learned from all recordings
    trusted: bool              # was it better than VACT without help?
    names_right: float         # share right in recordings that were left out ...
    sorted_right: float        # ... and of VACT without help in the same ones
    each: list                 # the same two numbers for every recording


def teach(sounds, untaught, groups=None):
    """sounds: marked recordings. untaught: the live labels of VACT without help in each of
    them. groups: recordings that share a group are left out together."""
    groups = list(range(len(sounds))) if groups is None else groups
    alone = [sorted_right(s, np.asarray(l, int)) for s, l in zip(sounds, untaught)]
    kept, results = {}, []
    for settings in tries():
        if settings["smooth"] not in kept:
            kept[settings["smooth"]] = [averaged(s, settings["smooth"]) for s in sounds]
        averages, right = kept[settings["smooth"]], []
        for i, sound in enumerate(sounds):
            rest = [j for j in range(len(sounds)) if groups[j] != groups[i]]
            model = Known.learn([sounds[j] for j in rest], settings,
                                [averages[j] for j in rest]) if rest else None
            right.append(0.0 if model is None else
                         named(sound, model.names, follow(model, sound, averages[i])[1]))
        results.append((float(np.mean(right)), settings, right))
    best, settings, right = max(results, key=lambda r: r[0])
    model = Known.learn(sounds, settings, kept[settings["smooth"]])
    return Taught(model, best > np.mean(alone) + MARGIN, best, float(np.mean(alone)),
                  list(zip(right, alone)))

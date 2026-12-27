"""The four methods of the platform, all running at the same time on the same needle.

    vact         texture of the wavelet picture (vact.py), borders by CUSUM, everything is
                 grouped again at every pause
    va           VA itself (tissue_tracker.py)
    rocket       48 random filters look at the wavelet picture (picture_features.py),
                 borders by CUSUM
    bayes        the band levels, borders by Bayesian change points

    band levels ──> VA ──┬────────────────────────────────────────────────────> va
    and force            │ contact, gated levels, weights
                         ├──> texture ──> CUSUM ──> which tissue? ──> again ──> vact
                         ├──> picture filters ──> CUSUM ──> which tissue? ────> rocket
                         └──> Bayesian change points ─────> which tissue? ────> bayes

They all share the contact, the gate and the weights of VA. So they only differ in where
they see a new layer, and in which stretches they call the same tissue. Because all of them
run all the time, the window can switch at any moment, also for what is already over.
"""
import numpy as np

import config as cfg
from border_finders import BayesianBorders, Cusum
from known_tissues import KnownMethod
from layer_method import LayerMethod
from picture_features import LATE, PictureFeatures
from tissue_metric import TissueMetric
from tissue_tracker import QUIET, SETTINGS, TissueTracker
from vact import VactEars, VactMethod

METHODS = ("vact", "va", "rocket", "bayes")
SHARED = ("PICTURE_", "ROCKET_", "BAYES_", "VACT_")
KEEP = 1024                  # so many frames can be looked up again when a contact is
#                              noticed late
LEAST_WEIGHT = 1e-3


class TissueMethods:
    def __init__(self, frame_noise, frame_sec=cfg.TISSUE_FRAME_MS / 1000.0,
                 settings=None, known=None):
        """The same as for TissueTracker. known: tissues that VACT was taught
        (known_tissues.py), None = it only numbers what it finds."""
        s = {k: getattr(cfg, k) for k in dir(cfg) if k.startswith(SETTINGS + SHARED)}
        s.update(settings or {})
        self._dt = frame_sec
        self._picture = PictureFeatures(s, frame_sec, frame_noise.shape[0])
        self.va = TissueTracker(frame_noise, frame_sec, settings)

        # the simple methods: numbers in units of "usual change of one tissue"
        metric = TissueMetric(s, frame_noise)
        size = np.sqrt(metric.one_tissue)
        self._to_levels = metric.project.T / size
        self._simple = {}
        k = self._scale = s["ROCKET_SCALE"]
        noise, between = self._picture.noise * k * k, self._picture.between * k * k
        finder = Cusum(noise, s["ROCKET_LIMIT"], s["ROCKET_VOTES"],
                       self._frames(s["ROCKET_SMOOTH_MS"]))
        self._simple["rocket"] = self._method(s, "ROCKET_", finder, noise, between)
        n, b = metric.noise / size ** 2, metric.between / size ** 2
        self._simple["bayes"] = self._method(
            s, "BAYES_", BayesianBorders(n, b, s["BAYES_CHANCE"], s["BAYES_EVIDENCE"],
                                         self._frames(s["BAYES_MEMORY_MS"])), n, b)

        # VACT
        self._ears = VactEars(self._to_levels, n, b, s["VACT_SCALE"])
        self._simple["vact"] = VactMethod(
            self._ears, (s["VACT_LIMIT"], s["VACT_COLOR_LIMIT"]),
            (s["VACT_VOTES"], s["VACT_COLOR_VOTES"]), self._frames(s["VACT_SMOOTH_MS"]),
            self._frames(s["VACT_SETTLE_MS"]), s["VACT_LOOK_NEW"], s["VACT_ORDER"],
            *self._layer_settings(s, "VACT_"))
        self.known = known
        if known is not None:
            self._simple["vact"] = KnownMethod(known)

        self._start()

    def _frames(self, ms):
        return int(round(ms / 1000.0 / self._dt))

    def _method(self, s, prefix, finder, noise, between):
        return LayerMethod(finder, noise, between, *self._layer_settings(s, prefix))

    def _layer_settings(self, s, prefix):
        """What every LayerMethod wants to know: new, shortest, again, pop, most, least and
        least_match."""
        return (s[prefix + "NEW"], self._frames(s[prefix + "MIN_LAYER_MS"]),
                s[prefix + "AGAIN"], s[prefix + "POP"], int(s["TISSUE_MAX"]),
                max(5, self._frames(s["TISSUE_MIN_MS"])),
                self._frames(s["TISSUE_MIN_MATCH_MS"]))

    def _start(self):
        self._x = {name: np.zeros((KEEP, method.size))
                   for name, method in self._simple.items()}
        self._w = np.zeros(KEEP)                   # the newest frames, circular
        self._cut = np.zeros(KEEP, dtype=bool)     # ... the converter was at its limit
        self._next = 0                             # next frame of the insertion
        self._visit = None                         # which insertion of VA they are in
        self._told = 0                             # told borders already used
        self._unsure = 0                           # frames that may be a contact

    # --- buttons --------------------------------------------------------------------
    def reset(self):
        """Forget everything: tissues, quiet and labels."""
        for part in (self.va, self._picture, self._ears, *self._simple.values()):
            part.reset()
        self._start()

    def relearn_quiet(self):
        self.va.relearn_quiet()

    def press(self, frame):
        self.va.press(frame)

    def find_layers(self, on):
        for part in (self.va, *self._simple.values()):
            part.find_layers = bool(on)

    # --- one frame ------------------------------------------------------------------
    def step(self, features, cut_off=False, slow=None):
        """The same as TissueTracker.step(), for all methods."""
        va = self.va
        t = va.frame
        va.step(features, cut_off, slow)
        seen, heard = self._look(), va.newest is not None

        i = t % KEEP
        self._w[i] = max(va.newest[1], LEAST_WEIGHT) if heard else 0.0
        self._x["bayes"][i] = va.newest[0] @ self._to_levels if heard else 0.0
        back = np.arange(t - LATE, t + 1) % KEEP       # until newer ones come, they
        self._x["rocket"][back] = self._scale * seen   # stand for all
        self._cut[i] = cut_off
        if not (cut_off and heard):        # VA repeats the last sound then. That would be a
            self._texture_now = self._ears.step(                 # new, perfectly even texture
                va.newest[0] if heard else None, self._w[i], va.quiet_level)
        if self.known is None:
            self._x["vact"][i] = self._texture_now
        elif not (cut_off and heard):
            self._x["vact"][i] = np.concatenate(
                [self._ears.described, va.newest[0] if heard else np.zeros(26)])
        self._follow(t)

    def _look(self):
        """The picture features. Moments that may be the beginning of a contact are looked
        at, too; if it was none, they are forgotten again."""
        va = self.va
        if va.newest is not None and (va.in_contact or va.suspects):
            self._unsure = 0 if va.in_contact else self._unsure + 1
            return self._picture.step(*va.newest)
        self._picture.not_heard(self._unsure)
        self._unsure = 0
        return self._picture.step()

    def _follow(self, t):
        """The simple methods follow the contact of VA."""
        va = self.va
        now = va.insertion
        if self._visit is not None and (now is None or now[0] != self._visit):
            for name, method in self._simple.items():
                self._catch_up(name, method, va.ended)
                method.end(va.ended, t)
            self._visit = None
        if va.machine_since is not None:
            for method in self._simple.values():
                method.forget_since(va.machine_since)
            va.machine_since = None
        if now is None:
            return
        if self._visit is None:
            self._visit, self._told = now[0], 0
            first = max(now[1], t + 1 - KEEP + LATE)
            self.first = first
            self._next = dict.fromkeys(self._simple, first)
            for method in self._simple.values():
                method.begin(first)
        for name, method in self._simple.items():
            self._catch_up(name, method, t + 1 - (LATE if name == "rocket" else 0))
            for cut in va.told_borders[self._told:]:
                self._catch_up(name, method, t + 1)
                method.border(cut, t)
            method.show_until(t + 1)
        self._told = len(va.told_borders)

    def _catch_up(self, name, method, end):
        """Give the method all frames before `end` that it has not seen yet."""
        for q in range(self._next[name], end):
            w = self._w[q % KEEP]
            if name == "vact" and self._cut[q % KEEP]:
                w = 0.0
            if w > 0.0:
                method.step(q, self._x[name][q % KEEP], w,
                            self.va.broke_through(max(0, q - 3)))
            else:
                method.step(q)
        self._next[name] = max(self._next[name], end)

    # --- results --------------------------------------------------------------------
    def labels(self, name):
        """Label of every frame so far, as in TissueTracker.labels."""
        va = self.va.labels
        if name == "va":
            return va
        return np.where(va > QUIET, self._simple[name].labels[:va.size], va)

    def insertions(self, name):
        """All stretches in one tissue: (tissue number, first frame, last frame + 1)."""
        if name == "va":
            return self.va.insertions
        labels = self.labels(name)
        edge = np.flatnonzero(np.r_[True, np.diff(labels) != 0, True]) \
            if labels.size else np.zeros(1, int)
        return [(int(labels[a]), int(a), int(b)) for a, b in zip(edge[:-1], edge[1:])
                if labels[a] > QUIET]

"""Step 2 of tissue clustering: decide every 10 ms which tissue the needle is in.

Fully unsupervised: no training, no tissue library, no number of tissues to
fill in. Tissues get a number in the order in which they are first met.

How it works, in plain words
----------------------------
1. LEARN QUIET. The first moments (needle in the air) show how loud every
   region of the spectrum is when nothing touches, and how much it flickers.
   This keeps adapting slowly while it is quiet (extra slowly upwards, so that
   an insertion that begins gently is not learned as quiet). Quiet is learned
   again by itself if it was learned wrongly (it gets clearly quieter than "quiet") or if
   a machine was switched on (a sound that stays perfectly even for seconds is
   not a needle).

2. CONTACT OR QUIET? Every region of the spectrum is compared with its own quiet
   level and its own flicker. The region that sticks out most decides - which
   one that is does not matter, because it depends on the tissue. The sound is
   averaged for this over about 70 ms: the longer the average, the less it
   flickers, and the fainter the tissue that can be heard (soft tissue is very
   faint). Every frame gives a vote for "contact" or "quiet", and the votes are
   added up until one side has clearly won (a CUSUM test). One odd frame - a
   knock, a gap in the data - has a limited vote and cannot decide alone. Once
   some insertions have been heard, the threshold rises with their usual
   loudness, so that faint handling sounds next to loud tissues are not taken
   for contact. `set_hearing()` (the second slider) moves all of this up or down.

3. WHICH TISSUE? From the moment of contact, the AVERAGE sound of this
   insertion so far is compared with the average of every tissue already
   known, and with the possibility "this is a new one". The best match is
   shown, and it is re-checked every frame, so the label gets more reliable
   while the needle moves. The whole insertion always carries one label.
   A very short contact (a tap, a click) cannot start a new tissue.

4. NEW LAYER? While the needle is moving, the tracker tests whether the sound
   before and after some moment differs so much that the needle must have
   entered another tissue. If so, a new layer starts at that moment.

5. SECOND LOOK. Whenever an insertion ends, ALL insertions so far are grouped
   again (tissue_groups.py). Early mistakes, made when little had been heard,
   are repaired here. Existing numbers are kept. `set_sensitivity()` (the
   slider in the window) does the same with a stricter or milder opinion on
   what is "different".

What "different" means is decided in `_build_metric`: differences are measured
relative to what varies anyway inside one tissue - random wobble between
frames, the needle's resonance sliding up while it goes deeper, pushing harder
or softer.

This file has no Qt and no audio in it: `step()` takes one feature row and
updates `labels`, so it is easy to test or to replace.
"""
import math

import numpy as np
from scipy.linalg import eigh
from scipy.signal import lfilter

import config as cfg
from tissue_features import band_edges
from tissue_groups import regroup

FLICKER_LIMIT = 9.0          # one frame counts at most this many times the usual
#                              flicker (squared) when the flicker is updated
SLIDER_VARIATION = 1.25      # one slider step: the change allowed inside one
SLIDER_NEW = 2.0             # tissue / 1.25, readiness for a new tissue x 2
SLIDER_HEARING = 1.25        # one step of the contact slider: thresholds / 1.25

UNKNOWN = -1                 # label of frames that were not analysed
QUIET = 0                    # label of "no contact / not moving"


class TissueTracker:
    def __init__(self, frame_noise, frame_sec=cfg.TISSUE_FRAME_MS / 1000.0,
                 settings=None):
        """frame_noise: from tissue_features.measure_frame_noise().
        settings: optional dict {config name: value} that overrides config.py
        (used by the tests)."""
        s = {k: getattr(cfg, k) for k in dir(cfg)
             if k.startswith(("TISSUE_", "QUIET_", "CONTACT_"))}
        s.update(settings or {})
        self._s = s
        self._dt = frame_sec
        self._bands = frame_noise.shape[0]
        self._build_metric(frame_noise)
        self._steady_wobble = np.sqrt(np.diag(frame_noise))
        self._learn_frames = max(5, self._frames(s["QUIET_LEARN_MS"]))
        self._lower_frames = max(5, self._frames(s["QUIET_LOWER_MS"]))
        self._even_frames = max(20, self._frames(1000.0 * s["QUIET_EVEN_SEC"]))
        self._even_parts = max(2, int(round(2.0 * s["QUIET_EVEN_SEC"])))
        self._min_layer = self._frames(s["TISSUE_MIN_LAYER_MS"])
        self._min_new = max(5, self._frames(s["TISSUE_MIN_MS"]))
        self._min_match = self._frames(s["TISSUE_MIN_MATCH_MS"])
        self._skip = self._frames(s["TISSUE_SKIP_MS"])
        self._end_late = self._frames(s["CONTACT_END_MS"])
        self._newest = 1.0 - math.exp(-1000.0 * frame_sec
                                      / s["CONTACT_AVERAGE_MS"])
        self._max = int(s["TISSUE_MAX"])
        self.find_layers = bool(s["TISSUE_FIND_LAYERS"])
        self._layers = []
        self.set_sensitivity(s["TISSUE_SENSITIVITY"])
        self.set_hearing(s["CONTACT_SENSITIVITY"])
        self.reset()

    def _frames(self, ms):
        return int(round(ms / 1000.0 / self._dt))

    # ------------------------------------------------------------------
    #  What counts as a difference between tissues
    # ------------------------------------------------------------------
    def _build_metric(self, frame_noise):
        """Find the few directions in feature space in which two tissues are
        expected to differ clearly MORE than one tissue varies by itself.
        Everything here is general knowledge written as plain numbers; nothing
        is learned from recordings."""
        s, n = self._s, self._bands
        octave = np.log2(band_edges()[1:-1])
        gap = octave[:, None] - octave[None, :]

        def smooth(width):            # neighbouring bands change together
            return np.exp(-0.5 * (gap / width) ** 2)

        loud = np.ones((n, n))                    # all bands up or down together
        shape = np.eye(n) - loud / n              # what is left without loudness
        # A) expected differences between two tissues
        tissue = (s["TISSUE_LOUDNESS_WEIGHT"] * loud
                  + shape @ smooth(s["TISSUE_BAND_WIDTH_OCT"]) @ shape)
        # B) wobble from frame to frame - averages out within a few frames
        wobble = (frame_noise + s["TISSUE_WOBBLE_LOUDNESS_DB"] ** 2 * loud
                  + s["TISSUE_WOBBLE_SHAPE_DB"] ** 2
                  * smooth(s["TISSUE_BAND_WIDTH_OCT"]))
        # C) nuisance that does NOT average out: the needle's resonance sliding
        #    with depth, and pushing harder or softer
        nuisance = (s["TISSUE_RIDGE_DB"] ** 2
                    * shape @ smooth(s["TISSUE_RIDGE_WIDTH_OCT"]) @ shape
                    + s["TISSUE_PUSH_DB"] ** 2 * loud)

        gain, v = eigh(tissue, wobble / 3.0 + nuisance + 1e-3 * np.eye(n))
        best = np.argsort(gain)[::-1][:int(s["TISSUE_DIMS"])]
        v, gain = v[:, best], np.maximum(gain[best], 1e-9)
        self._project = v.T                                 # dims x bands
        wobble_var = np.einsum("ji,jk,ki->i", v, wobble, v)
        self._gain = gain
        self._nuisance = np.einsum("ji,jk,ki->i", v, nuisance, v)

        # expected spreads along those directions
        self._between = gain * s["TISSUE_DIFFERENCE"] ** 2      # two tissues
        self._noise = wobble_var / s["TISSUE_EVIDENCE"]         # per frame

    def set_sensitivity(self, level):
        """0 = as in config.py, -3 = far fewer tissues, +3 = far more. All
        insertions so far are grouped again at once."""
        s = self._s
        variation = s["TISSUE_VARIATION"] * SLIDER_VARIATION ** -level
        self._visit = self._gain * variation ** 2 + self._nuisance     # one tissue
        self._new = s["TISSUE_NEW"] * SLIDER_NEW ** level
        if self._layers:
            self._second_look()

    def set_hearing(self, level):
        """How faint may a contact be? 0 = as in config.py, -3 = only very clear
        contact, +3 = very faint contact, too. Works from now on."""
        self._hearing = SLIDER_HEARING ** -level

    def _limit(self, levels):
        """Bands far below the loudest one carry background, not tissue: they
        all count as equally silent."""
        floor = levels.max(axis=-1, keepdims=True) - self._s["TISSUE_RANGE_DB"]
        return levels + 10.0 * np.log10(1.0 + 10.0 ** ((floor - levels) / 10.0))

    # ------------------------------------------------------------------
    #  Start / restart
    # ------------------------------------------------------------------
    def reset(self):
        """Forget everything: tissues, quiet and labels."""
        self.frame = 0                        # number of frames seen
        self.ready = False                    # True once quiet is learned
        self.in_contact = False
        self.current = QUIET                  # label of this moment
        self._labels = np.full(4096, UNKNOWN, dtype=np.int8)
        self._waiting = 0                     # frames heard while learning quiet
        keep = max(self._learn_frames, self._lower_frames, self._even_frames)
        self._last_levels = np.zeros((keep, self._bands))    # the last few seconds,
        #                                                      circular
        self._forget_tissues()
        self._layers = []       # finished insertions: [number, start, end,
        #                                               average levels, weight]
        self._sums = None                     # running sums of this insertion

    def _forget_tissues(self):
        d = self._project.shape[0]
        self._mean = np.zeros((0, d))         # known tissues: average sound
        self._var = np.zeros((0, d))          # ... and how uncertain it is
        self._number = np.zeros(0, dtype=int)  # ... and their numbers

    def relearn_quiet(self):
        """Learn "quiet" again from the next moments; keep the tissues."""
        if self.in_contact:
            self._close(self.frame)
        self.ready, self._waiting = False, 0

    def _learn_quiet(self):
        """The first moments: wait, then take them as quiet."""
        self._put_label(self.frame, self.frame + 1, UNKNOWN)
        self._waiting += 1
        if self._waiting == self._learn_frames:
            self._set_quiet(self._learn_frames - 3)      # the first 3 frames
            self._put_label(self.frame + 1 - self._waiting,     # still settle
                            self.frame + 1, QUIET)
            self._turn = self.frame + 1
            self._waiting = 0
            self.ready, self.current = True, QUIET
        self.frame += 1

    def _set_quiet(self, n):
        """Take the last n frames as "quiet". A median, so that a knock in
        between does no harm."""
        i = np.arange(self.frame + 1 - n, self.frame + 1) % len(self._last_levels)
        levels = self._last_levels[i]
        self._quiet = np.median(levels, axis=0)           # level of every band
        self._recent = self._quiet.copy()                 # newest levels, smoothed
        self._average_now = self._quiet.copy()            # ... averaged for longer
        rise = lfilter([self._newest], [1.0, self._newest - 1.0],
                       levels - self._quiet, axis=0)
        self._flicker = np.mean(self._regions(rise) ** 2, axis=0)
        self._lower = 0           # for how many frames it was quieter than quiet
        self._rises = []           # how far each insertion since then stood out
        self._margin = self._s["QUIET_MARGIN_DB"]         # needed for contact
        self._votes, self._turn = 0.0, self.frame

    @staticmethod
    def _regions(levels):
        """Averages of 3 neighbouring bands."""
        return (levels[..., :-2] + levels[..., 1:-1] + levels[..., 2:]) / 3.0

    def _check_quiet(self):
        """Is what we call "quiet" still right? Returns True if it was learned
        again just now."""
        s = self._s
        lower = (self._recent - self._quiet).mean() < -s["QUIET_LOWER_DB"]
        self._lower = self._lower + 1 if lower else 0
        # a) Contact can only ADD sound. Clearly quieter than "quiet" means: the
        #    needle was touching while quiet was learned, or a machine went off
        if self._lower >= self._lower_frames and not self.in_contact:
            self._set_quiet(self._lower_frames)
            return True
        # b) A machine: louder than quiet in every single half second, with no
        #    more flicker than steady noise has (looked at only where it is
        #    louder: a whistle fills just a few bands), and nothing in the whole
        #    spectrum rises or falls. A needle always changes something
        first = self.frame + 1 - self._even_frames
        if first >= 0 and self.frame % 10 == 0:
            i = np.arange(first, self.frame + 1) % len(self._last_levels)
            levels = self._last_levels[i]
            halves = np.array([part.mean(axis=0) for part
                               in np.array_split(levels, self._even_parts)])
            loud = halves.min(axis=0) > self._quiet + 0.5 * s["QUIET_MARGIN_DB"]
            wobble = levels.std(axis=0) / self._steady_wobble
            if (loud.any() and wobble[loud].mean() < s["QUIET_EVEN"]
                    and self._regions(halves).std(axis=0).max()
                    < s["QUIET_EVEN_DB"]):
                self._forget_since(first)
                self._set_quiet(self._even_frames)
                return True
        return False

    def _forget_since(self, first):
        """Everything from frame `first` on was a machine, not a needle. What
        was heard before stays, if that alone is long enough for an insertion."""
        if self.in_contact:
            self._close(max(self._start, first))
        kept = [a for a in self._layers
                if min(a[2], first) - a[1] >= self._min_new]
        for a in self._layers[len(kept):]:
            self._put_label(a[1], a[2], QUIET)
        if len(kept) < len(self._layers):
            self._layers = kept
            self._second_look()
        for a in kept[-1:]:
            a[2] = min(a[2], first)
        self._put_label(first, self.frame + 1, QUIET)

    # ------------------------------------------------------------------
    #  One frame
    # ------------------------------------------------------------------
    def step(self, features):
        """Process one feature row (from tissue_features.FeatureExtractor)."""
        levels = np.asarray(features, dtype=float)
        t = self.frame
        self._last_levels[t % len(self._last_levels)] = levels
        if not self.ready:
            self._learn_quiet()
            return
        vote = self._vote(levels)
        self._put_label(t, t + 1, QUIET)

        if not self.in_contact:
            if vote < 0:
                self._adapt_quiet()
            self._remember(levels, vote)
            if self._votes <= 0.0:                      # contact may start here
                self._turn = t
                self._drop_before(t)
            self._votes = max(0.0, self._votes + vote)
            if self._votes > self._s["CONTACT_VOTES"]:
                self._open()
        else:
            self._remember(levels, vote)
            if self._votes <= 0.0:                      # contact may end here
                self._turn = t
            self._votes = max(0.0, self._votes - vote)
            if self._votes > self._s["CONTACT_VOTES"]:
                self._close(max(self._turn - self._end_late, self._start + 1))
            elif self.find_layers and t % 4 == 0:
                self._look_for_new_layer()

        self.frame += 1
        if self.in_contact:
            self.current = self._identify()
            self._put_label(self._start, self.frame, self.current)
        else:
            self.current = QUIET

    def _vote(self, levels):
        """> 0: this frame sounds like contact, < 0: like quiet. Limited to
        +-CONTACT_VOTE_LIMIT."""
        s, limit = self._s, self._s["CONTACT_VOTE_LIMIT"]
        self._recent += 0.5 * (levels - self._recent)
        self._average_now += self._newest * (levels - self._average_now)
        relearned = self._check_quiet()
        self._rise = np.minimum(                         # in dB; falls quickly
            self._regions(self._average_now - self._quiet),
            self._regions(self._recent - self._quiet) + s["CONTACT_FALL_DB"])
        margin = self._margin * self._hearing
        if relearned or self._rise.max() < margin:
            return -limit
        usual = np.sqrt(self._flicker + s["QUIET_MIN_FLICKER_DB"] ** 2)
        times = (self._rise / usual).max()       # "4 x its usual flicker"
        need = s["CONTACT_TIMES"] * margin / s["QUIET_MARGIN_DB"]
        return min(max(times - need, -limit), limit)

    def _follow_loudness(self, average):
        """After each insertion: contact must stand out at least by a share of
        what insertions usually do here."""
        s = self._s
        self._rises.append(self._regions(average - self._quiet).max())
        usual = np.median(self._rises[-int(s["TISSUE_MEMORY"]):])
        lowest = s["QUIET_MARGIN_DB"]
        highest = max(lowest, s["CONTACT_MARGIN_MAX_DB"])
        self._margin = min(max(lowest, s["CONTACT_SHARE"] * usual), highest)

    def _adapt_quiet(self):
        """Quiet and its flicker follow slow changes. Quiet follows quickly when
        it gets quieter, slowly when it gets louder, and slower still the closer
        the sound is to contact: an insertion that begins gently must not be
        learned as quiet."""
        s = self._s
        near = self._rise.max() / (self._margin * self._hearing)    # 1 = contact
        up = s["QUIET_ADAPT_UP"] * max(1.0 - near, s["QUIET_ADAPT_NEAR"])
        away = self._average_now - self._quiet
        self._quiet += away * np.where(away > 0.0, up, s["QUIET_ADAPT"])
        most = FLICKER_LIMIT * np.maximum(self._flicker, 0.1)
        self._flicker += s["QUIET_FLICKER_ADAPT"] * (
            np.minimum(self._rise ** 2, most) - self._flicker)

    # ------------------------------------------------------------------
    #  The insertion in progress
    # ------------------------------------------------------------------
    # `_sums[i]` = weighted sum of the levels before frame `_sums_start + i`, and
    # `_weights[i]` the same for the weights. The average over any stretch is
    # then a simple difference.
    def _remember(self, levels, vote):
        """Add a frame. Frames where the needle hardly moves count less."""
        limit = self._s["CONTACT_VOTE_LIMIT"]
        w = max(0.5 * (1.0 + vote / limit), 0.02)
        if self._sums is None:
            self._sums_start = self.frame
            self._sums = np.zeros((256, levels.size))
            self._weights = np.zeros(256)
        i = self.frame - self._sums_start
        if i + 1 >= len(self._sums):
            self._sums = np.concatenate([self._sums, np.zeros_like(self._sums)])
            self._weights = np.concatenate(
                [self._weights, np.zeros_like(self._weights)])
        self._sums[i + 1] = self._sums[i] + w * levels
        self._weights[i + 1] = self._weights[i] + w

    def _drop_before(self, t):
        """Forget the running sums of frames before frame t."""
        i = t - self._sums_start
        if i > 0:
            self._sums[:2] = self._sums[i:i + 2] - self._sums[i]
            self._weights[:2] = self._weights[i:i + 2] - self._weights[i]
            self._sums_start = t

    def _average(self, first, last):
        """Average band levels of frames first..last-1, and its weight."""
        a, b = first - self._sums_start, last - self._sums_start
        w = self._weights[b] - self._weights[a]
        return (self._sums[b] - self._sums[a]) / w, w

    def _steady_part(self, first, last):
        """The very first moment of contact (touching the skin) is skipped."""
        return first + min(self._skip, (last - first) // 3)

    def _open(self):
        """Contact confirmed; it began at the turning point of the votes."""
        self.in_contact = True
        self._start = self._turn
        self._votes, self._turn = 0.0, self.frame
        self._showing = None

    def _close(self, end, layer=False):
        """The insertion (or layer) ended at frame `end`."""
        length = end - self._start
        if length < self._min_new and not layer:
            # too short to start a tissue: at most "sounds like one we know"
            known = self._showing in self._number.tolist()
            self._put_label(self._start, end, self._showing if known
                            and length >= self._min_match else QUIET)
        else:
            a = self._steady_part(self._start, end)
            average, weight = self._average(a, end)
            self._follow_loudness(average)
            number = self._showing or self._free_number()
            self._layers.append([number, self._start, end, average, weight])
            self._put_label(self._start, end, number)
            self._second_look()
        self._put_label(end, self.frame + 1, QUIET)
        self.in_contact = False
        self._votes, self._turn = 0.0, self.frame
        self._sums = None

    def _look_for_new_layer(self):
        """Did the sound change so much that this must be another tissue?"""
        need = self._min_layer
        now = self.frame + 1
        cuts = np.arange(self._start + need, now - need + 1, 4)
        if cuts.size == 0:
            return
        o = self._sums_start
        w0, w1 = self._weights[self._start - o], self._weights[now - o]
        s0, s1 = (self._sums[i - o] @ self._project.T
                  for i in (self._start, now))
        wc, sc = self._weights[cuts - o], self._sums[cuts - o] @ self._project.T
        n1, n2 = (wc - w0)[:, None], (w1 - wc)[:, None]
        change = (sc - s0) / n1 - (s1 - sc) / n2
        same = self._noise * (1.0 / n1 + 1.0 / n2) \
            + self._visit * self._s["TISSUE_CHANGE_INSIDE"]
        other = same + 2.0 * self._between
        proof = 0.5 * (change ** 2 * (1.0 / same - 1.0 / other)
                       - np.log(other / same)).sum(1)
        best = int(np.argmax(proof))
        if proof[best] > self._s["TISSUE_NEW_LAYER_PROOF"]:
            cut = int(cuts[best])
            keep = (self._sums, self._weights, self._sums_start)
            self._close(cut, layer=True)
            self._sums, self._weights, self._sums_start = keep
            self._turn = cut
            self._open()

    def _free_number(self):
        used = set(self._number.tolist())
        return min(set(range(1, self._max + 2)) - used)

    def _identify(self):
        """Tissue number that fits the average of this insertion best."""
        known, now = self._number.size, self.frame
        if not known:
            self._showing = self._free_number()          # the very first tissue
            return self._showing
        levels, w = self._average(self._steady_part(self._start, now), now)
        x = self._project @ self._limit(levels)
        noise = self._noise / w

        def fit(mean, var):
            v = var + self._visit + noise
            return -0.5 * (np.log(v) + (x - mean) ** 2 / v).sum(-1)

        cost = math.log(known + 1.0 + self._new)
        numbers = self._number.tolist()
        scores = (fit(self._mean, self._var) - cost).tolist()
        if known < self._max:              # a new one: expected near the known ones
            new = fit(self._mean.mean(axis=0),
                      self._between * (1.0 + 1.0 / known))
            numbers.append(self._free_number())
            scores.append(float(new) + math.log(self._new) - cost)
        # do not flip back and forth between two nearly equal answers
        for i, number in enumerate(numbers):
            if number == self._showing:
                scores[i] += self._s["TISSUE_HOLD"]
        self._showing = numbers[int(np.argmax(scores))]
        return self._showing

    # ------------------------------------------------------------------
    #  Second look
    # ------------------------------------------------------------------
    def _second_look(self):
        """Group all finished insertions again and rebuild the tissues."""
        layers = self._layers[-int(self._s["TISSUE_MEMORY"]):]
        if not layers:
            self._forget_tissues()
            return
        x = self._limit(np.array([a[3] for a in layers])) @ self._project.T
        var = self._visit + self._noise / np.array([a[4] for a in layers])[:, None]
        numbers = np.array([a[0] for a in layers])
        centre = x.mean(axis=0)
        if len(layers) > 1:
            numbers = regroup(x, var, numbers, centre, self._between,
                              self._new, self._max)
            for a, number in zip(layers, numbers):
                a[0] = int(number)
                self._put_label(a[1], a[2], number)
        self._number = np.unique(numbers)
        self._mean = np.zeros((self._number.size, x.shape[1]))
        self._var = np.zeros_like(self._mean)
        for i, number in enumerate(self._number):
            mine = numbers == number
            weight = 1.0 / self._between + (1.0 / var[mine]).sum(0)
            self._mean[i] = (centre / self._between
                             + (x[mine] / var[mine]).sum(0)) / weight
            self._var[i] = 1.0 / weight

    # ------------------------------------------------------------------
    #  Results
    # ------------------------------------------------------------------
    def _put_label(self, first, last, label):
        while last > self._labels.size:
            self._labels = np.concatenate(
                [self._labels, np.full(self._labels.size, UNKNOWN, np.int8)])
        self._labels[first:last] = label

    @property
    def labels(self):
        """Label of every frame so far: -1 not analysed, 0 quiet, 1.. tissue.
        Labels of earlier insertions can change at a second look."""
        return self._labels[:self.frame]

    @property
    def insertions(self):
        """All insertions as (tissue number, first frame, last frame + 1). The
        last one may still be in progress."""
        found = [(a[0], a[1], a[2]) for a in self._layers]
        if self.in_contact:
            found.append((self.current, self._start, self.frame))
        return found

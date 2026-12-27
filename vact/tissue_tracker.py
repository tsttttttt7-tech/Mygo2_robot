"""Step 5 of tissue clustering: decide every 10 ms which tissue the needle is in.

Fully unsupervised: no training, no tissue library, no number of tissues to
fill in. Tissues get a number in the order in which they are first met.

How it works, in plain words
----------------------------
1. LEARN QUIET. The first moments (needle in the air) show how loud every
   region of the spectrum is when nothing touches, and how much it flickers.
   This keeps adapting slowly while it is quiet (extra slowly upwards, so that
   an insertion that begins gently is not learned as quiet). Quiet is learned
   again by itself if it was learned wrongly (it gets clearly quieter than
   "quiet") or if a machine was switched on (a sound that stays perfectly even
   for many seconds is not a needle).

2. CONTACT OR QUIET? The needle board also delivers the slow part of the signal,
   the FORCE of the hand (needle_force.py). It decides about contact, because it
   feels silent materials, too. Every frame gives a vote for "contact" or "air",
   and the votes are added up until one side has clearly won (a CUSUM test). One
   odd frame has a limited vote and cannot decide alone.
   Without the force (WAV files), or in tissue that is too soft to be felt, the
   SOUND decides in the same way: every region of the spectrum is compared with
   its own quiet level and its own flicker, and the region that sticks out most
   gives the vote. Once some insertions have been heard, the threshold rises with
   their usual loudness, so that faint handling sounds next to loud tissues are not
   taken for contact. CONTACT_SENSITIVITY moves this up or down.
   When the force falls again, the needle is being pulled out: the last tissue
   stays on screen until the needle is in the air, and no new one is looked for.

3. WHICH TISSUE? First, what is there anyway when it is quiet (hum, amplifier
   noise, a vibrating table) is taken out of every band: SPECTRAL GATING. Then,
   from the moment of contact, the AVERAGE sound of this insertion (or layer) so
   far is compared with the average of every tissue already known, and with the
   possibility "this is a new one" (tissue_metric.py). The best match is shown,
   and it is re-checked every frame, so the label gets more reliable while the
   needle moves. Silent moments count almost nothing in this average: when the
   hand rests, every material is silent.
   A very short contact (a tap, a click) cannot start a new tissue.

4. NEW LAYER? There are two signs: the needle BROKE THROUGH (a pop after silence,
   break_through.py), or the SOUND before and after some moment differs so much
   that the needle must have entered another tissue. Both proofs are added. A new
   layer can only begin while the needle is pushed. When the layer has ended, its
   beginning is placed more exactly.
   Two things are not layers: the short moments of touching down and of coming
   out, and many very short pieces in a row (that is ONE crackling layer).
   If LAYER_BY_BUTTON is on, a person can tell the borders with the BOOT button of
   the needle board. From the first press in an insertion on, only presses count
   there (`press()`).

5. SECOND LOOK. Whenever an insertion or layer ends, ALL of them so far are
   grouped again (tissue_groups.py). Early mistakes, made when little had been
   heard, are repaired here. Existing numbers are kept.

This file has no Qt and no audio in it: `step()` takes one feature row and
updates `labels`, so it is easy to test or to replace.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

import config as cfg
from break_through import SEE_FRAMES, BreakThrough
from needle_force import NeedleForce
from tissue_features import band_edges
from tissue_groups import regroup
from tissue_metric import TissueMetric

FLICKER_LIMIT = 9.0          # one frame counts at most this many times the usual
#                              flicker (squared) when the flicker is updated
STEP_VARIATION = 1.25        # TISSUE_SENSITIVITY + 1: the change allowed inside one
STEP_NEW = 2.0               # tissue / 1.25, readiness for a new tissue x 2
STEP_HEARING = 1.25          # CONTACT_SENSITIVITY + 1: thresholds / 1.25

QUIET_MEAN = 1.12            # steady noise: its average power / the power that
#                              belongs to its usual (median) level in dB

UNKNOWN = -1                 # label of frames that were not analysed
QUIET = 0                    # label of "no contact / not moving"

TOLD = 20.0                  # proof of a border that a person has told

SETTINGS = ("TISSUE_", "QUIET_", "CONTACT_", "TOUCH_", "FORCE_", "PUSH_", "PULL_",
            "BREAK_", "LAYER_", "USB_FULL_SCALE_MV")


@dataclass
class Layer:
    """One finished stretch in one tissue: a whole insertion, or a layer of it."""
    number: int                  # tissue number
    first: int                   # first frame
    last: int                    # last frame + 1
    sound: np.ndarray            # average levels (dB per band)
    weight: float                # how much was heard of it (in frames)
    visit: int                   # which insertion it belongs to
    border: float = 0.0          # proof that the needle broke through to get here
    pieces: int = 1              # joined from so many pieces


class TissueTracker:
    def __init__(self, frame_noise, frame_sec=cfg.TISSUE_FRAME_MS / 1000.0,
                 settings=None):
        """frame_noise: from tissue_features.measure_frame_noise().
        settings: optional dict {config name: value} that overrides config.py
        (used by the tests)."""
        s = {k: getattr(cfg, k) for k in dir(cfg) if k.startswith(SETTINGS)}
        s.update(settings or {})
        self._s = s
        self._dt = frame_sec
        self._bands = frame_noise.shape[0]
        self._metric = TissueMetric(s, frame_noise)
        self._force = NeedleForce(s, frame_sec)
        self._pops = BreakThrough(s, frame_sec, band_edges()[1:-1])
        self._steady_wobble = np.sqrt(np.diag(frame_noise))
        self._learn_frames = max(5, self._frames(s["QUIET_LEARN_MS"]))
        self._lower_frames = max(5, self._frames(s["QUIET_LOWER_MS"]))
        self._even_frames = max(20, self._frames(1000.0 * s["QUIET_EVEN_SEC"]))
        self._even_parts = max(2, int(round(2.0 * s["QUIET_EVEN_SEC"])))
        self._min_layer = self._frames(s["TISSUE_MIN_LAYER_MS"])
        self._min_edge = max(self._min_layer, self._frames(s["TISSUE_EDGE_MS"]))
        self._block = max(2, self._frames(s["TISSUE_LEARN_MS"]))
        self._min_new = max(5, self._frames(s["TISSUE_MIN_MS"]))
        self._flicker_piece = self._frames(s["TISSUE_FLICKER_MS"])
        self._min_match = self._frames(s["TISSUE_MIN_MATCH_MS"])
        self._skip = self._frames(s["TISSUE_SKIP_MS"])
        self._end_late = self._frames(s["CONTACT_END_MS"])
        self._press_late = self._frames(s["LAYER_PRESS_LATE_MS"])
        self._press_about = max(1, self._frames(s["LAYER_PRESS_ABOUT_MS"]))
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

    def set_sensitivity(self, level):
        """0 = as in config.py, -3 = far fewer tissues, +3 = far more. All
        insertions so far are grouped again at once."""
        self._metric.allow(self._s["TISSUE_VARIATION"]
                           * STEP_VARIATION ** -level)
        self._new = self._s["TISSUE_NEW"] * STEP_NEW ** level
        if self._layers:
            self._second_look()

    def set_hearing(self, level):
        """How faint may a contact be? 0 = as in config.py, -3 = only very clear
        contact, +3 = very faint contact, too. Works from now on."""
        self._hearing = STEP_HEARING ** -level

    def _gate(self, levels):
        """Spectral gating: what is there anyway when it is quiet is taken away.
        A band that is not louder than quiet is turned down, but never by more
        than TISSUE_GATE_DB, so that it cannot look like a big difference."""
        s = self._s
        if s["TISSUE_GATE_DB"] <= 0.0:
            return levels
        power = 10.0 ** (levels / 10.0) - s["TISSUE_GATE_OVER"] * self._quiet_power
        closed = 10.0 ** (-s["TISSUE_GATE_DB"] / 10.0) * self._quiet_power
        return 10.0 * np.log10(np.maximum(power, closed))

    @property
    def quiet_level(self):
        """Level of every band while it is quiet (dB), None = not known yet."""
        return self._quiet if self.ready else None

    @property
    def _quiet_power(self):
        """Average power of every band while it is quiet."""
        return 10.0 ** (self._quiet / 10.0) * QUIET_MEAN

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
        self._pops.reset()
        self._pushed = np.ones(4096, dtype=bool)    # may a layer begin here?
        self._force.reset()
        self._leaving = False                 # the needle is being pulled out
        self._waiting = 0                     # frames heard while learning quiet
        self._patience = self._frames(1000.0 * self._s["QUIET_WAIT_SEC"])
        self._heard, self._heard_since = 0.0, 0     # contact by sound, not by force
        self._touching = False                # does the force say "contact" now?
        self._felt = False                    # ... or has it said so earlier in
        #                                       this contact?
        self._ever_felt = False               # ... or in this session?
        keep = max(self._learn_frames, self._lower_frames, self._even_frames)
        self._last_levels = np.zeros((keep, self._bands))    # the last few seconds,
        #                                                      circular
        self._forget_tissues()
        self._layers = []                     # finished insertions and layers
        self._visits = 0                      # number of insertions so far
        self._border = 0.0                    # proof for the break-through at the
        #                                       beginning of the layer in progress
        self._sums = None                     # running sums of this insertion
        self._short = []                      # contacts too short for a tissue of
        #                                       their own
        self._border_open = False             # True = the exact beginning of this
        #                                       layer still has to be found
        self._presses = []                    # presses that were not used yet
        self._told = False                    # does a person tell the borders of
        #                                       this insertion?
        # what the other methods want to know (tissue_methods.py):
        self.newest = None                    # gated levels and weight of this frame,
        #                                       None = nobody listened
        self.told_borders = []                # borders of this insertion that a person
        #                                       has told
        self.ended = 0                        # end of the last insertion
        self.machine_since = None             # a machine was taken for a needle since

    def _forget_tissues(self):
        d = self._metric.between.size
        self._uneven = np.zeros(2)            # how uneven the layers were, and from
        #                                       how many blocks that is known
        self._mean = np.zeros((0, d))         # known tissues: average sound
        self._var = np.zeros((0, d))          # ... and how uncertain it is
        self._number = np.zeros(0, dtype=int)  # ... and their numbers
        self._after = set()                   # (a, b) = b was met after a

    def relearn_quiet(self):
        """Learn "quiet" again from the next moments; keep the tissues."""
        if self.in_contact:
            self._close(self.frame)
        self._leaving = False
        self.ready, self._waiting = False, 0
        self._patience = self._frames(1000.0 * self._s["QUIET_WAIT_SEC"])
        self._force.reset()

    def _learn_quiet(self):
        """The first moments: wait, then take them as quiet. If the needle is felt
        to touch something, wait longer (but not forever)."""
        self._put_label(self.frame, self.frame + 1, UNKNOWN)
        if self._touching and self._patience > 0:
            self._patience -= 1
            self._waiting = 0
            return
        self._waiting += 1
        if self._waiting == self._learn_frames:
            self._set_quiet(self._learn_frames - 3)      # the first 3 frames
            self._put_label(self.frame + 1 - self._waiting,     # still settle
                            self.frame + 1, QUIET)
            self._turn = self.frame + 1
            self._waiting = 0
            self.ready, self.current = True, QUIET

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
        if first >= 0 and self.frame % 10 == 0 and not self._touching:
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
                if min(a.last, first) - a.first >= self._min_new]
        for a in self._layers[len(kept):]:
            self._put_label(a.first, a.last, QUIET)
        if len(kept) < len(self._layers):
            self._layers = kept
            self._second_look()
        for a in kept[-1:]:
            a.last = min(a.last, first)
        self.machine_since = first
        self._short = [a for a in self._short if a.last <= first]
        self._put_label(first, self.frame + 1, QUIET)

    def press(self, frame):
        """Somebody pressed the button at this frame, because the needle has just
        entered a new layer."""
        self._presses.append(int(frame))

    @property
    def suspects(self):
        """In the air: could a contact just be beginning?"""
        return self.ready and not self.in_contact and not self._leaving \
            and (self._votes > 0.0 or self._heard > 0.0)

    @property
    def insertion(self):
        """(number, first frame) of the insertion in progress, None = in the air."""
        return (self._visits, self._first) if self.in_contact or self._leaving \
            else None

    @property
    def oldest(self):
        """Labels before this frame do not change any more."""
        memory = int(self._s["TISSUE_MEMORY"])
        return self._layers[-memory].first if len(self._layers) > memory else 0

    def broke_through(self, frame):
        """Proof that the needle broke through at this frame (0 = no sign of it)."""
        return float(self._pops.proof[frame])

    # ------------------------------------------------------------------
    #  One frame
    # ------------------------------------------------------------------
    def step(self, features, cut_off=False, slow=None):
        """Process one feature row (from tissue_features.FeatureExtractor).
        cut_off: the converter was at its limit in this frame. Then there is
        nothing to hear in it: everything stays as it was.
        slow: the slow part of the signal (see needle_force.py), or None if
        nobody knows it. Then contact is decided by the sound alone."""
        levels = np.asarray(features, dtype=float)
        self.newest = None
        t = self.frame
        felt = None                           # > 0: the force says "contact"
        if slow is not None and self._s["CONTACT_BY_FORCE"]:
            felt = self._s["CONTACT_VOTE_LIMIT"] * self._force.step(slow, cut_off)
        self._touching = felt is not None and felt > 0.0
        cut_off = cut_off and self.ready
        if cut_off:
            levels = self._last_levels[(t - 1) % len(self._last_levels)].copy()
        self._last_levels[t % len(self._last_levels)] = levels
        if not self.ready:
            self._learn_quiet()
            self.frame += 1
            return
        heard = 0.0 if cut_off else self._vote(levels)      # > 0: the sound says so
        self._pops.step(t, levels, self._quiet_power, cut_off,
                        look=self.in_contact and self._felt)
        self._put_label(t, t + 1, QUIET)

        if self._leaving:
            self._pull_out_goes_on(-1.0 if felt is None else felt)
            if self.in_contact:                         # pushed in again
                self._remember(levels, heard, cut_off)
        else:
            self._remember(levels, heard, cut_off)
            if self.in_contact:
                self._contact_goes_on(heard, felt)
            else:
                self._wait_for_contact(heard, felt)
        self.frame += 1
        if self.in_contact:
            self.current = self._identify()
            self._put_label(self._start, self.frame, self.current)
        elif not self._leaving:
            self.current = QUIET

    def _wait_for_contact(self, heard, felt):
        """In the air: has the needle touched something?"""
        t, need = self.frame, self._s["CONTACT_VOTES"]
        self._presses.clear()                 # pressed in the air: not a layer
        if heard < 0.0 and not self._touching:
            self._adapt_quiet()
        vote = heard if felt is None else felt
        if self._votes <= 0.0:                          # contact may start here
            self._turn = t
        self._votes = max(0.0, self._votes + vote)
        # Some tissue is too soft to be felt: a long, clear sound is enough, too
        if self._heard <= 0.0:
            self._heard_since = t
        self._heard = 0.0 if felt is None else max(0.0, self._heard + heard)
        self._drop_before(min(self._turn, self._heard_since))
        if self._votes <= need:
            if self._heard <= self._s["CONTACT_HEARD_VOTES"]:
                return
            self._turn = self._heard_since
        self._visits += 1
        self._border = 0.0
        self._open()
        self._first = self._start               # ... and with it the insertion
        self._told, self.told_borders = False, []
        self._force.let_go()

    def _contact_goes_on(self, heard, felt):
        """In contact: does it end? Is there a new layer?"""
        t = self.frame
        vote, late = heard, self._end_late
        while t >= self._pushed.size:
            self._pushed = np.concatenate([self._pushed, np.ones_like(self._pushed)])
        self._pushed[t] = felt is None or not self._force.gives_way()
        if felt is not None:
            self._feel_it()
            vote = felt if self._felt else max(heard, felt)
            late = self._force.window - 3 if self._felt else late
            since = self._force.pulled_out()
            if since:
                self._pull_out(t - since)
                return
        if self._votes <= 0.0:                          # contact may end here
            self._turn = t
        self._votes = max(0.0, self._votes - vote)
        faint = felt is None and self._faint()
        if self._votes > self._s["CONTACT_VOTES"] and not faint:
            self._close(max(self._turn - late, self._start + 1))
        elif self._told or self._presses:
            self._listen_to_presses()
        elif self.find_layers:
            self._look_for_new_layer()

    def _faint(self):
        """Only without the force, and only if CONTACT_HOLD_VOTES is not 0: is there
        still a very faint sound of the same kind as in this contact, although the
        usual, quick look says "quiet"? This is a CUSUM test, too, but on the whole
        spectrum, so it can see much fainter sounds. It just needs longer."""
        enough = self._s["CONTACT_HOLD_VOTES"]
        if enough <= 0.0:
            return False
        rise = self._regions(self._last_levels[self.frame % len(self._last_levels)]
                             - self._quiet)
        a = self._steady_part(self._start, self._turn + 1)
        like = np.maximum(self._regions(
            self._average(a, self._turn + 1)[0][:self._bands] - self._quiet),
            0.0) + 1e-6
        z = (rise / np.sqrt(self._flicker + 0.25) * like).sum() / like.sum()
        if self._gone <= 0.0:
            self._gone_since = self.frame
        self._gone = max(0.0, self._gone + 0.5 * self._s["CONTACT_HOLD_FAINT"] - z)
        need = self._s["CONTACT_VOTES"]
        if self._gone < enough:
            self._votes = min(self._votes, need + 0.01)        # wait and see
            return True
        if self._votes > need:
            self._turn = max(self._turn, self._gone_since)
        return False

    def _pull_out(self, begin):
        """The needle is on its way out since frame `begin`. The last tissue stays
        until the needle is in the air, and no new one is looked for."""
        begin = max(begin, self._first + self._min_new)
        if self._told:                        # a layer that was told stays one
            begin = max(begin, self._start + self._min_layer)
        while self._start >= begin and self._layer_before() and not self._told:
            before = self._layers.pop()       # this layer began on the way out
            self._start, self._showing = before.first, before.number
            self._border, self._border_open = before.border, False
        self._close(max(min(begin, self.frame), self._start + 1),
                    shortest=self._min_layer)
        self._leaving = True
        self._votes, self._turn = 0.0, self.frame
        self._last_tissue_until(self.frame + 1)

    def _last_tissue_until(self, end):
        """On the way out: the label of the last tissue goes on."""
        layer = self._layer_before()
        if layer:
            layer.last = max(end, layer.first + 1)
            self._put_label(layer.first, layer.last, layer.number)
            self._put_label(layer.last, self.frame + 1, QUIET)
            self.current = layer.number

    def _pull_out_goes_on(self, felt):
        """On the way out: is it in the air now, or pushed in again?"""
        t = self.frame
        if self._presses and t >= self._presses[0]:
            self._still_inside()
            return
        if self._votes <= 0.0:
            self._turn = t
        self._votes = max(0.0, self._votes - felt)
        self._last_tissue_until(t + 1)
        if self._votes > self._s["CONTACT_VOTES"]:                 # in the air
            self._last_tissue_until(self._turn - self._force.window + 3)
            self.ended = self._layers[-1].last if self._layer_before() else self._turn
            self._leaving = False
            self._votes, self._turn = 0.0, t + 1
            self._heard = 0.0
            self._sums = None
        elif self._force.pushed_in_again():
            self._leaving = False
            self._visits += 1
            self._border = 0.0
            self._sums, self._turn = None, t
            self._open()
            self._first, self._told = self._start, False
            self.told_borders, self.ended = [], t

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
        self._rises.append(
            self._regions(average[:self._bands] - self._quiet).max())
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
    def _remember(self, levels, heard, cut_off=False):
        """Add a frame. Frames that were cut off count nothing, and frames where
        the needle hardly moves count little. This is where the gate sits: only
        WHICH tissue is decided with gated levels. Whether there is contact at all
        is decided without, because the gate makes quiet unnaturally even and
        then every breath would look like contact."""
        s = self._s
        if cut_off:
            w = 1e-6
        elif self._touching or (self.in_contact and self._felt):
            # the force keeps the contact through silence, but silence sounds the
            # same in every tissue: it says nothing
            loud = self._pops.loud[self.frame]
            w = (loud - s["TISSUE_SILENT_DB"]) / (
                s["TISSUE_CLEAR_DB"] - s["TISSUE_SILENT_DB"])
            w = min(max(w, s["TISSUE_SILENT_WEIGHT"]), 1.0)
        else:
            w = max(0.5 * (1.0 + heard / s["CONTACT_VOTE_LIMIT"]), 0.02)
        levels = self._gate(levels)
        self.newest = (levels, w)
        if self._sums is None:
            self._sums_start = self.frame
            self._sums = np.zeros((256, self._metric.project.shape[1]))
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
        self._felt = False
        self._feel_it()
        self._start = self._turn
        self._votes, self._turn = 0.0, self.frame
        self._gone, self._gone_since = 0.0, self.frame
        self._showing = None

    def _feel_it(self):
        """Does the force confirm this contact?"""
        self._felt = self._felt or self._touching
        self._ever_felt = self._ever_felt or self._felt

    def _layer_before(self):
        """The finished layer before this moment, if it belongs to the same
        insertion."""
        if self._layers and self._layers[-1].visit == self._visits:
            return self._layers[-1]
        return None

    def _close(self, end, layer=False, shortest=None):
        """The insertion (or layer) ended at frame `end`. shortest: a shorter last
        layer (in frames) is not one. Usually TISSUE_EDGE_MS, because coming out
        makes a sound of its own; but if the force shows the exact end, a thin
        last layer counts, too."""
        shortest = shortest or (self._min_layer if self._told else self._min_edge)
        if self._border_open and end - self._start > self._min_layer // 2:
            self._move_border(end)
        self._border_open = False
        length = end - self._start
        if not layer and self._start > self._first and length < shortest:
            # coming out or letting go: still the last layer, not a new one
            before = self._layers[-1]
            before.last = end
            self._put_label(self._start, end, before.number)
        elif length < self._min_new and not layer:
            # too short to start a tissue: at most "sounds like one we know"
            known = self._showing in self._number.tolist() \
                and length >= self._min_match
            self._put_label(self._start, end, self._showing if known else QUIET)
            if known:
                a = self._steady_part(self._start, end)
                self._short.append(Layer(0, self._start, end,
                                         *self._average(a, end), self._visits))
        else:
            a = self._steady_part(self._start, end)
            average, weight = self._average(a, end)
            self._learn_unevenness(a, end)
            self._follow_loudness(average)
            number = self._showing or self._free_number()
            self._layers.append(Layer(number, self._start, end, average, weight,
                                      self._visits, self._border))
            self._put_label(self._start, end, number)
            if not self._told:
                self._join_flicker()
            self._second_look()
        self._put_label(end, self.frame + 1, QUIET)
        self.in_contact, self.ended = False, end
        self._votes, self._turn = 0.0, self.frame
        self._heard = 0.0
        self._sums = None

    def _look_for_new_layer(self):
        """Did the needle enter another tissue? Two signs: it broke through (a pop
        after silence), or the sound has become different for some time."""
        need, now = self._min_layer, self.frame + 1
        # the first layer must be longer: touching down is not a layer
        begin = self._start + (self._min_edge if self._start == self._first
                               else need)
        cuts = self._pops.found(begin, now - SEE_FRAMES)
        if self.frame % 4 == 0:
            cuts = np.unique(np.r_[cuts, np.arange(begin, now - need + 1, 4)])
        cuts = cuts.astype(int)
        cuts = cuts[self._pushed[cuts]]          # it only gets deeper when pushed
        proof = self._proof(self._start, cuts, now)
        if proof.size and proof.max() > self._s["TISSUE_NEW_LAYER_PROOF"]:
            cut = int(cuts[int(np.argmax(proof))])
            self._begin_layer(cut, float(self._pops.proof[cut]))
            self._border_open = True

    def _begin_layer(self, cut, border):
        """Since frame `cut` the needle is in the next layer."""
        keep = (self._sums, self._weights, self._sums_start)
        felt = self._felt
        self._close(cut, layer=True)
        self._sums, self._weights, self._sums_start = keep
        self._turn = cut
        self._open()
        self._felt, self._border = felt, border

    def _listen_to_presses(self):
        """A person tells the borders. Nobody presses at exactly the right moment, so
        the border is put where sound and pops say it is, close to where a press
        usually means."""
        now = self.frame + 1
        if not self._presses or now < self._presses[0] + self._press_late // 2:
            return                                 # hear a little more first
        press = self._presses.pop(0)
        if press < self._first + self._min_edge:
            return                                 # it has only just touched
        if not self._told:
            self._told = True
            self._join_own_borders()
        self._force.start_over()
        middle, about = press - self._press_late, self._press_about
        cuts = np.arange(max(self._start + self._min_layer // 2, middle - 2 * about),
                         min(middle + 2 * about, now - 5) + 1)
        if cuts.size:
            proof = np.maximum(self._proof(self._start, cuts, now), -10.0) \
                - 0.5 * ((cuts - middle) / about) ** 2
            self._begin_layer(int(cuts[int(np.argmax(proof))]), TOLD)
            self._border_open = False
            self.told_borders.append(self._start)

    def _still_inside(self):
        """It looked as if the needle was being pulled out, but somebody pressed the
        button: it is in a new layer. The person is right."""
        self._presses.clear()
        mine = [a for a in self._layers if a.visit == self._visits]
        if not self._told and len(mine) > 1:
            self._join(mine)
            self._second_look()
        self._told, self._leaving = True, False
        self._force.start_over()
        self._sums, self._turn = None, self.frame
        self._open()
        self._border = TOLD
        self.told_borders.append(self._start)

    def _join_own_borders(self):
        """The borders found in this insertion before the first press are taken
        back: this insertion belongs to the person now."""
        mine = [a for a in self._layers if a.visit == self._visits]
        if mine:
            self._layers = self._layers[:-len(mine)]
            self._start, self._showing = mine[0].first, mine[0].number
            self._border, self._border_open = 0.0, False
            self._second_look()

    def _proof(self, first, cuts, last):
        """For every possible border in `cuts`: how sure is it that the frames
        first .. border and border .. last are two different tissues?"""
        if cuts.size == 0:
            return np.zeros(0)
        o, enough, to = self._sums_start, 0.3 * self._min_layer, self._metric.project.T
        w0, w1 = self._weights[first - o], self._weights[last - o]
        s0, s1 = self._sums[first - o] @ to, self._sums[last - o] @ to
        wc, sc = self._weights[cuts - o], self._sums[cuts - o] @ to
        proof = self._metric.change(sc - s0, wc - w0, s1 - sc, w1 - wc,
                                    self._s["TISSUE_CHANGE_INSIDE"],
                                    self._unevenness(first, cuts, last))
        heard = (wc - w0 > enough) & (w1 - wc > enough)
        broke = self._pops.proof[cuts]
        proof = np.where(heard, proof, np.minimum(proof, 0.0))    # too little sound:
        return np.where(heard | (broke > 0.0), proof + broke, -np.inf)    # no proof

    def _unevenness(self, first, cuts, last):
        """How uneven is the sound inside the layers of this session, compared with
        what the settings expect? 1 = just like that, or more even. One number per
        possible border: a change that would be a border must not count as unevenness."""
        trust = self._s["TISSUE_LEARN_BLOCKS"]
        if trust <= 0:
            return 1.0
        before, blocks_before = self._uneven
        spread, blocks = self._spread(first, cuts, last)
        return np.clip((trust + before + spread) / (trust + blocks_before + blocks),
                       1.0, self._s["TISSUE_LEARN_TIMES"])

    def _learn_unevenness(self, first, last):
        """A layer is finished: remember how uneven it was. The last
        TISSUE_LEARN_MOST blocks count most."""
        spread, blocks = self._spread(first, np.array([first]), last)
        spread, blocks = self._uneven + np.array([spread[0], blocks[0]])
        self._uneven = np.array([spread, blocks]) * min(
            1.0, self._s["TISSUE_LEARN_MOST"] / max(blocks, 1.0))

    def _spread(self, first, cuts, last):
        """The sound of the frames first .. last is cut into short blocks. How far are
        their averages from each other, inside the pieces before and after each cut?
        Returns the sum of the squares (every block adds about 1 if the sound is as
        uneven as the settings expect) and the number of blocks behind it."""
        size, m = self._block, self._metric
        edge = np.arange(first, last + 1, size) - self._sums_start
        w = np.diff(self._weights[edge])[:, None]
        heard = w >= 0.2 * size                         # otherwise too little sound
        w = np.maximum(w, 1e-9)
        x = np.diff(self._sums[edge], axis=0) @ m.project.T / w
        sure = heard / (m.noise / w + 0.5 * self._s["TISSUE_CHANGE_INSIDE"] * m.one_tissue)
        sums = [np.concatenate([np.zeros((1, q.shape[1])), np.cumsum(q, axis=0)])
                for q in (sure, sure * x, sure * x * x, 1.0 * heard)]
        at = np.clip((cuts - first + size // 2) // size, 0, len(w))
        spread, blocks = np.zeros(cuts.size), np.zeros(cuts.size)
        for a, b in ((0 * at, at), (at, 0 * at + len(w))):
            n, s1, s2, k = (q[b] - q[a] for q in sums)
            spread += np.maximum(s2 - s1 * s1 / np.maximum(n, 1e-12), 0.0).mean(axis=1)
            blocks += np.maximum(k[:, 0] - 1.0, 0.0)
        return spread, blocks

    def _move_border(self, now):
        """A new layer is noticed as soon as that is certain, which is often
        before its exact beginning can be seen. So when it has ended (at frame
        `now`), the best border is looked for once more, close to the first one."""
        self._border_open = False
        before, near = self._layers[-1], self._min_layer
        cuts = np.arange(max(before.first + near, self._start - near),
                         min(self._start + near, now - near // 2) + 1)
        cuts = cuts[self._pushed[cuts]]
        proof = self._proof(before.first, cuts, now)
        if not proof.size or not np.isfinite(proof.max()):
            return
        cut = int(cuts[int(np.argmax(proof))])
        self._put_label(min(cut, self._start), cut, before.number)
        self._put_label(cut, max(cut, self._start), self._showing)
        self._start = before.last = cut
        before.sound, before.weight = self._average(
            self._steady_part(before.first, cut), cut)

    def _join_flicker(self):
        """Some layers crackle in single loud pops, and then every pop can look
        like a layer: 1, 2, 1, 2 ... So if this insertion ends in several very
        short pieces in a row, they are joined to one layer."""
        run, after = [], None
        for a in reversed(self._layers):                   # newest first
            if a.first < self._first or after not in (None, a.last) \
                    or a.last - a.first > self._flicker_piece * a.pieces:
                break
            run.insert(0, a)
            after = a.first
        pieces = sum(a.pieces for a in run)
        if len(run) < 2 or pieces < self._s["TISSUE_FLICKER_PIECES"]:
            return
        self._join(run, pieces)

    def _join(self, run, pieces=1):
        """The newest finished layers, `run`, are one layer."""
        weight = sum(a.weight for a in run)
        sound = sum(a.sound * a.weight for a in run) / weight
        longest = max(run, key=lambda a: a.last - a.first)
        first, last = run[0].first, run[-1].last
        self._layers[-len(run):] = [Layer(
            longest.number, first, last, sound, weight, run[0].visit,
            run[0].border, pieces)]
        self._put_label(first, last, longest.number)

    def _free_number(self):
        used = set(self._number.tolist())
        return min(set(range(1, self._max + 2)) - used)

    def _identify(self):
        """Tissue number that fits the average of this insertion best."""
        known, now = self._number.size, self.frame
        if not known:
            self._showing = self._free_number()          # the very first tissue
            return self._showing
        sound = self._average(self._steady_part(self._start, now), now)
        cost = math.log(known + 1.0 + self._new)
        numbers = self._number.tolist()
        scores = (self._metric.fit(*sound, self._mean, self._var) - cost).tolist()
        before = self._layer_before()
        before = before.number if before else 0
        for i, number in enumerate(numbers):         # which one can come now?
            if number == before:                     # it broke through, so it is
                scores[i] -= self._border            # hardly the same tissue
            elif self._felt and (before, number) not in self._after:
                scores[i] -= self._s["TISSUE_ORDER"]    # never met in this order
        if known < self._max:              # a new one: expected near the known ones
            new = self._metric.fit(*sound, self._mean.mean(axis=0),
                                   self._metric.between * (1.0 + 1.0 / known))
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
        between = self._metric.between
        x = self._metric.place(np.array([a.sound for a in layers]))
        var = self._metric.one_tissue + self._metric.noise / np.array(
            [a.weight for a in layers])[:, None]
        numbers = np.array([a.number for a in layers])
        visits = [a.visit for a in layers]
        centre = x.mean(axis=0)
        if len(layers) > 1:
            numbers = regroup(x, var, numbers, [a.last - a.first for a in layers],
                              centre, between, self._new, self._max,
                              visits, [a.border for a in layers],
                              self._s["TISSUE_ORDER"] if self._ever_felt else 0.0)
            for a, number in zip(layers, numbers):
                a.number = int(number)
                self._put_label(a.first, a.last, number)
        self._after = {(0 if i == 0 or visits[i] != visits[i - 1]
                        else int(numbers[i - 1]), int(numbers[i]))
                       for i in range(len(layers))}
        self._number = np.unique(numbers)
        self._mean = np.zeros((self._number.size, x.shape[1]))
        self._var = np.zeros_like(self._mean)
        for i, number in enumerate(self._number):
            mine = numbers == number
            weight = 1.0 / between + (1.0 / var[mine]).sum(0)
            self._mean[i] = (centre / between
                             + (x[mine] / var[mine]).sum(0)) / weight
            self._var[i] = 1.0 / weight
        for a in self._short:                                # they follow
            best = np.argmax(self._metric.fit(a.sound, a.weight,
                                              self._mean, self._var))
            self._put_label(a.first, a.last, self._number[best])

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
        found = [(a.number, a.first, a.last) for a in self._layers]
        if self.in_contact:
            found.append((self.current, self._start, self.frame))
        return found

"""Removes the steady tones of machines: a fan, a hard disk, a pump, a motor.

Such a machine shakes the table, the material passes it on, and as soon as the
needle touches, a tone appears that has nothing to do with the tissue. In soft,
silent material it can be the loudest thing of all.

What tells a machine from a tissue: its tone stays at exactly the same frequency.
Friction and crackle never do that. So for every known tone this filter keeps an
estimate of its size and phase and subtracts it. This is how the detectors for
gravitational waves get rid of such lines:

  - Every 25 ms the tone is measured.
  - The sound right beside the tone (a little higher and a little lower) tells how
    much of that measurement is just sound that happens to be there. During a pop
    this is a lot, and the pop changes nothing in the estimate:

        belief = uncertainty of the estimate / (uncertainty + sound beside it)

  - A tone that does not stand out clearly from its uncertainty is not touched.

The tones are known from the start (TONES_HZ) or found by the filter itself: it
looks for narrow peaks that stay in place for some seconds (`_search`).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import firwin

from config import MAINS_HZ, TONE_CHANGE, TONE_FIND, TONES_HZ


class Tone:
    """One tone: x(t) = real part of size * exp(i * 2 pi * hz * t) + everything else."""
    SURE = 1.0              # subtract only what is above this many uncertainties

    def __init__(self, hz, rate, hop):
        self.hz = hz
        self._rate, self._hop = rate, hop
        n = np.arange(2 * hop)
        self._turn = np.exp(2j * np.pi * hz * n / rate)     # turns with the tone
        window = np.sin(np.pi * (n + 0.5) / n.size) ** 2
        beside = np.array([-2.5, -1.5, 1.5, 2.5]) * rate / n.size
        self._probes = (2.0 / window.sum()) * window * np.exp(     # the tone, and the
            -2j * np.pi * (hz + np.r_[0.0, beside])[:, None] * n / rate)   # sound
        #                                                            beside it
        self._new = np.minimum(np.arange(hop) / (0.5 * hop), 1.0)
        self.size, self._old = 0j, 0j      # now, and one step before
        self._unsure = self._noise = 0.0
        self._first = True

    def _angle(self, at):
        """How far the tone has turned at sample `at`, as a complex number."""
        return np.exp(2j * np.pi * ((self.hz * at / self._rate) % 1.0))

    def part(self, at):
        """The tone during the next step (samples at .. at + hop - 1)."""
        now, before = self.size_now, self._old
        self._old = now
        size = (before + (now - before) * self._new) * self._angle(at)
        turn = self._turn[:self._hop]
        return size.real * turn.real - size.imag * turn.imag

    @property
    def size_now(self):
        """The estimate, held back as long as it is not certain."""
        power = abs(self.size) ** 2
        return self.size * max(0.0, 1.0 - self.SURE * self._unsure
                               / (power + 1e-30))

    def learn(self, x, at):
        """x: the last two steps of the signal, which begin at sample `at`."""
        seen = (self._probes @ x) * np.conj(self._angle(at))
        noise = float(np.mean(np.abs(seen[1:]) ** 2)) + 1e-16
        noise = max(noise, self._noise + 0.3 * (noise - self._noise))
        self._noise = noise
        if self._first:
            self._unsure, self._first = noise, False
        unsure = self._unsure + TONE_CHANGE ** 2 * (abs(self.size) ** 2 + noise)
        belief = unsure / (unsure + noise)
        self.size += belief * (seen[0] - self.size)
        self._unsure = (1.0 - belief) * unsure


class ToneFilter:
    STEP_MS = 25.0
    MOST = 4                # tones at the same time
    LOW, HIGH = 80.0, 1900.0        # Hz, where to look for them
    LOOK_SEC = 2.0          # a peak is judged with this much sound
    CLEAR_DB = 15.0         # so far it must stick out from its surroundings ...
    BESIDE_HZ = 16.0        # ... that is, from pieces of the spectrum this wide
    TIMES = 5               # ... and so many times in a row (every 0.25 s)
    SAME_HZ = 0.35          # ... at the same place

    def __init__(self, rate, tones=TONES_HZ, find=TONE_FIND):
        self.rate = rate
        self._hop = int(round(rate * self.STEP_MS / 1000.0))
        self._known = [float(hz) for hz in tones or ()]
        self._find = find
        self._down = max(1, int(rate // 4000))      # for the search: 4 kHz
        self._smooth = firwin(8 * self._down + 1, 1900.0, fs=rate)
        self.restart()

    def restart(self):
        self.tones = [Tone(hz, self.rate, self._hop) for hz in self._known]
        self._at = 0                                # samples so far
        self._last = np.zeros(self._hop)            # the step before
        self._now = []                              # pieces of the present step
        self._have = 0
        self._parts = np.zeros(self._hop)           # all tones of this step
        self._memory = np.zeros(self._smooth.size - 1)
        self._past = np.zeros(int(self.LOOK_SEC * self.rate / self._down))
        self._heard = 0
        self._seen = []                             # [frequency, times in a row]

    def process(self, x):
        """Returns x without the tones (same length, no delay)."""
        x = np.asarray(x, dtype=float)
        out, i = np.empty(x.size), 0
        while i < x.size:
            n = min(self._hop - self._have, x.size - i)
            out[i:i + n] = x[i:i + n] - self._parts[self._have:self._have + n]
            self._now.append(x[i:i + n])
            self._have += n
            i += n
            if self._have == self._hop:
                self._step(np.concatenate(self._now))
        return out

    def _step(self, new):
        """A step is complete: measure the tones, prepare the next step."""
        both = np.concatenate([self._last, new])
        begin = self._at - self._hop
        self._at += self._hop
        self._last, self._now, self._have = new, [], 0
        if begin >= 0:
            for tone in self.tones:
                tone.learn(both, begin)
        if self._find:
            self._listen(new)
        self._parts = sum((tone.part(self._at) for tone in self.tones),
                          np.zeros(self._hop))

    # --- find tones -------------------------------------------------------------
    def _listen(self, new):
        """Keep the last seconds with few samples and look at them now and then."""
        y = np.concatenate([self._memory, new])
        self._memory = y[-self._memory.size:]
        y = sliding_window_view(y, self._smooth.size)[::self._down] @ self._smooth
        self._past = np.concatenate([self._past[y.size:], y])
        self._heard += 1
        if self._heard * self._hop >= self.LOOK_SEC * self.rate \
                and self._heard % 10 == 0:
            self._search()

    def _search(self):
        x = self._past
        usual = np.median(np.abs(x)) + 1e-12
        x = np.clip(x, -4.0 * usual, 4.0 * usual)          # a pop is not a tone
        n = 4 * x.size
        power = np.abs(np.fft.rfft(x * np.hanning(x.size), n)) ** 2
        fine = self.rate / self._down / n                  # Hz from point to point
        wide = int(round(self.BESIDE_HZ / fine))
        low = int(self.LOW / fine)
        power = np.log10(power[low:low + int(self.HIGH / fine - low)
                               // wide * wide] + 1e-30)
        beside = np.median(power.reshape(-1, wide), axis=1)     # what is usual there
        spots = np.arange(power.size)
        above = 10.0 * (power - np.interp(
            spots, (np.arange(beside.size) + 0.5) * wide, beside))
        spots = spots[above > self.CLEAR_DB]
        found = []
        for i in spots[np.argsort(-above[spots])]:         # the clearest one first
            if len(found) >= 2 * self.MOST:
                break
            f = (low + i) * fine
            if MAINS_HZ and abs(f / MAINS_HZ - round(f / MAINS_HZ)) * MAINS_HZ \
                    < 0.02 * f:                            # that is hum
                continue
            if all(abs(f - other) > 3.0 for other in found):
                found.append(f)
        seen = []
        for f in found:
            before = [s for s in self._seen if abs(s[0] - f) < self.SAME_HZ]
            times = before[0][1] + 1 if before else 1
            seen.append([f, times])
            if times >= self.TIMES and len(self.tones) < self.MOST \
                    and all(abs(tone.hz - f) > 2.0 for tone in self.tones):
                self.tones.append(Tone(f, self.rate, self._hop))
        self._seen = seen

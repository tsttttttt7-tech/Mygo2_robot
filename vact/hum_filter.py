"""Removes mains hum (50 or 60 Hz and its overtones) from the needle signal.

Hum repeats itself with every mains period; needle sound does not. So this
filter keeps an estimate of what ONE period of the hum looks like and subtracts
it. The estimate is a list of overtones (100, 150, 200 ... Hz), and every
overtone is followed by a small Kalman filter of its own:

  - After each mains period the overtone is measured. How much of the difference
    to the old estimate is believed depends on how noisy the measurement is:

        belief = uncertainty of the estimate / (uncertainty + noise)

  - The noise is measured, too: it is how much two periods in a row disagree. A
    loud crackle or a pop is different in every period, so the belief drops to
    almost zero and the crackle is neither learned nor echoed (a notch filter
    "rings on" after a pop). In calm moments the belief is high.
  - Hum often jumps when the needle touches something, because the body carries
    it. Then two periods agree with each other, but not with the estimate: the
    estimate is corrected at once.
  - The mains are never exactly 50 Hz, and the clock of the needle board is not
    exact either. The filter follows the real period by watching whether the
    hum slowly slides to one side.

Because every overtone is judged by itself, sound at 150 Hz does not stop the
filter from following the hum at 450 Hz. Without hum it changes nothing (it
subtracts practically zero).
"""
import numpy as np


class HumFilter:
    OVERTONES = 20          # hum is removed up to this multiple (1000 Hz)
    POINTS = 512            # points per mains period
    CHANGE = 0.3            # hum may change by this share from period to period
    JUMP = 2.0              # two periods agree this clearly (power, compared with
    #                         the noise): the hum has jumped
    NOISE_FALL = 0.25       # how fast the measured noise may fall per period (it
    #                         rises at once)
    MAX_OFFSET = 0.02       # the real period may differ from the nominal by 2 %

    def __init__(self, rate, mains_hz):
        self._nominal = rate / float(mains_hz)     # samples per period
        self._k = np.arange(1, self.OVERTONES + 1)
        self.restart()

    def restart(self):
        n = self.OVERTONES
        self._period = self._nominal
        self._phase = 0.0                          # position in the period, 0..1
        self._pieces = []                          # the unfinished period
        self._before = None                        # overtones one period ago
        self._hum = np.zeros(n, dtype=complex)     # the estimate
        self._unsure = None                        # ... and its uncertainty
        self._noise = None
        self._miss = np.zeros(n, dtype=complex)    # last error of the estimate
        self._shape = self._old_shape = np.zeros(self.POINTS + 1)

    def process(self, x):
        """Returns x without hum (same length, no delay)."""
        clean = np.empty(x.size)
        points = np.arange(self.POINTS + 1)
        i = 0
        while i < x.size:                          # up to the end of a period
            n = int(np.ceil((1.0 - self._phase) * self._period - 1e-6))
            part = x[i:i + n]
            phase = self._phase + np.arange(part.size) / self._period
            # a new estimate fades in during the first quarter of the period
            new = np.minimum(4.0 * phase, 1.0)
            at = phase * self.POINTS
            clean[i:i + n] = (part
                              - new * np.interp(at, points, self._shape)
                              - (1.0 - new) * np.interp(at, points,
                                                        self._old_shape))
            self._pieces.append((phase, part))
            self._phase += part.size / self._period
            i += n
            if part.size == n:
                self._phase -= 1.0
                phase, whole = (np.concatenate(v) for v in zip(*self._pieces))
                self._pieces = []
                if whole.size > 0.9 * self._nominal:
                    even = np.interp(points[:-1] / self.POINTS, phase, whole)
                    self._learn(np.fft.rfft(even)[self._k])
        return clean

    @staticmethod
    def _neighbours(values):
        """Average over each overtone and its two neighbours."""
        v = np.pad(values, 1, mode="edge")
        return (v[:-2] + v[1:-1] + v[2:]) / 3.0

    def _learn(self, new):
        """new: the overtones (complex) of the period that just ended."""
        before, self._before = self._before, new
        if before is None:
            return
        noise = self._neighbours(0.5 * np.abs(new - before) ** 2) + 1e-14
        if self._noise is not None:                # rises at once, falls slowly
            noise = np.maximum(noise, self._noise
                               + self.NOISE_FALL * (noise - self._noise))
        self._noise = noise
        if self._unsure is None:                   # the very first estimate
            self._hum, self._unsure = 0.5 * (new + before), noise
        else:
            miss = new - self._hum
            agree = np.maximum(self._neighbours(
                (miss * np.conj(self._miss)).real), 0.0)
            unsure = self._unsure + (self.CHANGE * np.abs(self._hum)) ** 2
            unsure = np.where(agree > self.JUMP * noise,
                              np.maximum(unsure, agree), unsure)
            belief = unsure / (unsure + noise)
            self._follow_period(new, noise)
            self._hum = self._hum + belief * miss
            self._unsure = (1.0 - belief) * unsure
            self._miss = (1.0 - belief) * miss
        spectrum = np.zeros(self.POINTS // 2 + 1, dtype=complex)
        spectrum[self._k] = self._hum
        shape = np.fft.irfft(spectrum)
        self._old_shape, self._shape = self._shape, np.append(shape, shape[0])

    def _follow_period(self, new, noise):
        """If the new period sits later or earlier than the estimate, the real
        period is longer or shorter than assumed."""
        turn = 2.0 * np.pi * self._k
        steep = float(np.sum((turn * np.abs(self._hum)) ** 2 / noise))
        if steep <= 0.0:
            return
        late = -float(np.sum(turn * (new * np.conj(self._hum)).imag / noise)
                      ) / steep
        # how exactly can this be measured? No hum, or loud contact: not at all
        trust = 1.0 / (1.0 + 500.0 ** 2 / (2.0 * steep))
        late = float(np.clip(late, -0.016, 0.016)) * trust         # in periods
        self._phase -= 0.2 * late
        lo, hi = 1.0 - self.MAX_OFFSET, 1.0 + self.MAX_OFFSET
        self._period = float(np.clip(self._period * (1.0 + 0.05 * late),
                                     lo * self._nominal, hi * self._nominal))

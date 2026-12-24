"""Removes mains hum (50 or 60 Hz and its overtones) from the needle signal.

Hum repeats itself with every mains period; needle sound does not. So this
filter learns what ONE period of the hum looks like and subtracts it.

  - It learns only while it is quiet: a period counts less, the more it differs
    from the period before it. Loud contact sound therefore cannot disturb it,
    and nothing "rings on" after a loud sound, as it does with notch filters.
  - Hum often jumps when the needle touches something, because the body carries
    it. Mostly the shape stays and only the strength changes: that is followed
    within one period, as soon as a period is almost pure hum.
  - If two periods agree with each other but not with the learned shape, the
    shape is out of date and is replaced within a fraction of a second.
  - The mains are never exactly 50 Hz, and the clock of the needle board is not
    exact either. The filter follows the real period by watching whether the
    learned shape slowly slides to one side.

Without hum it changes nothing (it subtracts practically zero).
"""
import numpy as np


class HumFilter:
    OVERTONES = 20          # hum is removed up to this multiple (1000 Hz)
    POINTS = 512            # points per mains period
    MEMORY_SEC = 1.0        # how long the past counts normally ...
    RELEARN = 0.75          # ... and the share kept per period after a jump
    MAX_OFFSET = 0.02       # the real period may differ from the nominal by 2 %
    REAL = 100.0            # the learned hum must stand out this much (power)
    PURE = 30.0             # "almost pure hum": this much more hum than the rest
    WEAKEST = 0.05          # smallest strength that is followed

    def __init__(self, rate, mains_hz):
        self._nominal = rate / float(mains_hz)     # samples per period
        self._keep = float(np.exp(-1.0 / (self.MEMORY_SEC * mains_hz)))
        self._k = np.arange(1, self.OVERTONES + 1)
        self.restart()

    def restart(self):
        self._period = self._nominal
        self._phase = 0.0                          # position in the period, 0..1
        self._pieces = []                          # the unfinished period
        self._before = None
        self._sum = np.zeros(self.OVERTONES, dtype=complex)
        self._weight = 0.0
        self._strength = self._strength_before = 1.0      # of the learned hum
        self._use(self._sum)

    def _use(self, overtones):
        """overtones: complex size of every overtone = the learned hum."""
        self._hum = overtones
        spectrum = np.zeros(self.POINTS // 2 + 1, dtype=complex)
        spectrum[self._k] = overtones
        shape = np.fft.irfft(spectrum)
        self._shape = np.append(shape, shape[0])

    def process(self, x):
        """Returns x without hum (same length, no delay)."""
        clean = np.empty(x.size)
        i = 0
        while i < x.size:                          # up to the end of a period
            n = int(np.ceil((1.0 - self._phase) * self._period - 1e-6))
            part = x[i:i + n]
            phase = self._phase + np.arange(part.size) / self._period
            # a new strength fades in during the first quarter of the period
            strength = np.interp(phase, (0.0, 0.25),
                                 (self._strength_before, self._strength))
            clean[i:i + n] = part - strength * np.interp(
                phase * self.POINTS, np.arange(self.POINTS + 1), self._shape)
            self._pieces.append((phase, part))
            self._phase += part.size / self._period
            i += n
            if part.size == n:
                self._phase -= 1.0
                phase, whole = (np.concatenate(v) for v in zip(*self._pieces))
                self._pieces = []
                if whole.size > 0.9 * self._nominal:
                    at = np.arange(self.POINTS) / self.POINTS
                    self._learn(np.fft.rfft(np.interp(at, phase, whole))[self._k])
        return clean

    def _learn(self, new):
        """new: the overtones of the period that just ended."""
        self._strength_before = self._strength
        if self._before is not None:
            noise = 0.5 * np.sum(np.abs(new - self._before) ** 2) + 1e-12
            self._follow_strength(new)
            wrong = np.sum(np.abs(0.5 * (new + self._before)
                                  - self._strength * self._hum) ** 2)
            keep = self.RELEARN if wrong > 4.0 * noise else self._keep
            self._follow_period(new, noise)
            self._sum = keep * self._sum + self._strength * new / noise
            self._weight = keep * self._weight + self._strength ** 2 / noise
            self._use(self._sum / self._weight)
        self._before = new

    def _follow_strength(self, new):
        """How strong is the hum now, compared with the learned one? Only
        believed if this period is almost pure hum - the learned one, larger or
        smaller. During contact it is not, and the last strength stays."""
        size = float(np.sum(np.abs(self._hum) ** 2))
        if size * self._weight < self.REAL:          # no real hum was learned
            self._strength = 1.0
            return
        now = float(np.sum((new * np.conj(self._hum)).real)) / size
        other = float(np.sum(np.abs(new - now * self._hum) ** 2))
        if now ** 2 * size > self.PURE * other and abs(now) > self.WEAKEST:
            change = now - self._strength
            jump = abs(change) > 0.2 * abs(self._strength)
            self._strength += change if jump else 0.2 * change

    def _follow_period(self, new, noise):
        """If the new period sits later or earlier than the learned shape, the
        real period is longer or shorter than assumed."""
        turn = 2.0 * np.pi * self._k
        steep = float(np.sum((turn * np.abs(self._hum)) ** 2))
        if steep <= 0.0:
            return
        late = -float(np.sum(turn * (new * np.conj(self._hum)).imag)) / steep
        # how exactly can this be measured? No hum, or loud contact: not at all
        error = noise / self.OVERTONES / (2.0 * steep)
        trust = 1.0 / (1.0 + error * 500.0 ** 2)
        late = float(np.clip(late, -0.016, 0.016)) * trust         # in periods
        self._phase -= 0.2 * late
        lo, hi = 1.0 - self.MAX_OFFSET, 1.0 + self.MAX_OFFSET
        self._period = float(np.clip(self._period * (1.0 + 0.05 * late),
                                     lo * self._nominal, hi * self._nominal))

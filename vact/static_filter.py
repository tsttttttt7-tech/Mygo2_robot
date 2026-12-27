"""Removes the static that the converter on the needle board makes by itself.

Most of the hiss in a recording does not come from the needle. The converter of
the ESP32-S3 (it turns the voltage into numbers) adds it in two ways:

  1  Uneven steps. Some numbers hardly ever occur: 4 of every 64 are skipped,
     and the numbers around them are off by up to 2.4. The slowly growing force
     of the hand therefore turns into a small staircase, which crackles.
  2  Jumps. About 3000 times per second, one single sample is 6 to 30 steps
     off. The next one is right again.

What happens to every sample:

    number from the board
      -> + the known error of this step (STATIC_STEPS)
      -> compared with a smooth line through its neighbours. Too far away
         (STATIC_JUMP)? Then it is a jump, and the line takes its place
      -> low-pass (STATIC_LOWPASS_HZ). The needle makes no sound above it

In loud or very high sound, many samples in a row are far away from the smooth
line. A jump stands alone. So the distance is also compared with the usual
distance of the samples around it (STATIC_LOUD), and real crackle stays as it is.

All this works during contact, too. That is the difference to the denoisers
(denoise.py): they can only turn down what is not louder than static.

Another board has other step errors. The filter notices within CHECK_SEC if
STATIC_STEPS does not fit the board, and then works without it. learn_steps.py
measures the right numbers.
"""
import numpy as np
from scipy.signal import firwin

from config import (STATIC_JUMP, STATIC_LOUD, STATIC_LOWPASS_HZ, STATIC_STEPS,
                    USB_DECIMATE, USB_SAMPLE_RATE)


class StaticFilter:
    AROUND = 10             # so many samples on both sides are looked at to find
    #                         the usual distance to the smooth line
    CHECK_SEC = 5.0         # so long it is watched whether STATIC_STEPS fits

    def __init__(self, rate=USB_SAMPLE_RATE, steps=STATIC_STEPS,
                 jump=STATIC_JUMP):
        taps = 31 * USB_DECIMATE + 1
        highest = 0.92 * rate / USB_DECIMATE / 2.0     # or it would fold back
        self._low = firwin(taps, min(STATIC_LOWPASS_HZ, highest), fs=rate,
                           window=("kaiser", 6.0))
        self._steps = None if steps is None else np.asarray(steps, dtype=float)
        self._jump = jump
        # samples needed on both sides of a sample to decide about it
        need = 2 + self.AROUND + taps - 1
        self.lag = -(-need // USB_DECIMATE) * USB_DECIMATE
        self._to_check = int(self.CHECK_SEC * rate)
        self._rest = np.zeros(2)
        self.steps_fit = None                # True / False once it is known
        self.restart()

    def restart(self):
        """The next samples do not follow the last ones."""
        self._tail = None

    def process(self, codes):
        """Numbers from the board in; just as many clean values out, which are
        `lag` samples late. The result does not depend on the packet size."""
        codes = np.asarray(codes).astype(int)
        x = codes.astype(float)
        if self._steps is not None:
            better = x + self._steps[codes % self._steps.size]
            if self.steps_fit is None:
                self._check_steps(x, better)
            x = better
        if self._tail is None:
            self._tail = np.full(2 * self.lag, x[0])
        x = np.concatenate([self._tail, x])
        self._tail = x[x.size - 2 * self.lag:].copy()
        if self._jump:
            line = self._smooth(_median_of_5(x))
            jumps = self._find_jumps(np.abs(x - line))
            x[jumps] = line[jumps]
        return self._smooth(x)[self.lag:x.size - self.lag]

    def _find_jumps(self, away):
        """away: distance of every sample to the smooth line."""
        n = self.AROUND
        far = np.flatnonzero(away[n:-n] > self._jump)
        around = np.lib.stride_tricks.sliding_window_view(away, 2 * n + 1)[far]
        usual = 1.48 * np.partition(around, n, axis=1)[:, n]     # median, made
        far += n                                # comparable to a standard deviation
        return far[away[far] > STATIC_LOUD * usual]

    def _smooth(self, x):
        return np.convolve(x, self._low, "same")

    def _check_steps(self, plain, better):
        """The right step errors make the finest noise smaller. The ones of
        another board make it bigger; then they are switched off."""
        edge = self._low.size
        if plain.size <= 2 * edge:
            return
        for i, x in enumerate((plain, better)):
            rest = (x - self._smooth(x))[edge:-edge]
            self._rest[i] += np.minimum(rest ** 2, 9.0).sum()     # no jumps
        self._to_check -= plain.size
        if self._to_check <= 0:
            self.steps_fit = bool(self._rest[1] < 1.01 * self._rest[0])
            if not self.steps_fit:
                self._steps = None


def _median_of_5(x):
    """Every sample becomes the median of itself and its four neighbours (much
    faster than a general median filter). The two at each end stay."""
    a, b, c, d, e = x[:-4], x[1:-3], x[2:-2], x[3:-1], x[4:]
    low = np.maximum(np.minimum(a, b), np.minimum(d, e))
    high = np.minimum(np.maximum(a, b), np.maximum(d, e))
    out = x.copy()
    out[2:-2] = np.maximum(np.minimum(low, high),
                           np.minimum(np.maximum(low, high), c))
    return out

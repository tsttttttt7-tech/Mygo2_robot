"""Step 2 of tissue clustering: FEEL the needle, do not only listen to it.

The piezo does not only pick up sound. When the hand pushes, the same signal
moves slowly, and 10 to 100 times further than any sound moves it. This slow part
tells two things that sound cannot tell:

  - DOES THE NEEDLE TOUCH ANYTHING? In the air the slow signal stands still. In a
    material it never does, because no hand is perfectly still. That is also true
    for rubber or sponge, which make hardly any sound.
  - IS IT PULLED OUT AGAIN? Then the force falls.

The amplifier only passes on changes: it forgets a constant force within
FORCE_FORGETS_SEC. This can be undone by adding up what it has forgotten:

    force = signal + (sum of the signal so far) / FORCE_FORGETS_SEC

Only the needle board delivers this slow part (live, or in raw_adc.npy). Without
it, the clustering decides by the sound alone.
"""
import math

import numpy as np


class NeedleForce:
    def __init__(self, settings, frame_sec):
        s = self._s = settings
        self.window = max(3, int(round(s["TOUCH_WINDOW_MS"] / 1000.0 / frame_sec)))
        self._forget = frame_sec / s["FORCE_FORGETS_SEC"]
        self._pull_frames = max(1, int(round(s["PULL_MS"] / 1000.0 / frame_sec)))
        self._push_frames = max(1, int(round(s["PUSH_MS"] / 1000.0 / frame_sec)))
        self._mv = 1.0 / s["USB_FULL_SCALE_MV"]             # one millivolt
        self._learn = int(round(s["TOUCH_LEARN_MS"] / 1000.0 / frame_sec))
        self.reset()

    def reset(self):
        self._rest = None                    # the slow signal in the air
        self._calm = 0.0                     # how much it moves in the air
        self._recent = np.zeros(2 * self.window)     # the newest frames: signal - rest,
        #                                      written twice: always in one piece
        self._i = 0
        self.let_go()

    def let_go(self):
        """The needle is in the air: no force."""
        self.force = self._sum = 0.0
        self._sign = 0                       # which way is "push": +1 or -1
        self._sides = [0.0, 0.0]             # largest force so far, both ways
        self._most, self._most_at = 0.0, self._i
        self._low = self._limit = 0
        self._least = None                   # smallest force since the pull-out

    # --- does it touch? -------------------------------------------------------
    def step(self, slow, at_limit=False):
        """One frame. slow: the signal averaged over one period of the mains, so
        that no hum is left. at_limit: the converter was at its limit. Returns
        -1 (certainly in the air) ... +1 (certainly in contact)."""
        s = self._s
        if self._rest is None:
            self._rest = slow
        self._at_limit = at_limit
        self._now = slow - self._rest
        i = self._i % self.window
        self._recent[i] = self._recent[i + self.window] = self._now
        self._i += 1
        self._sum += self._now
        self.force = self._now + self._sum * self._forget
        # How far did the force move within the window? A small constant offset
        # does not count: the amplifier needs a while to settle after a push
        if self._i < self.window:            # not enough to say anything yet
            return -1.0
        d = self._recent[i + 1:i + 1 + self.window]
        mean = d.sum() / self.window
        steady = max(0.0, abs(mean) - s["TOUCH_DRIFT_MV"] * self._mv)
        path = d + np.cumsum(d - mean) * self._forget
        moves = max(path.max() - path.min(), steady * self.window * self._forget)
        need = self._mv * min(max(s["TOUCH_MV"], s["TOUCH_TIMES"] * self._calm
                                  / self._mv), s["TOUCH_MOST_MV"])
        vote = max(-1.0, min(1.0, math.log2(max(moves, 1e-9) / need)))
        seen = self._i - self.window + 1
        if vote < 0.0:                       # in the air: follow slow drifts
            self._rest += 0.03 * (slow - self._rest)
        if vote < 0.0 or seen < self._learn:
            self._calm += max(0.01, 1.0 / seen) * (moves - self._calm)
        return vote

    # --- is it pulled out? ----------------------------------------------------
    def pulled_out(self):
        """Call this in every frame of a contact. Is the needle on its way out?
        Returns since how many frames (0 = it is not)."""
        s = self._s
        side = 0 if self.force > 0.0 else 1
        if abs(self.force) > self._sides[side]:
            self._sides[side] = abs(self.force)
            clear = max(self._sides) > s["PULL_LEAST_MV"] * self._mv
            if self._sign == 0 and clear:          # an insertion starts with a push
                self._sign = 1 - 2 * side
            if self._sign in (0, 1 - 2 * side) and self._sides[side] \
                    >= self._sides[1 - side]:
                self._most, self._most_at = self._sides[side], self._i
        push = self._sign * self.force
        self._low = self._low + 1 if push < s["PULL_SHARE"] * self._most else 0
        # at the limit nobody knows how fast the force falls, only that it does
        if self._at_limit and self._sign * self._now < 0.0:
            self._limit += 1.0
        else:
            self._limit = max(0.0, self._limit - 0.3)
        if self._most > s["PULL_LEAST_MV"] * self._mv \
                and max(self._low, self._limit) >= self._pull_frames:
            self._least = push
            return max(1, self._i - self._most_at)
        return 0

    def gives_way(self):
        """Is the hand letting go? Then it does not push, and the needle cannot
        enter a new layer. Either during the last PUSH_MS, or during twice that
        time, but then it must be twice as clear."""
        for k in (1, 2):
            n = min(k * self._push_frames, self.window)
            end = (self._i - 1) % self.window + self.window + 1
            least = k * self._s["PUSH_LEAST_MV"] * self._mv
            if self._sign * self._recent[end - n:end].sum() / n < -least:
                return True
        return False

    def pushed_in_again(self):
        """Call this in every frame after a pull-out."""
        push = self._sign * self.force
        self._least = min(self._least, push)
        again = push > self._s["PULL_AGAIN"] * self._most \
            and push - self._least > 0.5 * self._s["PULL_AGAIN"] * self._most
        if again:
            self.start_over()
        return again

    def start_over(self):
        """The needle is inside and pushed (again): forget how strong the force was
        before. A pull-out is judged by what comes from now on."""
        push = max(0.0, self._sign * self.force)
        self._sides, self._most_at = [0.0, 0.0], self._i
        self._most = self._sides[0 if self._sign >= 0 else 1] = push
        self._low = self._limit = 0

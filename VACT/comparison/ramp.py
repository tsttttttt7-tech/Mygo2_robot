"""The texture is an average over 40 frames. A frame at the beginning of a layer rests on few moments, or still on the layer before: it counts less."""
from exam import *
import third
class Ramp(third.Again):
    R, p = 40, 1.
    def begin(self, first): super().begin(first); self.raw = []
    def _r(self, j): return max(min(1., (j + 1) / self.R) ** self.p, 1e-3)
    def step(self, t, x=None, w=0., pop=0.):
        self.raw.append((x, w)); super().step(t, x, w * self._r(t - self._start) if x is not None else w, pop)
    def _close(self, last, noticed):
        super()._close(last, noticed); a = last - self._first
        for i in range(a, len(self.raw)):
            if i + 1 >= len(self._weight): break
            x, w = self.raw[i]; self._sum[i + 1] = self._sum[i]; self._weight[i + 1] = self._weight[i]
            if x is not None: v = w * self._r(i - a); self._sum[i + 1] += v * x; self._weight[i + 1] += v
if __name__ == "__main__":
    load(); grow(); plain = third.Again
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    J = [(None, 0)] + [(R, p) for R in (20, 40) for p in (1., 2.)]
    def go(j):
        if j[0] is None: third.Again = plain
        else: third.Again = Ramp; Ramp.R, Ramp.p = j
        return j, values(lambda k: VACT(APP, k))
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for j, v in pool.map(go, J): show(f"ramp {j}", v)

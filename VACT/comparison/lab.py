"""Building VACT: which parts help? Everything is judged like the other methods (same tries, held out)."""
from methods import *
import methods
from choose import groups, pick
def lates(n): return 8 if n in ("rocket", "both") else 1 if n == "lbp" else 0
_mix = {}
def mixed(sets, k):
    """several feature sets side by side, all equally late"""
    X, T = methods.X, methods.T; L = max(lates(n) for n in sets); key = (sets, k)
    if key not in _mix:
        def shift(x, d): return x if d == 0 else np.r_[np.repeat(x[:1], d, 0), x[:-d]]
        _mix[key] = np.hstack([shift(X[n][k], L - lates(n)) for n in sets])
    return _mix[key], np.concatenate([T[n]["noise"] for n in sets]), np.concatenate([T[n]["between"] for n in sets]), L

class Fused(Layers):
    """Layers + 1. evidence of many numbers is not counted twice (temper), 2. a border needs that the needle is pushed,
    3. the order of the tissues counts, 4. a pop helps the votes instead of a hard limit"""
    temper, order, pushed = 1., 0., None
    def reset(self): super().reset(); self._seen = set()
    def _which(self, end):
        a, b = self._start - self._first, end - self._first; weight = self._weight[b] - self._weight[a]
        if weight <= 1e-9: return max(self._number, 1)
        s = (self._sum[b] - self._sum[a]) / weight; wob = 1. + self._noise / weight; k = self._known; sc = np.full(k + 1, -1e300)
        if k:
            v = self._var[:k] + wob; sc[:k] = -.5 * self.temper * (np.log(v) + (s - self._mean[:k]) ** 2 / v).sum(1)
            if self._before: sc[self._before - 1] -= self._again
            if self.order:
                for i in range(k):
                    if i + 1 != self._before and (self._before, i + 1) not in self._seen: sc[i] -= self.order
        if k < self._most:
            v = self._between + wob; sc[k] = self._new - .5 * self.temper * (np.log(v) + (s - self._centre) ** 2 / v).sum() if k else 0.
        if 0 < self._number <= k + 1: sc[self._number - 1] += HOLD
        return int(np.argmax(sc)) + 1
    def _close(self, last, noticed):
        before = self._before; super()._close(last, noticed); self._seen.add((before, self._before))
class PopCusum(Cusum):
    """CUSUM whose votes also get what a pop says; a cut has to be where the needle is pushed"""
    pops = pushed = None; weight = 0.
    def step(self, t, x, w):
        if self.weight and t >= 3 and self.pops[t] > 0 and self._layer_w >= 5:
            if self._votes < SURE_ * self._need: self._calm = t - 3
            self._votes += self.weight * self.pops[t] * self._need / 10
        cut = super().step(t, x, w)
        if cut is not None and self.pushed is not None and not self.pushed[cut]: return None
        return cut
SURE_ = .3
def fused(sets, order=False, push=False, popvotes=False, temper=False):
    space = {**CUSUM, "scale": (1.2, .6, 4., log), **LAYER}
    if order: space["order"] = RAD(3., .5, 10.)
    if popvotes: space["popvotes"] = RAD(1.5, .3, 5.)
    if temper: space["temper"] = RAD(.5, .15, 1.)
    def make(q, k):
        tr = traces()[k]; x, no, be, L = mixed(sets, k); s2 = q["scale"] ** 2; no, be = no * s2, be * s2
        z = PopCusum(no, q["limit"], q["votes"], q["smooth"]); z.pops, z.weight = np.r_[np.zeros(3), tr.pop[:tr.n]], q.get("popvotes", 0.); z.pushed = tr.pushed if push else None
        m = Fused(z, no, be, q["new"], int(q["shortest"]), q["again"], q["pop"], MOST, LEAST, MATCH); m.temper, m.order = q.get("temper", 1.), q.get("order", 0.)
        return follow(tr, m, x * q["scale"], L)
    return make, space
def judge(name, a):
    """held-out live and end score"""
    marked, recs, real = groups(); m = a[:, :, 1]; at = [pick(m, recs, real, r) for r in recs]; h = a[at, np.arange(len(recs))]
    return f"{name:44s} live: real {h[real, 1].mean():.3f} glued {h[~real, 1].mean():.3f} = {(h[real, 1].mean() + h[~real, 1].mean()) / 2:.3f} | end {h[real, 0].mean():.3f} {h[~real, 0].mean():.3f} | borders {h[:, 2].sum() / h[:, 3].sum():.2f} false {h[:, 4].mean():.2f} | best try {max(.5 * m[:, real].mean(1) + .5 * m[:, ~real].mean(1)):.3f}"
JOBS = {}
def part(job):
    n, p, tries = job; load(); make, space = JOBS[n]; marked = groups()[0]; return n, p, np.array([[list(score(traces()[k], *make(q, k)).values()) for k in marked] for q in draw(space, tries)[p::4]])
def run_all(jobs, tries=32):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    JOBS.update(jobs); load(); traces(); out = {n: [None] * 4 for n in jobs}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for n, p, r in pool.map(part, [(n, p, tries) for n in jobs for p in range(4)]): out[n][p] = r
    res = {}
    for n in jobs:
        a = np.zeros((tries,) + out[n][0].shape[1:])
        for p in range(4): a[p::4] = out[n][p]
        res[n] = a; print(judge(n, a), flush=True)
    return res

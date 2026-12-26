"""VACT, third design. The plain way to choose a number (LayerMethod) did better than the experts' log-odds when both were tuned with
the same effort. So: plain numbering + second look with the same model (VA's regroup) + one or more border finders."""
from two import *
from tissue_groups import regroup
class Calm(Cusum):
    """The texture is an average over 0.4 s: right after the needle has touched, it rests on a few columns only and still drifts.
    So the layer is measured only after `settle` frames."""
    settle = 0; fresh = False
    def start(self): super().start(); self.k = 0
    def step(self, t, x, w):
        self.k += 1
        if self.k <= self.settle: self._calm = t; return None
        c = super().step(t, x, w)
        if c is not None and self.fresh: self.start(); c = min(c + int(self._smooth) // 4, t - 1)
        return c
class Again(Layers):
    order = 0.; new2 = 1.; cap = None
    def end(self, last, t):
        super().end(last, t)
        if len(self._layers) > 1: self._second_look()
    def _second_look(self):
        L = self._layers[-60:]; x = np.array([a.sound for a in L]); var = 1 + self._noise / np.array([a.weight for a in L])[:, None]; use = self._between > 1e-6; old = np.array([a.number for a in L])
        new = regroup(x[:, use], var[:, use], np.minimum(old, self._most), np.array([a.last - a.first for a in L], float), self._centre[use], self._between[use], self.new2, self._most, [a.insertion for a in L], self._again, self.order)
        if (np.asarray(new) != old).any():
            for a, q in zip(L, new): a.number = int(q)
            u = sorted({a.number for a in self._layers}); now = {n: min(i, self._most) for i, n in enumerate(u, 1)}; self._forget_tissues()
            for a in sorted(self._layers, key=lambda a: a.number): a.number = now[a.number]; self._learn(a); self._put(a.first, a.last, a.number)
def third(sets, finds, look=True):
    """finds: list of (feature sets, limit name, votes name)"""
    space = {**CUSUM, "scale": (.8, .5, 2.5, log), **LAYER, "settle": (40, 30, 45, whole)}
    if look: space.update(new2=(1., .1, 8., log), order=(1., .05, 8., log))
    if len(finds) > 1: space.update(limit2=SP["limit2"], votes2=SP["votes2"])
    def make(q, k):
        every = tuple(dict.fromkeys(sets + sum(finds, ()))); x, no, be, L = mixed(every, k); s2 = q["scale"] ** 2; no, be = no * s2, be * s2; at = {n: slice(7 * i, 7 * i + 7) for i, n in enumerate(every)}; fs = []
        for i, fi in enumerate(finds):
            use = np.concatenate([np.arange(at[n].start, at[n].stop) for n in fi]); f = Calm(no[use], q["limit" if i == 0 else "limit2"], q["votes" if i == 0 else "votes2"], q["smooth"]); f.use = use; f.settle = q.get("settle", 0) if fi != ("va",) else 0; f.fresh = q.get("fresh", True); fs.append(f)
        z = Two(*fs, q.get('pops', False)) if len(fs) == 2 else Sub(fs[0]); m = (Again if look else Layers)(z, no, be, q["new"], int(q["shortest"]), q["again"], q["pop"], MOST, LEAST, MATCH); d = 7 * len(sets)
        if d < no.size: m._between = np.r_[be[:d], np.full(no.size - d, 1e-9)]; m._noise = no; m.mute = d
        if look: m.new2, m.order = q["new2"], q["order"]
        if d < no.size: return follow(traces()[k], Mute(m, d), x * q["scale"], L)
        return follow(traces()[k], m, x * q["scale"], L)
    return make, space
class Sub:
    memory = None
    def __init__(self, f): self.f = f
    def start(self): self.f.start()
    def step(self, t, x, w): return self.f.step(t, x[self.f.use], w)
def Mute(m, d):
    """numbers from d on are for borders only: the method itself does not see them"""
    f = m._finder; m._noise = m._noise[:d]; m._between = m._between[:d]; m.reset(); full = {}
    class F:
        memory = None
        def start(self): f.start()
        def step(self, t, x, w): return f.step(t, full["x"], w)
    m._finder = F(); step = m.step
    def st(t, x=None, w=0., pop=0.): full["x"] = x; return step(t, None if x is None else x[:d], w, pop)
    m.step = st; return m
C, H, A, G = "va", "haralick", "lbp", "hog"
DESIGNS = {"H / H, look": third((H,), [(H,)]), "CH / H, look": third((C, H), [(H,)]), "H / lbp, look": third((H,), [(A,)]), "H / H + color, look": third((H,), [(H,), (C,)]), "HG / H, look": third((H, G), [(H,)])}
if __name__ == "__main__":
    import evolve
    load(); q = dict(limit=1.32, votes=18.63, smooth=43, scale=.68, new=2.14, shortest=80, again=7.34, pop=3.16)
    for k in (3, 10): a, b = third((H,), [(H,)], False)[0](q, k), ALL["Haralick"][0](q, k); print("no look = Haralick:", (a[0] == b[0]).all(), (a[1] == b[1]).all())
    grow(); hv = values(lambda k: ALL["Haralick"][0](q, k)); show("Haralick", hv)
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    W = {**q, "new2": 2., "order": .5, "settle": 30, "fresh": True, "limit2": .6, "votes2": 30.}; G_ = {f"{a}": {**W, **a} for a in (dict(pops=False), dict(pops=True), dict(pops=True, settle=40), dict(settle=40), dict(shortest=50), dict(shortest=50, pops=True), dict(votes=15.), dict(limit2=.4, votes2=20.))}
    def go(n): return n, values(lambda k: DESIGNS["H / H + color, look"][0](G_[n], k))
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for n, v in pool.map(go, G_): show(n, v)

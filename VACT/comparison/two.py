"""Blind spot of VACT 1: a border at which only the color changes. Two CUSUMs side by side: texture and color."""
from dev import *
from border_finders import FIRST, SURE
class Two:
    memory = None
    def __init__(self, a, b, reset): self.f = (a, b); self.reset_ = reset
    def start(self): [f.start() for f in self.f]; self.t = 0
    def step(self, t, x, w):
        self.t = t; cuts = [f.step(t, x[f.use], w) for f in self.f]; got = [c for c in cuts if c is not None]
        if not got: return None
        for f, c in zip(self.f, cuts):
            if c is None: self.renew(f)
        return min(got)
    def renew(self, f):
        if getattr(f, 'fresh', False): return f.start()
        f._layer, f._layer_w, f._votes, f._calm = f._now, f._now_w, 0., self.t
    def border(self, last):
        if self.reset_ and last < self.t: [self.renew(f) for f in self.f if getattr(f, 'fresh', False) or f._votes > 0 or f._layer_w > 2 * f._now_w]
SP = {**experts(("va", "haralick"), ("lbp",), scale=(1.2, .6, 2.5, log))[1], "limit2": (1.6, .4, 4., log), "votes2": (40., 10., 80., lin)}
SP["limit"] = (SP["limit"][0], .5, SP["limit"][2], SP["limit"][3])
def two(reset=False, sets=("va", "haralick"), find="lbp"):
    def make(q, k, tr=None, xs=None):
        tr = tr or traces()[k]; every = sets + (find,); x, no, be, L = mixed(every, k) if xs is None else xs; s2 = q["scale"] ** 2; no, be = no * s2, be * s2; d = 7 * len(sets)
        a, b = Cusum(no[d:], q["limit"], q["votes"], q["smooth"]), Cusum(no[:7], q["limit2"], q["votes2"], q["smooth"]); a.use, b.use = slice(d, None), slice(0, 7)
        m = Experts(Two(a, b, reset), no, be, q["new"], int(q["shortest"]), q["again"], q["pop"], MOST, LEAST, MATCH); m.groups, m.clip = np.arange(0, d, 7), q["clip"]; m._between = m._between.copy(); m._between[d:] = 1e-9
        return follow(tr, m, x * q["scale"], L)
    return make
def _p(job):
    n, q, r = job; v = values(lambda k: two(r)(q, k)); return n, v
def many(jobs):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool: out = dict(pool.map(_p, jobs))
    return out
BEST = {'limit': 0.92, 'votes': 55.78, 'smooth': 35, 'scale': 0.73, 'new': 0.54, 'shortest': 60, 'again': 14.98, 'pop': 4.2, 'clip': 13.18}
if __name__ == "__main__":
    load(); grow(); jobs = [("one finder", {**BEST, "limit2": 1e9, "votes2": 50}, False), ("one, renewed at pops", {**BEST, "limit2": 1e9, "votes2": 50}, True)]
    jobs += [(f"color limit {l} votes {v}", {**BEST, "limit2": l, "votes2": v}, False) for l in (.5, .8, 1.2, 2.) for v in (20, 40)]
    out = many(jobs)
    for n, _, _ in jobs: show(n, out[n])

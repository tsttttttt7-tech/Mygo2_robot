"""VACT, last repairs: (1) frames in which the converter was at its limit are left out (VA repeats the last sound there, which looks like a
new, perfectly even texture); (2) frames that rest on a picture that is not full yet count less."""
from ramp import *
import copy, importlib.util as _u2
_s2 = _u2.spec_from_file_location("tf2", os.path.join(HERE, "..", "vact", "VA", "texture_features.py")); tf2 = _u2.module_from_spec(_s2); _s2.loader.exec_module(tf2)
def texture(k):
    t = traces()[k]; f = tf2.TextureFeatures(); out = np.zeros((t.n, 7)); lost = t.heard.lost
    for q in range(t.n):
        if lost[q] and q: out[q] = out[q - 1]
        else: out[q] = f.step(t.G[q] if t.w[q] > 0 else None, t.w[q], t.quiet[q])
    return out
_W = {}
def without_lost(k):
    if k not in _W: t = copy.copy(traces()[k]); t.w = np.where(t.heard.lost[:t.n], 0., t.w); _W[k] = t
    return _W[k]
def prepare():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool: methods.X["texture"] = list(pool.map(texture, range(len(traces())), chunksize=4))
    methods.T["texture"] = methods.T["haralick"]
def run4(q, k, skip=True, weight=True, R=20, p=1.):
    """VACT with the repairs"""
    third.Again = Ramp if R else PLAIN; Ramp.R, Ramp.p = R or 1, p
    make = third.third(("texture" if skip else "haralick",), [("texture" if skip else "haralick",), ("va",)])[0]; tt = traces(); keep = tt[k]
    if weight: tt[k] = without_lost(k)
    try: return make(q, k)
    finally: tt[k] = keep
PLAIN = third.Layers.__subclasses__ and [c for c in Ramp.__mro__ if c.__name__ == "Again"][0]
if __name__ == "__main__":
    load(); grow(); prepare(); from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    J = {"as it was": dict(skip=False, weight=False, R=0), "texture skips lost": dict(weight=False, R=0), "lost do not count": dict(skip=False, R=0), "both": dict(R=0), "both + ramp 20": dict(R=20), "both + ramp 10": dict(R=10), "both + ramp 40": dict(R=40), "both + ramp 20, new 1.5": dict(R=20)}
    def go(n): return n, values(lambda k: run4({**APP, "new": 1.3} if "1.5" in n else APP, k, **J[n]))
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for n, v in pool.map(go, J): show(n, v)

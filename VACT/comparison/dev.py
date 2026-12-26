"""A larger development set for VACT: 5 real + 160 glued + 11 order recordings + demo. Seed 99 is kept for the final exam."""
from fresh import *
PATH = os.path.join(CACHE, "ext.pkl")
def grow():
    """sessions 57 .. 176: glued with other dice"""
    if len(traces()) == 57: add(pickle.load(open(PATH, "rb")))
def index():
    tt = traces(); real = [k for k, t in enumerate(tt) if t.kind == "real"]; gl = [k for k, t in enumerate(tt) if t.kind == "glued"]; od = [k for k, t in enumerate(tt) if t.kind == "order"]; return real, gl, od, 56
def values(run):
    """run(k) -> (end, live). one row per session: live, end, found, borders, false (order recordings and demo: score twice)"""
    tt = traces(); out = np.zeros((len(tt), 5))
    for k, t in enumerate(tt):
        e, l = run(k)
        if t.parts: s_ = score(t, e, l); out[k] = s_["live"], s_["end"], s_["found"], s_["borders"], s_["false"]
        elif t.kind == "order": out[k, 0], out[k, 1] = order_score(t, l), order_score(t, e)
        else: out[k, 0], out[k, 1] = demo_score(t, l), demo_score(t, e)
    return out
def total(v, without=(), col=0):
    """v: (..., sessions). mean of: real, glued, order+demo"""
    tt = traces(); r, g, o_, d = index(); r = [k for k in r if not set(tt[k].recs) & set(without)]; g = [k for k in g if not set(tt[k].recs) & set(without)]
    return (v[..., r, col].mean(-1) + v[..., g, col].mean(-1)) / 2 * .75 + .25 * v[..., o_ + [d], col].mean(-1)
def honest(a):
    """a: tries x sessions x 5 -> held-out table: settings for a recording never seen this recording"""
    tt = traces(); r, g, o_, d = index(); out = np.zeros(a.shape[1:]); c = {}
    for k, t in enumerate(tt):
        w = tuple(t.recs) if t.parts else ()
        if w not in c: c[w] = int(total(a, w).argmax())
        i = c[w]
        if not t.parts:                                # an order recording: chosen without itself
            rest = [q for q in o_ + [d] if q != k]; i = int(((a[:, r, 0].mean(1) + a[:, g, 0].mean(1)) / 2 * .75 + .25 * a[:, rest, 0].mean(1)).argmax())
        out[k] = a[i, k]
    return out
def show(name, v):
    r, g, o_, d = index(); print(f"{name:34s} live: real {v[r, 0].mean():.3f} glued {v[g, 0].mean():.3f} order {v[o_, 0].mean():.2f} demo {v[d, 0]:.2f} = {total(v):.3f} | end: {v[r, 1].mean():.3f} {v[g, 1].mean():.3f} {v[o_, 1].mean():.2f} {v[d, 1]:.2f} = {total(v, col=1):.3f} | borders {v[r + g, 2].sum() / v[r + g, 3].sum():.2f} false {v[r + g, 4].mean():.2f}", flush=True)
MAKERS = {}
def _part(job):
    n, p, tries = job; make, space = MAKERS[n]; return n, p, np.array([values(lambda k: make(q, k)) for q in draw(space, tries)[p::4]])
def explore(jobs, tries=32, save=None):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    MAKERS.update(jobs); load(); grow(); out = {n: [None] * 4 for n in jobs}; res = {}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for f_ in as_completed([pool.submit(_part, (n, p, tries)) for n in jobs for p in range(4)]):
            n, p, r = f_.result(); out[n][p] = r
            if all(x is not None for x in out[n]):
                a = np.zeros((tries,) + r.shape[1:]); 
                for q in range(4): a[q::4] = out[n][q]
                res[n] = a; show(n, honest(a))
                if save: pickle.dump(res, open(os.path.join(CACHE, save), "wb"))
    return res
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool: got = list(pool.map(prep, build(7) + build(8) + build(9)))
    keep = {"lbp", "haralick", "hog", "gabor", "rocket", "rqa", "emission", "events", "tamura", "scattering", "cepstrum", "bands"}
    pickle.dump(got, open(PATH, "wb")); add(got); tt = traces(); show("VA as delivered", values(lambda k: (tt[k].va_end, tt[k].va_live))); show("VACT prototype 1", values(lambda k: vact[0](VACT_SET, k)))

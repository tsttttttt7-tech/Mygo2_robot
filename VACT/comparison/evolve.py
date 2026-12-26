"""Search in earnest: many random tries, then small changes of the best ones. The same budget for every design."""
from dev import *
C, H, A, G, B = "va", "haralick", "lbp", "hog", "gabor"
DES = {"CH / lbp": experts((C, H), (A,), scale=(1.2, .6, 2.5, log)), "CHG / H": experts((C, H, G), (H,), scale=(1.2, .6, 2.5, log)), "CHG / lbp+G": experts((C, H, G), (A, G), scale=(1.2, .6, 2.5, log)), "Haralick": ALL["Haralick"], "HOG": ALL["HOG"], "LBP": ALL["LBP"]}
if len(sys.argv) > 1 and sys.argv[1] == "third":
    del sys.argv[1]; from third import DESIGNS; DES = DESIGNS
def ev(job):
    n, q, ks = job; tt = traces(); out = np.zeros((len(tt), 2))
    for k in ks:
        e, l = DES[n][0](q, k); t = tt[k]
        if t.parts: s_ = score(t, e, l); out[k] = s_["live"], s_["end"]
        elif t.kind == "order": out[k] = order_score(t, l), order_score(t, e)
        else: out[k] = demo_score(t, l), demo_score(t, e)
    return out
def mutate(q, space, r):
    q = dict(q)
    for k, (d, a, b, how) in space.items():
        if r.rand() < .35:
            z = r.randn() * .15; v = q[k] + z * (b - a) if how == lin else q[k] * (b / a) ** z; v = min(max(v, a), b); q[k] = int(round(v)) if how == whole else float(v)
    return q
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp, time
    load(); grow(); tt = traces(); r_, g_, o_, d_ = index(); ks = r_ + g_[::2] + o_ + [d_]; GEN, N = 5, 24
    names = sys.argv[1:] or list(DES)
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for n in names:
            t0 = time.time(); space = DES[n][1]; r = np.random.RandomState(5); Q = draw(space, 56, 11); V = []
            def J(v): w = [sum(p) for p in ()]; a = v[..., 0]; b = v[..., 1]; f = lambda x: (x[r_].mean() + x[g_[::2]].mean()) / 2 * .75 + .25 * x[o_ + [d_]].mean(); return .7 * f(a) + .3 * f(b)
            V += list(pool.map(ev, [(n, q, ks) for q in Q], chunksize=2))
            if n.endswith('look'): Q[1] = {**{k: v[0] for k, v in space.items()}, **dict(limit=1.32, votes=18.63, smooth=43, scale=.68, new=2.14, shortest=80, again=7.34, pop=3.16, settle=40, limit2=.6, votes2=30.)}; V[1] = ev((n, Q[1], ks))
            for g in range(GEN):
                top = np.argsort([-J(v) for v in V])[:8]; new = [mutate(Q[top[i % 8]], space, r) for i in range(N)]; V += list(pool.map(ev, [(n, q, ks) for q in new], chunksize=1)); Q += new
            j = np.array([J(v) for v in V]); o = np.argsort(-j); v = V[o[0]]; print(f"{n:14s} {j[o[0]]:.3f} (random only {j[:56].max():.3f}) live real {v[r_, 0].mean():.3f} glued {v[g_[::2], 0].mean():.3f} order {v[o_, 0].mean():.2f} demo {v[d_, 0]:.2f} end {v[r_, 1].mean():.3f} {v[g_[::2], 1].mean():.3f} {v[o_, 1].mean():.2f} {v[d_, 1]:.2f}  {time.time() - t0:.0f}s"); print("    ", {a: round(float(b), 2) for a, b in Q[o[0]].items()}, flush=True)
            pickle.dump((Q, V, j), open(os.path.join(CACHE, f"evo_{n.replace(' ', '').replace('/', '_')}.pkl"), "wb"))

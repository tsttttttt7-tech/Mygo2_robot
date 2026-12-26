"""Proof that a method is online: a session is cut off in the middle. Everything (front end, features, method) runs again on
the shorter recording. Up to the cut, what is shown live must be exactly the same - otherwise the future was used."""
import methods, features
from methods import *
import time
from scipy.signal import butter, sosfilt
CUTS = ((4, .55), (4, .8), (12, .4), (30, .7))
def acf(tr, sig):
    x = sosfilt(butter(4, [80, 9000], "bp", fs=RATE, output="sos"), sig.astype(float))[::2]; x = np.r_[np.zeros(640), x, np.zeros(800)]
    fr = np.lib.stride_tricks.sliding_window_view(x, 640)[200::200][:tr.n] * np.hanning(640); return np.array([(fr[:, :640 - l] * fr[:, l:]).sum(1) for l in range(11)]).T * 1e4 / 640
def shorten(job):
    k, share, s_ = job; p = s_.piece; n = int(len(p.signal) * share) // HOP * HOP
    s2 = s_._replace(piece=Piece(p.signal[:n], cut=p.cut[:n], slow=p.slow[:n])); tr = make_trace(s2); return tr, features.compute((0, tr, s2.piece.signal))[1], acf(tr, s2.piece.signal)
def add(short):
    load(); tt = traces(); X, T = methods.X, methods.T
    for tr, fe, ac in short:
        tt.append(tr); methods.ACF.append(ac); X["va"].append(tr.G @ VA_DIRECTIONS); X["picture"].append(ft.picture(tr))
        for n in fe: X[n].append((fe[n] - T[n]["mu"]) @ T[n]["to"])
        p, q = X["va"][-1], X["rocket"][-1]; X["both"].append(np.hstack([np.r_[np.repeat(p[:1], 8, 0), p[:-8]], .8 * q]))
def test(name):
    if name == "Vote of four":
        import choose
        runs = lambda q, k: choose.vote(k, [ALL[n][0](draw(ALL[n][1], 2, 7)[-1], k) for n in choose.FOUR]); space = {}
    elif name == "VACT":
        from last import VACT, DESIGNS; runs, space = VACT, DESIGNS["H / H + color, look"][1]
    else: runs, space = ALL[name]
    bad, frames_, dt = 0, 0, 0.
    for q in draw(space, 3, 7)[:1 if name in ("Vote of four",) else 3]:
        for i, (k, _) in enumerate(CUTS):
            j = 57 + i; t0 = time.time(); full = runs(q, k)[1]; dt += time.time() - t0; frames_ += traces()[k].n
            cut = runs(q, j)[1]; n = traces()[j].n - LATE - 1; bad += int((full[:n] != cut[:n]).sum())
    return name, bad, 1000 * dt / frames_
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    ss = pickle.load(open(os.path.join(CACHE, "sessions.pkl"), "rb"))
    with ProcessPoolExecutor(4) as pool: short = list(pool.map(shorten, [(k, a, ss[k]) for k, a in CUTS]))
    pickle.dump([acf(t, s_.piece.signal) for t, s_ in zip(traces(), ss)], open(os.path.join(CACHE, "acf.pkl"), "wb"))
    add(short); tt = traces(); X, F = methods.X, methods.F
    for n in F[0]:                                                  # the features themselves
        d = [np.abs(X[n][57 + i] - X[n][k][:tt[57 + i].n])[:tt[57 + i].n - 1].max() for i, (k, _) in enumerate(CUTS)]
        if max(d) > 1e-3: print("feature", n, "looks ahead", np.round(d, 4), [int(np.flatnonzero((np.abs(X[n][57 + i] - X[n][k][:tt[57 + i].n]) > 1e-3).any(1))[0]) - tt[57 + i].n for i, (k, _) in enumerate(CUTS) if d[i] > 1e-3])
    import fourth; fourth.prepare()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool: r = list(pool.map(test, list(ALL) + ["VACT"]))
    pickle.dump({a: (b, c) for a, b, c in r}, open(os.path.join(CACHE, "causal.pkl"), "wb"))
    print("look ahead:", [(a, b) for a, b, c in r if b] or "none of", len(r)); print("slowest (ms per 10 ms frame):", [(a, round(c, 2)) for a, b, c in sorted(r, key=lambda q: -q[2])[:12]])

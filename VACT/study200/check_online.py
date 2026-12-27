"""Proof that every method is online: an old session is cut off in the middle and EVERYTHING (front end, sound, method) runs again on the shorter
recording. Up to the cut, the live labels must be exactly the same, or the future was used. Also: computing time per 10 ms frame."""
import extra; from extra import *
if "niche" in sys.argv: import registry2; sys.argv.remove("niche"); ONLY = registry2.NEWONES
else: ONLY = None
import time, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
CUTS = ((4, .55), (4, .8), (12, .4), (30, .7))
def shorten(job):
    k, share, s_ = job; p = s_.piece; n = int(len(p.signal) * share) // HOP * HOP; return extra.prep(s_._replace(piece=Piece(p.signal[:n], cut=p.cut[:n], slow=p.slow[:n])))
def test(name):
    bad = frames_ = 0; dt = 0.
    for q in draw(P[name]["space"], 3, 7)[:2]:
        for i, (k, _) in enumerate(CUTS):
            j = 57 + i
            if P[name]["taught"]: teach_(name, q, k)
            t0 = time.time(); full = P[name]["make"](q, k)[1]; dt += time.time() - t0; frames_ += traces()[k].n; cut = P[name]["make"](q, j)[1]; n = traces()[j].n - LATE - 1; bad += int((full[:n] != cut[:n]).sum())
    return name, bad, 1000 * dt / frames_
def teach_(name, q, k):
    try: P[name]["make"](q, k)                    # trains (kept), so that the time below is the live time only
    except Exception: raise
if __name__ == "__main__":
    ss = pickle.load(open(os.path.join(CACHE, "sessions.pkl"), "rb")); p = os.path.join(CACHE2, "short.pkl")
    if not os.path.exists(p):
        with ProcessPoolExecutor(4) as pool: pickle.dump(list(pool.map(shorten, [(k, a, ss[k]) for k, a in CUTS])), open(p, "wb"))
    load(); add_ready(pickle.load(open(p, "rb"))); tt = traces()
    for n in M.X:
        d = [np.abs(M.X[n][57 + i] - M.X[n][k][:tt[57 + i].n])[:tt[57 + i].n - 1].max() for i, (k, _) in enumerate(CUTS)]
        if max(d) > 1e-3: print("sound", n, "looks ahead", np.round(d, 4))
    names = [n for n in (ONLY or P) if len(sys.argv) < 2 or n in sys.argv[1:]]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool: r = list(pool.map(test, names))
    pickle.dump({a: (b, c) for a, b, c in r}, open(os.path.join(CACHE2, "online_niche.pkl" if ONLY else "online.pkl"), "wb")); print("look ahead:", [(a, b) for a, b, c in r if b] or "none of", len(r)); print("slowest (ms per 10 ms frame):", [(a, round(c, 2)) for a, b, c in sorted(r, key=lambda q: -q[2])[:14]])

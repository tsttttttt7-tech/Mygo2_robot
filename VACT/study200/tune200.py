"""All candidates, the same 24 tries each, on the 45 marked old sessions. Everything is kept; settings are chosen later, never with the judged recording."""
from registry import *
import time
if "niche" in sys.argv: import registry2; sys.argv.remove("niche"); ONLY = registry2.NEWONES
else: ONLY = None
OUT2 = os.path.join(CACHE2, "tries"); os.makedirs(OUT2, exist_ok=True)
def safe(n): return "".join(c if c.isalnum() else "_" for c in n)
def work(job):
    n, p = job; load(); qs = draw(P[n]["space"])[p::4]; ks = [k for k, t in enumerate(traces()[:57]) if t.parts]; t0 = time.time(); a = np.array([[marks(traces()[k], *P[n]["make"](q, k)) for k in ks] for q in qs]); return n, p, a, time.time() - t0
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed; import multiprocessing as mp
    load(); names = [n for n in (ONLY or P) if not os.path.exists(f"{OUT2}/{safe(n)}.pkl") and (len(sys.argv) < 2 or n in sys.argv[1:])]; ks = [k for k, t in enumerate(traces()[:57]) if t.parts]; recs = [traces()[k].recs for k in ks]; real = np.array([traces()[k].kind == "real" for k in ks]); got = {}; r_ = np.random.RandomState(0)
    for k in range(57):                                          # everything compiled and cached before the fork
        for q in SETS: sets(q, k)
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for j in as_completed([pool.submit(work, (n, p)) for n in names for p in range(4)]):
            try: n, p, a, dt = j.result()
            except Exception as e: print("<<<<", type(e).__name__, str(e)[:300], flush=True); continue
            got.setdefault(n, {})[p] = (a, dt)
            if len(got[n]) == 4:
                S = np.zeros((TRIES,) + a.shape[1:])
                for q in range(4): S[q::4] = got[n][q][0]
                pickle.dump(dict(marks=S, tries=draw(P[n]["space"])), open(f"{OUT2}/{safe(n)}.pkl", "wb")); H, at, b = judge(S, recs, real); v = average(H, real); print(f"{n:34s} {v[0]:.3f} end {v[1]:.3f} time {v[2]:.3f}  {sum(g[1] for g in got[n].values()):.0f}s", flush=True); got[n] = {0: 0}

"""the numbers that every method shows live, for every session. Old sessions: settings chosen without the recordings of that session. New: settings from the old ones"""
from blind import *; import registry2, sys
def job(n):
    d = pickle.load(open(f"{OUT2}/{safe(n)}.pkl", "rb")); ks = OLD; recs = [traces()[k].recs for k in ks]; real = np.array([traces()[k].kind == "real" for k in ks]); H, at, b = judge(d["marks"], recs, real); out = {}
    try:
        for k, a in zip(ks, at): out[k] = np.asarray(P[n]["make"](d["tries"][a], k)[1][:traces()[k].n], np.int8)
        for k in NEW_: out[k] = np.asarray(P[n]["make"](d["tries"][b], k)[1][:traces()[k].n], np.int8)
        return n, out, ""
    except Exception as e: return n, None, repr(e)[:200]
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed; import multiprocessing as mp, registry
    NEW_ = start(os.path.join(CACHE2, "new.pkl")); OLD = [k for k, t in enumerate(traces()[:57]) if t.parts]; registry.TEACH = None; q = os.path.join(CACHE2, "live_all.pkl"); res = pickle.load(open(q, "rb")) if os.path.exists(q) else {}
    names = [n for n in P if not P[n]["taught"] and os.path.exists(f"{OUT2}/{safe(n)}.pkl") and n not in res]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for j in as_completed([pool.submit(job, n) for n in names]):
            n, o, e = j.result()
            if e: print("<<<<", n, e, flush=True)
            else: res[n] = o
    pickle.dump(res, open(q, "wb")); print(len(res), "methods")

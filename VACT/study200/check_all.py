"""Function test: artificial needle sounds with a known answer. Three materials that differ in color, evenness and crackling. A border
finder, clusterer or classifier that cannot reach 80 points with ANY of its settings is broken (or cannot do this task at all) and is not listed.
Not left out, although some stay below 80: methods whose point is WHAT they listen to (sound descriptions, pops, force, needle events). The artificial
sounds have no force and no real needle crackle, so this test says little about them. Their value is noted in frozen.json ("function_test")."""
import extra; from extra import *
if "niche" in sys.argv: import registry2; sys.argv.remove("niche"); ONLY = registry2.NEWONES
else: ONLY = None
from scipy.signal import butter, sosfilt
def material(m, n, r):
    lo, hi, amp, rate, even = {"soft": (120, 500, .05, 3, .3), "dry": (900, 3000, .035, 40, .9), "wet": (3500, 9000, .03, 12, .1)}[m]; x = sosfilt(butter(2, [lo, hi], "bp", fs=RATE, output="sos"), r.randn(n + 4000))[4000:]; x /= x.std(); e = np.interp(np.arange(n), np.arange(0, n + 2000, 2000), r.randn(len(np.arange(0, n + 2000, 2000)))); x *= np.exp(even * e)
    for t in np.flatnonzero(r.rand(n) < rate / RATE): k = min(400, n - t); x[t:t + k] += r.choice([-1, 1]) * (2 + 3 * r.rand()) * np.exp(-np.arange(k) / 60.) * np.sin(np.arange(k) * 2 * np.pi * np.sqrt(lo * hi) / RATE)
    return amp * x
def artificial(seed):
    r = np.random.RandomState(seed); x, truth, t = [r.randn(int(1.2 * RATE)) * 2e-4], [], 1.2
    for visit in range(2):
        for m in r.permutation(["soft", "dry", "wet"])[:3 if visit else 2]: d = r.uniform(1.2, 2.); x.append(material(m, int(d * RATE), r)); truth.append((str(m), t, t + len(x[-1]) / RATE)); t = truth[-1][2]
        x.append(r.randn(int(.9 * RATE)) * 2e-4); t += .9
    x = np.concatenate(x); x += r.randn(x.size) * 2e-4; return bench.Session(f"artificial {seed}", "artificial", (100 + seed,), Piece(x.astype(np.float32), cut=np.zeros(x.size, bool), slow=np.full(x.size, np.nan, np.float32)), truth, None)
def prepare():
    p = os.path.join(CACHE2, "artificial.pkl")
    if not os.path.exists(p):
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as pool: pickle.dump(list(pool.map(extra.prep, [artificial(q) for q in range(5)])), open(p, "wb"))
    load(); n = len(traces()); add_ready(pickle.load(open(p, "rb"))); ks = list(range(n, n + 5)); import registry; registry.TEACH = lambda k: [j for j in ks if j != k]; return ks
def work(name):
    import time; global KS; t0 = time.time(); best = (-1, None)
    try:
        for q in draw(P[name]["space"]):
            v = np.mean([scores(traces()[k], P[name]["make"](q, k)[1])[0] for k in KS])
            if v > best[0]: best = (v, q)
            if best[0] > .93: break
        return name, best[0], time.time() - t0, ""
    except Exception as e: import traceback; return name, best[0], time.time() - t0, traceback.format_exc()[-500:]
if __name__ == "__main__":
    KS = prepare(); print("contact heard", [round(float((truth(traces()[k])[0] > 0)[traces()[k].contact_live].sum() / (truth(traces()[k])[0] > 0).sum()), 2) for k in KS]); names = [n for n in (ONLY or P) if len(sys.argv) < 2 or any(a.lower() in n.lower() for a in sys.argv[1:])]
    from concurrent.futures import ProcessPoolExecutor, as_completed; import multiprocessing as mp; res = {}
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        for j in as_completed([pool.submit(work, n) for n in names]):
            n, v, dt, err = j.result(); res[n] = (v, err)
            if v < .8 or err: print(f"{n:34s} {v:.3f} {dt:5.1f}s {err}", flush=True)
    print(len(res), "tested,", sum(v >= .8 and not e for v, e in res.values()), "passed"); q = os.path.join(CACHE2, "function_test.pkl"); old = pickle.load(open(q, "rb")) if os.path.exists(q) else {}; pickle.dump({**old, **res}, open(q, "wb"))

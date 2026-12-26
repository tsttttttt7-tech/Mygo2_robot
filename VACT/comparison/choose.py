"""The fair comparison. For every recording the settings are chosen on the sessions this recording is not
part of; for a session glued from recordings i and j, on the sessions with neither i nor j. The recordings
with a known order only and the demo get the settings that are best on all marked sessions."""
from methods import *
from tune import OUT, safe
MARKED = None
def groups():
    tt = traces(); marked = [k for k, t in enumerate(tt) if t.parts]
    return marked, [tt[k].recs for k in marked], np.array([tt[k].kind == "real" for k in marked])
def pick(m, recs, real, without):
    """the best try on the sessions that do not contain any of the recordings in `without`"""
    ok = np.array([not set(r) & set(without) for r in recs]); v = np.zeros(len(m)); n = 0
    for part in (ok & real, ok & ~real):
        if part.any(): v += m[:, part].mean(1); n += 1
    return int(np.argmax(v / n))
def held_out(a):
    """a: tries x sessions x scores -> sessions x scores, and which try was used"""
    marked, recs, real = groups(); m = a[:, :, 1]; at = np.array([pick(m, recs, real, r) for r in recs])
    return a[at, np.arange(len(recs))], at, pick(m, recs, real, ())
def vote(k, runs):
    """Vote of four: VA, ROCKET, CUSUM and Bayesian change points; numbers are matched to VA's by the time they
    share so far; ties go to VA"""
    from scipy.optimize import linear_sum_assignment
    def mix(L):
        n = len(L[0]); out = np.zeros(n, int); T_ = np.zeros((3, 9, 9))
        for t in range(n):
            v = L[0][t]
            if t % 10 == 0:
                maps = []
                for q in range(3): i, j = linear_sum_assignment(-T_[q, 1:, 1:]); maps.append(np.r_[0, [j[a] + 1 for a in range(8)]])
            if v == 0: continue
            c = np.zeros(9); c[v] = 1.01
            for q in range(3):
                l = L[q + 1][t]; T_[q, l, v] += 1; c[maps[q][l]] += l > 0
            out[t] = int(np.argmax(c))
        return out
    return mix([r[0] for r in runs]), mix([r[1] for r in runs])
FOUR = ["VA", "ROCKET", "CUSUM", "Bayesian change points"]
def final(name):
    """held-out scores of all marked sessions, order and demo, and the labels of the five recordings"""
    load(); marked, recs, real = groups(); tt = traces(); rest = [k for k, t in enumerate(tt) if not t.parts]
    if name == "Vote of four":
        D = {n: pickle.load(open(f"{OUT}/{safe(n)}.pkl", "rb")) for n in FOUR}; ch = {n: held_out(D[n]["scores"]) for n in FOUR}
        def run(k, i): return vote(k, [ALL[n][0](D[n]["tries"][ch[n][2] if i is None else ch[n][1][i]], k) for n in FOUR])
        q0, best = {}, None
    else:
        d = pickle.load(open(f"{OUT}/{safe(name)}.pkl", "rb")); s_, at, best = held_out(d["scores"]); make = ALL[name][0]; q0 = d["tries"][best]
        def run(k, i): return make(d["tries"][best if i is None else at[i]], k)
    lab = {}
    if name == "Vote of four": s_ = np.array([list(score(tt[k], *run(k, i)).values()) for i, k in enumerate(marked)])
    for i in range(5): lab[i] = run(marked[i], i)
    o, dm = [], np.nan
    for k in rest:
        e, _ = run(k, None)
        if tt[k].kind == "order": o.append(order_score(tt[k], e))
        else: dm = demo_score(tt[k], e)
    return name, dict(scores=s_, order=o, demo=dm, labels=lab, settings=q0)
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    load(); traces(); names = [n for n in ALL if n == "Vote of four" or os.path.exists(f"{OUT}/{safe(n)}.pkl")]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool: R = dict(pool.map(final, names))
    pickle.dump(R, open(os.path.join(CACHE, "final.pkl"), "wb")); real = groups()[2]
    def row(n): s_ = R[n]["scores"]; return s_[real, 1].mean(), s_[~real, 1].mean(), np.mean(R[n]["order"]), R[n]["demo"], s_[:, 2].sum() / s_[:, 3].sum(), s_[:, 4].mean()
    for n in sorted(R, key=lambda n: -np.mean(row(n)[:2])): print(f"{n:30s} real {row(n)[0]:.3f} glued {row(n)[1]:.3f} order {row(n)[2]:.2f} demo {row(n)[3]:.2f} found {row(n)[4]:.2f} false {row(n)[5]:.1f}")

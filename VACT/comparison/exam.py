"""The final exam: 120 NEW glued sessions, made after everything was decided (other dice than all before). Nothing is chosen here."""
from third import *
VACT = DESIGNS["H / H + color, look"][0]
from tune import OUT, safe
import importlib.util as _u; _s = _u.spec_from_file_location("cfg2", os.path.join(HERE, "..", "vact", "VA", "config.py")); cfg2 = _u.module_from_spec(_s); _s.loader.exec_module(cfg2)     # the settings that the app really uses
PATHX = os.path.join(CACHE, "exam.pkl"); DICE = tuple(int(a) for a in os.environ.get("DICE", "102,103,104").split(","))
APP = dict(limit=cfg2.VACT_LIMIT, votes=cfg2.VACT_VOTES, smooth=int(cfg2.VACT_SMOOTH_MS / 10), settle=int(cfg2.VACT_SETTLE_MS / 10), scale=cfg2.VACT_SCALE, new=cfg2.VACT_NEW, shortest=int(cfg2.VACT_MIN_LAYER_MS / 10), again=cfg2.VACT_AGAIN, pop=cfg2.VACT_POP, limit2=cfg2.VACT_COLOR_LIMIT, votes2=cfg2.VACT_COLOR_VOTES, new2=cfg2.VACT_LOOK_NEW, order=cfg2.VACT_ORDER)
def entries():
    from last import VACT
    R = {"VACT (settings of the app)": (VACT, APP), "VACT (32 tries)": (VACT, None)}; d = pickle.load(open(os.path.join(CACHE, "vact_tries.pkl"), "rb")); marked, recs, real = groups(); recs, real = recs[:45], real[:45]
    R["VACT (32 tries)"] = (VACT, d["tries"][pick(d["scores"][:, :, 1], recs, real, ())])
    for n in ALL:
        p = f"{OUT}/{safe(n)}.pkl"
        if n != "Vote of four" and os.path.exists(p): d = pickle.load(open(p, "rb")); R[n] = (ALL[n][0], d["tries"][pick(d["scores"][:, :, 1], recs, real, ())])
    for n in ("Haralick", "HOG", "LBP"):
        p = os.path.join(CACHE, f"evo_{n}.pkl")
        if os.path.exists(p): Q, V, j = pickle.load(open(p, "rb")); R[n + " (long search)"] = (ALL[n][0], Q[int(np.argmax(j))])
    return R
E_ = {}
def X_(): return methods.X
def _e(job):
    n, ks = job; tt = traces(); make, q = E_[n]; return n, [list(score(tt[k], *make(q, k)).values()) for k in ks]
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    if sys.argv[1:] == ["make"]:
        with ProcessPoolExecutor(4) as pool: pickle.dump(list(pool.map(prep, sum([build(d) for d in DICE], []))), open(PATHX, "wb"))
        sys.exit()
    load(); got = pickle.load(open(PATHX, "rb")); add(got); tt = traces()
    from causal import acf
    for (tr, _), s_ in zip(got, sum([build(d) for d in DICE], [])): assert s_.recs == tr.recs and len(s_.piece.signal) // HOP >= tr.n - 1; methods.ACF.append(acf(tr, s_.piece.signal))
    assert all(len(v) == len(tt) for v in X_().values()) and len(methods.ACF) == len(tt); ks = list(range(57, len(tt))); import fourth; fourth.prepare(); E_.update(entries()); print(len(ks), "sessions,", len(E_), "methods")
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        parts = [(n, ks[i::4]) for n in E_ for i in range(4)]; S = {n: np.zeros((len(ks), 5)) for n in E_}
        for (n, kk), (_, v) in zip(parts, pool.map(_e, parts)): S[n][[k - 57 for k in kk]] = v
    S["VA (as delivered)"] = np.array([list(score(tt[k], tt[k].va_end, tt[k].va_live).values()) for k in ks]); pickle.dump(dict(scores=S, recs=[tt[k].recs for k in ks]), open(os.path.join(CACHE, "exam_scores.pkl"), "wb"))
    top = "VACT (settings of the app)"; pairs = [tuple(sorted(tt[k].recs)) for k in ks]; keys = sorted(set(pairs)); r = np.random.RandomState(0); B = r.randint(len(keys), size=(4000, len(keys))); at = [np.array([i for i, p in enumerate(pairs) if p == q]) for q in keys]; print(len(keys), "pairs of recordings")
    for n in sorted(S, key=lambda n: -S[n][:, 1].mean())[:40] + [n for n in S if "VA" in n]:
        v = S[n]; out = []
        for c in (1, 0): d = S[top][:, c] - v[:, c]; su = np.array([d[a].sum() for a in at]); nn = np.array([len(a) for a in at]); bs = su[B].sum(1) / nn[B].sum(1); out.append(f"{100 * d.mean():+5.1f} [{100 * np.percentile(bs, 2.5):+.1f} {100 * np.percentile(bs, 97.5):+.1f}]")
        print(f"{n:32s} live {v[:, 1].mean():.3f} end {v[:, 0].mean():.3f} borders {v[:, 2].sum() / v[:, 3].sum():.2f} false {v[:, 4].mean():.2f} | VACT ahead live {out[0]} end {out[1]}")

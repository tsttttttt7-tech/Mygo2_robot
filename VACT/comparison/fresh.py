"""An extra exam: 40 NEW glued sessions (other dice), made after VACT was finished; settings fixed before. And: paired differences."""
from experts import *
import bench
VACT_SET = dict(limit=1.8, votes=55.79, smooth=67, scale=1.27, new=.87, shortest=59, again=6.71, pop=3.15, clip=2.87)
vact = experts(("va", "haralick"), ("lbp",))
def build(seed):
    src = open(bench.__file__).read().replace("RandomState(2024)", f"RandomState({seed})"); ns = {"__file__": bench.__file__, "__name__": "again"}; exec(compile(src, "bench_again", "exec"), ns); return [bench.Session(*s_) for s_ in ns["build_sessions"]() if s_.kind == "glued"]
def prep(s_):
    import features; tr = make_trace(s_); return tr, features.compute((0, tr, s_.piece.signal))[1]
def add(got):
    load(); X, T = methods.X, methods.T; tt = traces()
    for tr, fe in got:
        tt.append(tr); X["va"].append(tr.G @ VA_DIRECTIONS); X["picture"].append(ft.picture(tr))
        for n in fe: X[n].append((fe[n] - T[n]["mu"]) @ T[n]["to"])
        p, q = X["va"][-1], X["rocket"][-1]; X["both"].append(np.hstack([np.r_[np.repeat(p[:1], 8, 0), p[:-8]], .8 * q]))
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    from tune import OUT, safe
    with ProcessPoolExecutor(4) as pool: got = list(pool.map(prep, build(int(sys.argv[1]) if len(sys.argv) > 1 else 7)))
    add(got); tt = traces(); marked, recs, real = groups(); marked = marked[:45]; R = {}
    for n in ("VACT", "VA (as delivered)", "VA", "Haralick", "Gabor filters", "LBP", "HOG", "ROCKET", "Recurrence (RQA)", "Only the pops", "CUSUM"):
        if n == "VACT": run = lambda k: vact[0](VACT_SET, k)
        elif "deliv" in n: run = lambda k: (tt[k].va_end, tt[k].va_live)
        else:
            d = pickle.load(open(f"{OUT}/{safe(n)}.pkl", "rb")); m = d["scores"][:, :, 1]; q = d["tries"][pick(m, recs[:45], real[:45], ())]; run = lambda k: ALL[n][0](q, k)
        R[n] = np.array([list(score(tt[k], *run(k)).values()) for k in range(57, 57 + len(got))]); v = R[n]
        d = R["VACT"][:, 1] - v[:, 1]; r = np.random.RandomState(0); pairs = np.array([tt[k].recs for k in range(57, 57 + len(got))]); keys = sorted({tuple(p) for p in pairs}); by = [d[(pairs == k).all(1)] for k in keys]; bs = [np.mean(np.concatenate([by[i] for i in r.randint(len(by), size=len(by))])) for _ in range(4000)]
        print(f"{n:20s} live {v[:, 1].mean():.3f} end {v[:, 0].mean():.3f} borders {v[:, 2].sum() / v[:, 3].sum():.2f} false {v[:, 4].mean():.2f}  VACT better by {100 * d.mean():+.1f} points, 95 % range {100 * np.percentile(bs, 2.5):+.1f} .. {100 * np.percentile(bs, 97.5):+.1f}")

"""VACT under the same rules as everybody else: 32 tries by chance, settings chosen without the recording."""
from last import *
SP = DESIGNS["H / H + color, look"][1]
import choose
def _f(job):
    p, tries = job; tt = traces(); marked = [k for k, t in enumerate(tt) if t.parts][:45]; return p, np.array([[list(score(tt[k], *VACT(q, k)).values()) for k in marked] for q in draw(SP, tries)[p::4]])
def _g(job):
    q, k = job; return VACT(q, k)
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    load(); prepare(); N = 32
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool:
        a = np.zeros((N, 45, 5))
        for p, r in pool.map(_f, [(p, N) for p in range(4)]): a[p::4] = r
        s_, at, best = choose.held_out(a); D = draw(SP, N); tt = traces(); rest = [k for k, t in enumerate(tt) if not t.parts]; marked = [k for k, t in enumerate(tt) if t.parts]
        lab = dict(enumerate(pool.map(_g, [(D[at[i]], marked[i]) for i in range(5)]))); o = list(pool.map(_g, [(D[best], k) for k in rest]))
    od = [order_score(tt[k], r[0]) for k, r in zip(rest, o) if tt[k].kind == "order"]; dm = [demo_score(tt[k], r[0]) for k, r in zip(rest, o) if tt[k].kind != "order"][0]
    R = pickle.load(open(os.path.join(CACHE, "final.pkl"), "rb")); R["VACT"] = dict(scores=s_, order=od, demo=dm, labels=lab, settings=D[best]); pickle.dump(R, open(os.path.join(CACHE, "final.pkl"), "wb")); pickle.dump(dict(scores=a, tries=D), open(os.path.join(CACHE, "vact_tries.pkl"), "wb"))
    print("VACT held out: live real %.3f glued %.3f | end %.3f %.3f | order %.2f demo %.2f | found %d of %d false %.2f" % (s_[:5, 1].mean(), s_[5:, 1].mean(), s_[:5, 0].mean(), s_[5:, 0].mean(), np.mean(od), dm, s_[:, 2].sum(), s_[:, 3].sum(), s_[:, 4].mean())); print(D[best], len(set(at)))

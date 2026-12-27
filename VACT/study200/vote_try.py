"""Which methods should vote? Greedy choice, always without the judged recording.
 old rule: members and settings for a judged recording only from the OTHER OLD recordings (new ones: from all 5 old ones)
 all-but-one rule: from all other recordings, old and new"""
from blind import *; import registry2; from vote import vote, table, right; import itertools, time
NEW_ = start(os.path.join(CACHE2, "new.pkl")); OLD = [k for k, t in enumerate(traces()[:57]) if t.parts]; KS_ = OLD + NEW_; tt = traces()
L = pickle.load(open(os.path.join(CACHE2, "live_all.pkl"), "rb")); names = sorted(L); recs = [tuple(tt[k].recs) for k in KS_]; group = np.array([0 if tt[k].kind == "real" else 2 if k in NEW_ else 1 for k in KS_])
Y = []
for k in KS_: y, nm = truth(tt[k]); Y.append((y, len(nm)))
def quick(y, K, lab): return right(y, K, lab)
S1 = np.array([[quick(*Y[i], L[n][k].astype(np.int64)) for i, k in enumerate(KS_)] for n in names])
def mean3(s, ok, use=(0, 1)): return np.mean([s[..., ok & (group == g)].mean(-1) for g in use if (ok & (group == g)).any()], 0)
STACK = [np.stack([L[n][k] for n in names], 1).astype(np.int64) for k in KS_]
def run(i, members, q, w=None): m = list(members); return vote(np.ascontiguousarray(STACK[i][:, m]), np.full(len(m), 1 / len(m)) if w is None else w, q[0], q[1], q[2])
def value(members, q, idx): return np.array([quick(*Y[i], run(i, members, q)) for i in idx])
def greedy(ok, use, depth, q, first=40):
    """-> members, one after the other. All on the recordings `ok`"""
    s = mean3(S1, ok, use); pool = np.argsort(-s)[:first]; idx = np.flatnonzero(ok & np.isin(group, use)); full = np.zeros(len(KS_)); mem = [int(pool[0])]; best = s[pool[0]]; path = [(tuple(mem), best)]
    for _ in range(depth - 1):
        c = []
        for a in pool:
            if a in mem: c.append(-1); continue
            full[idx] = value(mem + [int(a)], q, idx); c.append(float(mean3(full, ok, use)))
        mem.append(int(pool[int(np.argmax(c))])); path.append((tuple(mem), max(c)))
    return path
QS = [(.5, 0., 3), (.4, .1, 3)]
def fold(job):
    without, use, depth, kind = job; ok = np.array([not set(r) & set(without) for r in recs]); best = (-1,)
    if kind == "old": ok &= group < 2
    for q in QS:
        for mem, v in greedy(ok, use, depth, q):
            if len(mem) % 2 and v > best[0]: best = (v, mem, q)
    return job, best
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor; import multiprocessing as mp; depth = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    print("single methods, old rule (old, new):"); A = .5 * S1[:, group == 0].mean(1) + .5 * S1[:, group == 1].mean(1); B = S1[:, group == 2].mean(1)
    for j in np.argsort(-(A + B))[:8]: print(f"  {names[j]:34s} {A[j]:.3f} {B[j]:.3f}")
    F = sorted(set(recs)); jobs = [(r, (0, 1), depth, "old") for r in F if r[0] < 1000] + [((), (0, 1), depth, "old")] + [(r, (0, 1, 2), depth, "all") for r in F]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as pool: R1 = dict(pool.map(fold, jobs))
    for kind, use in (("old", (0, 1)), ("all", (0, 1, 2))):
        s = np.zeros(len(KS_))
        for i, r in enumerate(recs): b = R1[((() if kind == "old" and r[0] >= 1000 else r), use, depth, kind)]; s[i] = quick(*Y[i], run(i, b[1], b[2]))
        a = [s[group == g].mean() for g in range(3)]; print(f"VOTE, {kind}: old real {a[0]:.3f} glued {a[1]:.3f} new {a[2]:.3f} | score {((a[0] + a[1]) / 2 + a[2]) / 2:.3f}", np.round(s[group != 1], 2))
    for j, b in R1.items():
        if len(j[0]) < 2: print(j[0], j[3], round(b[0], 3), b[2], [names[m] for m in b[1]])
    pickle.dump(R1, open(os.path.join(CACHE2, "vote_try.pkl"), "wb"))

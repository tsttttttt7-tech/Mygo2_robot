"""How good can ANY method be on these recordings? Cheating helpers: hindsight (whole recording), known number of layers, own contact = perfect."""
from blind import *
KS = start(os.path.join(CACHE2, "new.pkl")); tt = traces(); R_ = list(range(5)) + KS
def seg(X, w, K, least=20):
    """best split into K pieces with hindsight (dynamic programming, squared distance)"""
    n = len(X); W = np.r_[0, np.cumsum(w)]; S = np.vstack([np.zeros(X.shape[1]), np.cumsum(X * w[:, None], 0)]); Q = np.r_[0, np.cumsum((X ** 2).sum(1) * w)]
    step = 5; g = np.arange(0, n + 1, step); g[-1] = n if g[-1] != n else g[-1]; m = len(g); C = np.full((m, m), np.inf)
    for i in range(m):
        j = np.arange(i + least // step, m)
        if len(j): ww = W[g[j]] - W[g[i]] + 1e-9; d = S[g[j]] - S[g[i]]; C[i, j] = Q[g[j]] - Q[g[i]] - (d * d).sum(1) / ww
    D = C[0].copy(); B = []
    for _ in range(K - 1): Z = D[:, None] + C; b = Z.argmin(0); B.append(b); D = Z[b, np.arange(m)]
    e = m - 1; cut = []
    for b in B[::-1]: e = b[e]; cut.append(g[e])
    return sorted(cut)
sets_ = {n: M.X[n] for n in M.X if n not in ("both", "picture")}; import features
table = {}
for n, X in sets_.items():
    v = []
    for k in R_:
        t = tt[k]; T_ = t.heard.times[:t.n]; a, b = t.parts[0][1], t.parts[-1][2]; at = np.flatnonzero((T_ >= a) & (T_ < b)); lab = np.zeros(t.n, int); c = seg(X[k][at], np.maximum(t.w[at], .02), len(t.parts)); lab[at] = 1 + np.searchsorted(c, np.arange(len(at)), side="right"); v.append(scores(t, lab)[0])
    table[n] = v
o = sorted(table, key=lambda n: -np.mean(table[n])); print("hindsight split, number of layers KNOWN, contact perfect: old 5 | new 8 | all"); [print(f"{n:12s} {np.mean(table[n][:5]):.3f} {np.mean(table[n][5:]):.3f} {np.mean(table[n]):.3f}", np.round(table[n], 2)) for n in o[:14]]
A = np.array([table[n] for n in table]); print("best of all %d descriptions, chosen separately for EVERY recording with the answer (maximum cheating): old %.3f new %.3f" % (len(A), A.max(0)[:5].mean(), A.max(0)[5:].mean()), A.max(0).round(2))
for d in (.1, .2, .3, .5, .75, 1., 1.5):                          # perfect method that needs d seconds of the new layer before it knows
    v = []
    for k in R_:
        t = tt[k]; y, names = truth(t); T_ = t.heard.times[:t.n]; lab = y.copy(); ids = {m: i + 1 for i, m in enumerate(names)}
        for i, (m, a, b) in enumerate(t.parts):
            if i: lab[(T_ >= a) & (T_ < a + d)] = ids[t.parts[i - 1][0]]
        v.append(scores(t, lab)[0])
    print(f"perfect, but every border noticed {d:.2f} s late (+0.12 s): old {np.mean(v[:5]):.3f} new {np.mean(v[5:]):.3f}")
print("loudness (how much is heard, 0-1) in the second before / after each marked border:")
for k in R_:
    t = tt[k]; T_ = t.heard.times[:t.n]
    for (m, a, b), (m2, a2, b2) in zip(t.parts, t.parts[1:]):
        q = lambda x, y_: t.w[(T_ >= x) & (T_ < y_)]; f = next((x for x in np.arange(a2, b2, .05) if q(x, x + .2).mean() > .25), np.nan); print(f"  {t.name[:34]:34s} {m}>{m2}: before {q(a2 - 1, a2).mean():.2f}, after {q(a2, a2 + 1).mean():.2f}; first clear sound {f - a2:.2f} s after the mark")

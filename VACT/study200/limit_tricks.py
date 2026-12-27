"""How 95 % and more can be produced on the same recordings, without a better method."""
from blind import *
KS = start(os.path.join(CACHE2, "new.pkl")); tt = traces(); res = pickle.load(open(os.path.join(CACHE2, "new_results.pkl"), "rb")); R_ = list(range(5)) + KS
def per(v): return "old 5: %.1f %%, new 8: %.1f %%" % (100 * np.mean(v[:5]), 100 * np.mean(v[5:]))
v = []                                                    # 1 the true label is told right after every answer; "the same as just now" needs no sound at all
for k in R_: y, _ = truth(tt[k]); z = y[y > 0]; v.append((z[1:] == z[:-1]).mean())
print("1 'same as the last true label' (does not listen at all):", per(v))
from sklearn.ensemble import RandomForestClassifier      # 2 random frames for learning and testing: neighbors of the test frame were learned
v, u, h = [], [], []
for k in R_:
    y, _ = truth(tt[k]); X = np.c_[M.X["haralick"][k], M.X["bands"][k]][:tt[k].n]; ok = y > 0; X, z = X[ok], y[ok]; r = np.random.RandomState(0); p = r.permutation(len(z)); c = int(.8 * len(z)); m = RandomForestClassifier(100, random_state=0, n_jobs=1).fit(X[p[:c]], z[p[:c]]); v.append((m.predict(X[p[c:]]) == z[p[c:]]).mean())
print("2 classifier, random 80/20 split of the frames of one recording:", per(v))
A = [(np.c_[M.X["haralick"][k], M.X["bands"][k]][:tt[k].n], np.array([""] + truth(tt[k])[1])[truth(tt[k])[0]]) for k in KS]; X = np.vstack([a[b != ""] for a, b in A]); z = np.concatenate([b[b != ""] for a, b in A]); g = np.concatenate([[i] * (b != "").sum() for i, (a, b) in enumerate(A)]); p = np.random.RandomState(0).permutation(len(z)); c = int(.8 * len(z)); m = RandomForestClassifier(100, random_state=0).fit(X[p[:c]], z[p[:c]]); print("  the same with all 8 new recordings mixed: %.1f %%" % (100 * (m.predict(X[p[c:]]) == z[p[c:]]).mean()))
print("  the same classifier, honest (tested on a recording it never heard): %.1f %%" % (100 * np.mean([(RandomForestClassifier(100, random_state=0).fit(X[g != i], z[g != i]).predict(X[g == i]) == z[g == i]).mean() for i in range(8)])))
def collar(t, lab, c):
    y, names = truth(t); T_ = t.heard.times[:t.n]
    for m, a, b in t.parts: y[(np.abs(T_ - a) < c) | (np.abs(T_ - b) < c)] = 0
    K = len(names); lab = np.asarray(lab, int)[:t.n]; from scipy.optimize import linear_sum_assignment; P_ = np.array([np.bincount(np.maximum(lab[y == m + 1], 0), minlength=12)[1:12] / max((y == m + 1).sum(), 1) for m in range(K) if (y == m + 1).any()]); i, j = linear_sum_assignment(-P_); return P_[i, j].mean()
for n in ("VACT 1 (without help)", "VACT 2 (taught, tests itself)"): print("3 %-32s frames near a border do not count: " % n + ", ".join(f"{c:.2f} s: {100 * np.mean([collar(tt[k], res[n][i][1], c) for i, k in enumerate(KS)]):.1f} %" for c in (.1, .25, .5, 1.)))

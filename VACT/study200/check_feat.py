"""Descriptions: do the 7 numbers tell the three artificial materials apart? (nearest neighbours, the judged session is not among the examples)"""
from check_all import *
from sklearn.neighbors import KNeighborsClassifier as N
KS = prepare(); tt = traces(); g = lambda n, k: _soft(np.ascontiguousarray(M.X[n][k], float), tt[k].w, tt[k].visit, math.exp(-1 / 30)); import registry; _soft = registry._soft; mats = ["dry", "soft", "wet"]; out = {}
for n in [a for a in M.X if a not in ("both", "picture")]:
    ac = []
    for h in KS:
        L_ = lambda k: (lambda y, nm: (np.array([-1] + [mats.index(m) for m in nm])[y], tt[k].w > .05))(*truth(tt[k])); A = np.vstack([g(n, k)[(L_(k)[0] >= 0) & L_(k)[1]] for k in KS if k != h]); b = np.concatenate([L_(k)[0][(L_(k)[0] >= 0) & L_(k)[1]] for k in KS if k != h]); u = (L_(h)[0] >= 0) & L_(h)[1]; ac.append((N(15).fit(A, b).predict(g(n, h)[u]) == L_(h)[0][u]).mean())
    out[n] = np.mean(ac)
print({a: round(float(b), 2) for a, b in sorted(out.items(), key=lambda q: q[1])})

"""Online voting of several methods (DOVER, Stolcke & Yoshioka 2019; evidence accumulation, Fred & Jain 2005).
Each method has its own numbers for the tissues. For every method the vote remembers how often its number i was shown together with the common number c.
Now: how much do the methods, with the numbers they show now, belong to each common tissue? Too little for all of them = a new tissue."""
import numpy as np, numba as nb
@nb.njit(cache=True)
def vote(L, w, theta, stay, hold, most=8):
    """L: frames x methods, numbers shown live (0 = no contact). w: weight of each method (sum 1). -> common numbers, live"""
    n, m = L.shape; out = np.zeros(n, nb.int64); C = np.zeros((m, 64, most + 1)); N = np.zeros((m, most + 1)); X = np.zeros((m, most + 1)); k = 0; now = 0; other = -1; votes = 0
    for t in range(n):
        if L[t].max() == 0: now = 0; other = -1; votes = 0; continue
        a = np.zeros(most + 2)
        for c in range(1, k + 1):
            for j in range(m):
                l = min(L[t, j], 63)
                if N[j, c] > 0 and l > 0: a[c] += w[j] * min(1., C[j, l, c] / max(1e-9, X[j, c]))
            if c == now: a[c] += stay
        best = int(a[1:k + 1].argmax()) + 1 if k else 0
        want = best if k and a[best] >= theta else (k + 1 if k < most else best)
        if now == 0: 
            now = want; k = max(k, now); other = -1; votes = 0
        elif want == now: other = -1; votes = 0
        else:
            if want != other: other = want; votes = 0
            votes += 1
            if votes >= hold: now = want; k = max(k, now); other = -1; votes = 0
        out[t] = now
        for j in range(m):
            l = min(L[t, j], 63)
            if l > 0: C[j, l, now] += 1.; N[j, now] += 1.; X[j, now] = max(X[j, now], C[j, l, now])
    return out
@nb.njit(cache=True)
def table(y, lab, K):
    T_ = np.zeros((K, 72))
    for t in range(len(y)):
        if y[t] > 0: T_[y[t] - 1, min(max(lab[t], 0), 71)] += 1
    return T_
@nb.njit(cache=True)
def right(y, K, lab):
    """the main score (every layer counts the same, numbers matched one to one), all matchings tried"""
    T_ = table(y, lab, K); C = 12; best = np.full(1 << C, -1.); best[0] = 0.; rows = 0
    for m in range(K):
        n = T_[m].sum()
        if n == 0: continue
        rows += 1; new = best.copy()                       # a material may stay without a number
        for s in range(1 << C):
            if best[s] < 0: continue
            for c in range(C):
                if not s >> c & 1:
                    v = best[s] + T_[m, c + 1] / n
                    if v > new[s | 1 << c]: new[s | 1 << c] = v
        best = new
    return best.max() / rows
if __name__ == "__main__":                       # three methods that number differently, one of them blind, one with a false border
    y = np.r_[np.zeros(50), np.ones(200), np.full(200, 2), np.ones(150), np.zeros(30)].astype(int); A = y.copy(); B = np.where(y > 0, y % 2 + 1, 0); D = (y > 0) * 1; E = A.copy(); E[120:180] = 3; L = np.c_[A, B, E, D]; v = vote(L, np.full(4, .25), .5, .0, 5); print("right:", (np.array([0, 1, 2])[y] == v).mean())
    for cut in (100, 260, 400): assert (vote(L[:cut], np.full(4, .25), .5, .0, 5) == v[:cut]).all()
    print("never looks ahead")

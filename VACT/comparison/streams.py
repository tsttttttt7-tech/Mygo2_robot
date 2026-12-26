"""Methods that judge every moment on its own: stream clustering, hidden Markov models, networks.

Each has learn(y, w, pop) -> number of the cluster this moment belongs to. y: average sound of about the last
SMOOTH frames, every direction weighted by how much it tells about tissues. `Frames` makes labels out of it:
the shown tissue changes when another cluster has been ahead for HOLD frames, back to where that began."""
import numpy as np, math, numba as nb
from bench import cfg
LEAST, MATCH, MOST = 25, 10, 8

class Frames:
    def __init__(self, algo, noise, between, smooth, hold, raw=False):
        self.algo, self.keep, self.hold, self.raw = algo, math.exp(-1 / smooth), int(hold), raw
        self.see = np.sqrt(between / (1 + between)); self.reset()
    def reset(self): self.labels = np.zeros(4096, np.int8); self.names = {}
    def _name(self, c):
        if c not in self.names:
            if len(self.names) >= MOST: return self.shown or MOST
            self.names[c] = len(self.names) + 1
        return self.names[c]
    def _put(self, a, b, v):
        while b > self.labels.size: self.labels = np.r_[self.labels, np.zeros_like(self.labels)]
        self.labels[a:b] = v
    def begin(self, first):
        self.first = first; self.s, self.v = 0., 0.; self.shown, self.other, self.votes, self.since = 0, None, 0, first
        if hasattr(self.algo, "begin"): self.algo.begin()
    def step(self, q, x=None, w=0., pop=0.):
        if x is not None and w >= .05:
            self.s, self.v = self.s * self.keep + w * x, self.v * self.keep + w
            c = self.algo.learn(x, w, pop) if self.raw else self.algo.learn(self.s / self.v * self.see, w, pop)
            if c is not None:
                if not self.shown: self.shown, self.now = self._name(c), c
                elif c == self.now: self.votes = max(0, self.votes - 2)
                else:
                    if c != self.other: self.other, self.votes, self.since = c, 0, q
                    self.votes += 1
                    if self.votes >= self.hold:
                        self.shown, self.now, self.votes = self._name(c), c, 0; self._put(max(self.since, self.first), q, self.shown)
        self._put(q, q + 1, max(self.shown, 1))
    def show_until(self, end): self._put(end - 1, end, max(self.shown, 1))
    def end(self, last, t):
        if last - self.first < LEAST: self._put(self.first, max(last, self.first), self.shown if last - self.first >= MATCH and self.shown else 0)
        self._put(max(last, self.first), t + 1, 0)

def d2(a, B): return ((B - a) ** 2).sum(-1)

@nb.njit(cache=True)
def _km(P, W, k, rounds):
    n, d = P.shape; C = np.zeros((k, d)); C[0] = P[np.argmax(W)]; D = np.full(n, 1e300); a = np.zeros(n, nb.int64)
    for c in range(k):
        if c: C[c] = P[np.argmax(W * D)]
        for i in range(n): D[i] = min(D[i], ((P[i] - C[c]) ** 2).sum())
    for r in range(rounds + 1):
        for i in range(n):
            best = 1e300
            for c in range(k):
                q = 0.
                for j in range(d): q += (P[i, j] - C[c, j]) ** 2
                if q < best: best = q; a[i] = c
            D[i] = best
        if r == rounds: break
        S, N = np.zeros((k, d)), np.zeros(k)
        for i in range(n): S[a[i]] += W[i] * P[i]; N[a[i]] += W[i]
        for c in range(k):
            if N[c] > 0: C[c] = S[c] / N[c]
    return a, C, (W * D).sum() / W.sum()
@nb.njit(cache=True)
def _spread(C, W, G):
    t = 0.
    for i in range(C.shape[0]):
        b = 1e300
        for g in range(G.shape[0]):
            q = 0.
            for j in range(C.shape[1]): q += (C[i, j] - G[g, j]) ** 2
            b = min(b, q)
        t += W[i] * b
    return t / W.sum()
def kmeans(P, W, k, rounds=8): return _km(np.ascontiguousarray(P), np.ascontiguousarray(W, float), k, rounds)
def choose_k(P, W, price, most=6):
    """as many groups as pay for themselves"""
    best = None
    for k in range(1, min(most, len(P)) + 1):
        a, C, j = kmeans(P, W, k); s = j + price * k
        if best is None or s < best[0]: best = (s, a, C)
    return best[1], best[2]
def dbscan(P, W, eps, need):
    D = ((P[:, None] - P[None]) ** 2).sum(-1) <= eps * eps; core = (D @ W) >= need; lab = np.full(len(P), -1); n = 0
    for i in np.flatnonzero(core):
        if lab[i] >= 0: continue
        todo = [i]; lab[i] = n
        while todo:
            q = todo.pop()
            for j in np.flatnonzero(D[q] & (lab < 0)):
                lab[j] = n
                if core[j]: todo.append(j)
        n += 1
    return lab
def components(n, edges):
    up = list(range(n))
    def root(i):
        while up[i] != i: up[i] = up[up[i]]; i = up[i]
        return i
    for a, b in edges: up[root(a)] = root(b)
    return np.array([root(i) for i in range(n)], int)

class Micro:
    """Small clusters online; every EVERY moments they are joined to big ones, which keep their number"""
    every, eager = 25, True                   # eager: a new small cluster is judged at once
    def __init__(self, p): self.p = p; self.C, self.W, self.A = np.zeros((0, 7)), np.zeros(0), np.zeros(0, int); self.t = 0; self.fresh = 0
    def add(self, y, w=1.):
        self.C = np.vstack([self.C, y]) if len(self.C) else y[None].copy(); self.W = np.r_[self.W, w]; self.A = np.r_[self.A, -1]; return len(self.W) - 1
    def drop(self, keep): self.C, self.W, self.A = self.C[keep], self.W[keep], self.A[keep]
    def learn(self, y, w, pop):
        self.t += 1; i = self.micro(y, w)
        if self.t % self.every == 0 or self.t in (5, 12) or (self.eager and 0 <= i < len(self.A) and self.A[i] < 0 and self.t > 12):
            keep = self.big(); lab = np.asarray(keep); new = np.full(len(lab), -1)
            size = {g: self.W[lab == g].sum() for g in set(lab.tolist()) if g >= 0}; used = set()
            for g in sorted(size, key=lambda q: -size[q]):
                old = self.A[lab == g]; ww = self.W[lab == g]; best = -1
                for o in sorted(set(old[old >= 0].tolist()), key=lambda o: -ww[old == o].sum()):
                    if o not in used: best = o; break
                if best < 0: best = self.fresh; self.fresh += 1
                used.add(best); new[lab == g] = best
            self.A = new
        if not len(self.A): return None
        a = self.A[i] if 0 <= i < len(self.A) else -1
        if a < 0:
            ok = self.A >= 0
            if not ok.any(): return None
            a = self.A[ok][d2(y, self.C[ok]).argmin()]
        return int(a)

# ---- the old list ------------------------------------------------------------------------------
class KMeans:
    """online k-means with a rule for new clusters. p = radius"""
    def __init__(self, p): self.p = p; self.C, self.n = [], []
    def learn(self, y, w, pop):
        if self.C:
            D = d2(y, np.array(self.C)); i = int(D.argmin())
            if D[i] < self.p[0] ** 2 or len(self.C) >= MOST: self.n[i] += w; self.C[i] = self.C[i] + max(w / self.n[i], .005) * (y - self.C[i]); return i
        self.C.append(y.copy()); self.n.append(w); return len(self.C) - 1
class Gaussian:
    """Gaussian mixture, online EM; a moment that fits nowhere starts a new one. p = radius, memory"""
    def __init__(self, p): self.p = p; self.m, self.v, self.c = np.zeros((0, 7)), np.zeros((0, 7)), np.zeros(0)
    def learn(self, y, w, pop):
        if len(self.c):
            z = (y - self.m) ** 2 / self.v; l = np.log(self.c / self.c.sum()) - .5 * (z + np.log(self.v)).sum(1); i = int(l.argmax())
            if z.sum(1).min() < self.p[0] ** 2 * 3 or len(self.c) >= MOST:
                r = np.exp(l - l.max()); r /= r.sum(); self.c = self.c * (1 - 1 / self.p[1]) + r; q = (r / self.c)[:, None]; g = y - self.m
                self.m = self.m + q * g; self.v = np.clip(self.v + q * (g * g - self.v), .15, 9); return i
        self.m, self.v, self.c = np.vstack([self.m, y]), np.vstack([self.v, np.full(7, .7)]), np.r_[self.c, 1.]; return len(self.c) - 1
class Dirichlet:
    """Dirichlet mixture: a known tissue counts by how often it was met, a new one by alpha. p = log alpha, evidence"""
    def __init__(self, p): self.p = p; self.m, self.n = np.zeros((0, 7)), np.zeros(0); self.c, self.t = np.zeros(7), 0
    def learn(self, y, w, pop):
        self.t += 1; self.c = self.c + (y - self.c) / self.t; k = len(self.n)
        v = .5 / self.p[1] * (1 + 1 / np.maximum(self.n, 1)); s = np.log(self.n + 1e-9) - 3.5 * np.log(v) - .5 * d2(y, self.m) / v if k else np.zeros(0)
        v0 = .5 / self.p[1] + 2.; new = self.p[0] - 3.5 * math.log(v0) - .5 * d2(y, self.c) / v0
        if k == 0 or (new > s.max() and k < MOST): self.m, self.n = np.vstack([self.m, y]), np.r_[self.n, 1.]; return k
        i = int(s.argmax()); self.n[i] += w; self.m[i] += max(w / self.n[i], .005) * (y - self.m[i]); return i
class DenStream(Micro):
    """p = eps, mu, fading"""
    def micro(self, y, w):
        self.W = self.W * self.p[2]; out = -1
        if len(self.W):
            i = int(d2(y, self.C).argmin())
            if d2(y, self.C[i]) < (self.p[0] * .5) ** 2: self.W[i] += w; self.C[i] += w / self.W[i] * (y - self.C[i]); out = i
        if out < 0: out = self.add(y, w)
        if self.t % 50 == 0:
            k = (self.W > .3) | (np.arange(len(self.W)) == out); out = int(k[:out].sum()); self.drop(k)
        return out
    def big(self): return dbscan(self.C, self.W, self.p[0], self.p[1])
class DbStream(Micro):
    """clusters that share density are joined. p = radius, share, fading"""
    def __init__(self, p): super().__init__(p); self.S = np.zeros((0, 0))
    def add(self, y, w=1.):
        n = len(self.W); S = np.zeros((n + 1, n + 1)); S[:n, :n] = self.S; self.S = S; return super().add(y, w)
    def micro(self, y, w):
        self.W = self.W * self.p[2]; self.S = self.S * self.p[2]
        near = np.flatnonzero(d2(y, self.C) < self.p[0] ** 2) if len(self.W) else []
        if len(near) == 0: return self.add(y, w)
        for i in near: self.W[i] += w; self.C[i] += .1 * math.exp(-4.5 * d2(y, self.C[i]) / self.p[0] ** 2) * (y - self.C[i])
        for i in near: self.S[i, near] += w
        return int(near[d2(y, self.C[near]).argmin()])
    def big(self):
        n = len(self.W); con = self.S / ((self.W[:, None] + self.W[None]) / 2 + 1e-9); e = np.argwhere(np.triu(con > self.p[1], 1)); lab = components(n, e); lab[self.W < 2] = -1; return lab
class Birch(Micro):
    """a tree of cluster summaries (here one level), then joining. p = radius, distance of big clusters"""
    def __init__(self, p): super().__init__(p); self.Q = np.zeros(0)
    def micro(self, y, w):
        if len(self.W):
            i = int(d2(y, self.C).argmin()); n = self.W[i] + w; c = self.C[i] + w / n * (y - self.C[i]); q = self.Q[i] + w * (y @ y); r2 = q / n - c @ c
            if r2 < (self.p[0] * .5) ** 2: self.W[i], self.C[i], self.Q[i] = n, c, q; return i
        self.Q = np.r_[self.Q, w * (y @ y)]; return self.add(y, w)
    def big(self):
        lab = np.arange(len(self.W)); C, W = self.C.copy(), self.W.copy(); alive = list(range(len(W)))
        while len(alive) > 1:
            D = ((C[alive][:, None] - C[alive][None]) ** 2).sum(-1); np.fill_diagonal(D, 1e9); i, j = np.unravel_index(D.argmin(), D.shape)
            if D[i, j] > self.p[1] ** 2: break
            a, b = alive[i], alive[j]; C[a] = (C[a] * W[a] + C[b] * W[b]) / (W[a] + W[b]); W[a] += W[b]; lab[lab == b] = a; alive.remove(b)
        return lab
class EdmStream(DenStream):
    """density peaks: a cell belongs to the nearest denser one, unless that is too far. p = radius, distance, fading"""
    def big(self):
        o = np.argsort(-self.W); lab = np.full(len(o), -1); n = 0
        for k, i in enumerate(o):
            if k:
                q = o[:k]; j = q[d2(self.C[i], self.C[q]).argmin()]
                if d2(self.C[i], self.C[j]) < self.p[1] ** 2: lab[i] = lab[j]; continue
            lab[i] = n; n += 1
        return lab
class PcStream:
    """contexts with their own main directions; many strange moments in a row = a new context. p = radius, how many"""
    def __init__(self, p): self.p = p; self.M = []; self.buf = []; self.now = None
    def _fit(self, P): m = P.mean(0); return [m, np.cov(P.T) + .4 * np.eye(P.shape[1]), len(P)]
    def learn(self, y, w, pop):
        if not self.M:
            self.buf.append(y)
            if len(self.buf) >= 12: self.M.append(self._fit(np.array(self.buf))); self.buf = []; self.now = 0
            return 0
        z = [math.sqrt((y - m) @ np.linalg.solve(C, y - m) / 7) for m, C, n in self.M]; i = int(np.argmin(z))
        if z[i] < self.p[0] or len(self.M) >= MOST:
            self.buf = []; m, C, n = self.M[i]; r = max(1 / (n + 1), .01); g = y - m; self.M[i] = [m + r * g, (1 - r) * C + r * (np.outer(g, g) + .4 * np.eye(7)), n + 1]; self.now = i
        else:
            self.buf.append(y)
            if len(self.buf) >= self.p[1]: self.M.append(self._fit(np.array(self.buf))); self.buf = []; self.now = len(self.M) - 1
        return self.now
class Art:
    """Fuzzy ART: a moment joins a category only if it is alike enough (vigilance). p = vigilance, learning"""
    def __init__(self, p): self.p = p; self.T = np.zeros((0, 14))
    def learn(self, y, w, pop):
        a = 1 / (1 + np.exp(-y / 1.5)); I = np.r_[a, 1 - a]
        if len(self.T):
            m = np.minimum(I, self.T).sum(1); 
            for i in np.argsort(-m / (.01 + self.T.sum(1))):
                if m[i] / I.sum() >= self.p[0] or len(self.T) >= MOST: self.T[i] += self.p[1] * (np.minimum(I, self.T[i]) - self.T[i]); return int(i)
        self.T = np.vstack([self.T, I]); return len(self.T) - 1
class Net(Micro):
    """networks that grow. p = radius, longest age of an edge, how a node is added"""
    def __init__(self, p, kind): super().__init__(p); self.kind = kind; self.E = {}; self.err = np.zeros(0); self.hab = np.zeros(0)
    def add(self, y, w=1.): self.err, self.hab = np.r_[self.err, 0.], np.r_[self.hab, 1.]; return super().add(y, w)
    def micro(self, y, w):
        n = len(self.W)
        if n < 2: return self.add(y, w)
        D = d2(y, self.C); a, b = (int(q) for q in np.argsort(D)[:2]); near = lambda i: [q for e in self.E for q in e if i in e and q != i]
        if self.kind == "gwr" and D[a] > self.p[0] ** 2 and self.hab[a] < .5: c = self.add((y + self.C[a]) / 2, w); self.E[(a, c)] = 0; return c
        if self.kind == "soinn":
            def lim(i):
                q = near(i); return max(d2(self.C[i], self.C[q])) if q else min(d2(self.C[i], np.delete(self.C, i, 0)).min(), self.p[0] ** 2 * 4)
            if D[a] > max(lim(a), .2 * self.p[0] ** 2) or D[b] > max(lim(b), .2 * self.p[0] ** 2): return self.add(y, w)
        self.E[(min(a, b), max(a, b))] = 0
        for e in list(self.E):
            if a in e:
                self.E[e] += 1
                if self.E[e] > self.p[1]: del self.E[e]
        self.err[a] += D[a]; self.W[a] += w; self.hab[a] *= .95; r = max(.05, 1 / self.W[a]) if self.kind == "soinn" else .08
        self.C[a] += r * (y - self.C[a])
        for q in near(a): self.C[q] += .006 * (y - self.C[q])
        if self.kind == "gng" and self.t % 25 == 0 and n < 40:
            i = int(self.err.argmax()); q = near(i)
            if q and self.err[i] / 25 > .05 * self.p[0] ** 2:
                j = max(q, key=lambda z: self.err[z]); self.err[i] /= 2; self.err[j] /= 2; c = self.add((self.C[i] + self.C[j]) / 2, .5); self.E.pop((min(i, j), max(i, j)), None); self.E[(i, c)] = self.E[(j, c)] = 0
        self.err *= .99; return a
    def big(self): return components(len(self.W), [e for e in self.E if d2(self.C[e[0]], self.C[e[1]]) < (2 * self.p[0]) ** 2])
class Whispers(Micro):
    """Chinese Whispers: every point takes the group most of its neighbours are in. p = radius"""
    eager = False
    def micro(self, y, w):
        if self.t % 5 == 1 or not len(self.W): self.add(y, 1.)
        if len(self.W) > 160: self.drop(np.arange(len(self.W)) >= 1)
        return len(self.W) - 1
    def big(self):
        n = len(self.W); S = np.exp(-((self.C[:, None] - self.C[None]) ** 2).sum(-1) / self.p[0] ** 2); np.fill_diagonal(S, 0); S[S < math.exp(-1)] = 0; lab = np.arange(n)
        r = np.random.RandomState(0)
        for _ in range(8):
            for i in r.permutation(n):
                v = np.bincount(lab, S[i], n)
                if v.max() > 0: lab[i] = v.argmax()
        return lab

# ---- hidden Markov models ------------------------------------------------------------------------
class Hmm:
    """HMM that learns while it runs (online EM), with states that are added. Looks at the frames themselves.
    p = readiness for a new state, chance of a change, evidence, pops"""
    def __init__(self, p, noise, between): self.p, self.R, self.B = p, noise / p[2] * .19, between; self.m, self.P = np.zeros((0, 7)), np.zeros((0, 7)); self.a = np.zeros(0); self.c, self.n = np.zeros(7), 0.
    def begin(self): self.a = np.full(len(self.a), 1 / max(len(self.a), 1))
    def learn(self, x, w, pop):
        self.n += w; self.c = self.c + min(1, w / self.n) * (x - self.c); k = len(self.a); R = self.R / w
        h = self.p[1] if self.p[3] <= 0 else min(.9, self.p[1] * math.exp(min(self.p[3] * pop, 20)))
        def new():
            self.m, self.P, self.a = np.vstack([self.m, x]), np.vstack([self.P, np.minimum(R, self.B + 1)]), np.r_[self.a * .1, .9]; self.a /= self.a.sum(); return len(self.a) - 1
        if k == 0: return new()
        v = R + self.P + .3; l = -.5 * (np.log(v) + (x - self.m) ** 2 / v).sum(1); v0 = R + self.B + 1; l0 = -.5 * (np.log(v0) + (x - self.c) ** 2 / v0).sum() + self.p[0]
        prior = self.a * (1 - h) + h * (1 - self.a) / max(k - 1, 1) if k > 1 else self.a; top = max(l.max(), l0); self.q = getattr(self, "q", 0.)
        self.q = max(0., self.q + l0 - (np.log(prior + 1e-30) + l).max()) if k < MOST else 0.       # nothing fits, again and again
        if self.q > 4.: self.q = 0.; return new()
        a = prior * np.exp(l - top) + 1e-12; self.a = a / a.sum(); g = self.a[:, None]
        K = g * self.P / (self.P + R); self.m = self.m + K * (x - self.m); self.P = np.maximum(self.P * (1 - K), .02); return int(self.a.argmax())
@nb.njit(cache=True)
def _beam(x, w, pop, R, B, centre, mode, new, h, kap, popw, m, P, n, T, cur, dur, lp, N):
    """One frame for several explanations at once. mode 0: fixed chance of a change; 1: sticky HDP (chances are
    learned, rich get richer); 2: semi-Markov (a layer has a usual length: very short ones are unlikely)"""
    K, D = m.shape[1], x.size; cand = []; r = R / w
    for i in range(N):
        if lp[i] < -1e200: continue
        k = 0
        while k < K and n[i, k] > 0: k += 1
        for s in range(min(k + 1, K)):
            l = 0.
            for d in range(D):
                if s < k: v = r[d] + P[i, s, d]; g = x[d] - m[i, s, d]
                else: v = r[d] + B[d] + 1; g = x[d] - centre[d]
                l -= .5 * (np.log(v) + g * g / v)
            c = cur[i]
            hz = h if mode != 2 else h * min(1., (dur[i] / kap) ** 3) * 3 + 1e-9
            hz = min(.9, hz * np.exp(min(popw * pop, 20.)))
            if c < 0: l += np.log(1. / (k + new)) if s < k else np.log(new / (k + new))
            elif mode == 1:
                tot = T[i, c].sum() + 1. + kap
                if s == c: l += np.log((T[i, c, s] + kap) / tot)
                elif s < k: l += np.log((T[i, c, s] * h * 50 + 1. / (k + new)) / tot * np.exp(min(popw * pop, 20.)))
                else: l += np.log(new / (k + new) / tot * np.exp(min(popw * pop, 20.)))
            elif s == c: l += np.log(1 - hz)
            elif s < k: l += np.log(hz / (k - 1 + new))
            else: l += np.log(hz * new / (k - 1 + new))
            cand.append((lp[i] + l, i, s))
    cand.sort(reverse=True); cand = cand[:N]; top = cand[0][0]; q = len(cand)
    idx = np.array([c[1] for c in cand]); st = np.array([c[2] for c in cand])
    m2, P2, n2, T2, cu2, du2 = m[idx].copy(), P[idx].copy(), n[idx].copy(), T[idx].copy(), cur[idx].copy(), dur[idx].copy()
    lp[:] = -1e300
    for a in range(q):
        s = st[a]; lp[a] = cand[a][0] - top
        if n2[a, s] == 0: m2[a, s] = centre; P2[a, s] = B + 1
        for d in range(D):
            g = P2[a, s, d] / (P2[a, s, d] + r[d]); m2[a, s, d] += g * (x[d] - m2[a, s, d]); P2[a, s, d] = max(P2[a, s, d] * (1 - g), .02)
        n2[a, s] += w
        if cu2[a] >= 0: T2[a, cu2[a], s] += 1.
        du2[a] = du2[a] + 1 if cu2[a] == s else 1; cu2[a] = s
    m[:q], P[:q], n[:q], T[:q], cur[:q], dur[:q] = m2, P2, n2, T2, cu2, du2
    return st[0]
class Beam:
    """p = readiness for a new state, chance of a change, evidence, pops, stickiness / usual length"""
    def __init__(self, p, noise, between, mode, N=16):
        K = MOST; self.p, self.R, self.B, self.mode, self.N = p, noise / p[2] * .19, between, mode, N; self.c, self.s = np.zeros(7), 0.
        self.z = [np.zeros((N, K, 7)), np.ones((N, K, 7)), np.zeros((N, K)), np.zeros((N, K, K)), np.full(N, -1), np.zeros(N), np.full(N, -1e300)]; self.z[6][0] = 0.
    def begin(self): self.z[4][:] = -1; self.z[5][:] = 0
    def learn(self, x, w, pop):
        self.s += w; self.c = self.c + min(1, w / self.s) * (x - self.c); p = self.p
        return int(_beam(x, w, float(pop), self.R, self.B, self.c, self.mode, p[0], p[1], p[4], p[3], *self.z, self.N))

# ---- the new list ----------------------------------------------------------------------------------
class CluStream(Micro):
    """at most 40 small clusters with a time stamp; k-means on them. p = radius, price of a cluster"""
    def __init__(self, p): super().__init__(p); self.T = np.zeros(0)
    def add(self, y, w=1.): self.T = np.r_[self.T, self.t]; return super().add(y, w)
    def micro(self, y, w):
        if len(self.W):
            i = int(d2(y, self.C).argmin())
            if d2(y, self.C[i]) < (.4 * self.p[0]) ** 2: self.W[i] += w; self.C[i] += w / self.W[i] * (y - self.C[i]); self.T[i] = .9 * self.T[i] + .1 * self.t; return i
        if len(self.W) >= 40:
            if self.t - self.T.min() > 1500: k = np.arange(len(self.W)) != self.T.argmin(); self.T = self.T[k]; self.drop(k)
            else:
                D = ((self.C[:, None] - self.C[None]) ** 2).sum(-1); np.fill_diagonal(D, 1e9); i, j = np.unravel_index(D.argmin(), D.shape); a = self.W[i] + self.W[j]
                self.C[i] = (self.C[i] * self.W[i] + self.C[j] * self.W[j]) / a; self.W[i] = a; self.T[i] = max(self.T[i], self.T[j]); k = np.arange(len(self.W)) != j; self.T = self.T[k]; self.drop(k)
        return self.add(y, w)
    def big(self): return choose_k(self.C, self.W, self.p[1])[0]
class DStream(Micro):
    """density on a grid of the 3 most telling directions. p = width, density needed, fading"""
    def __init__(self, p): super().__init__(p); self.G = {}
    def micro(self, y, w):
        self.W = self.W * self.p[2]; g = tuple(np.floor(y[:3] / self.p[0]).astype(int))
        if g not in self.G: self.G[g] = self.add(y, w); return self.G[g]
        i = self.G[g]; self.W[i] += w; self.C[i] += w / self.W[i] * (y - self.C[i]); return i
    def big(self):
        k = list(self.G); ok = [i for i in range(len(k)) if self.W[i] > self.p[1]]
        lab = components(len(k), [(a, b) for n, a in enumerate(ok) for b in ok[:n] if sum(abs(p - q) for p, q in zip(k[a], k[b])) == 1]); lab[[i for i in range(len(k)) if i not in set(ok)]] = -1; return lab
class ClusTree(Micro):
    """a tree of fading clusters (3 children per node); a moment goes down to the nearest leaf. p = radius, distance, fading"""
    def __init__(self, p): super().__init__(p); self.up = []
    def micro(self, y, w):
        self.W = self.W * self.p[2]
        if not len(self.W): return self.add(y, w)
        if self.t % 25 == 1 or len(self.up) != len(self.W): self.up = choose_k(self.C, self.W + 1e-6, 0., 3)[0]                      # upper level
        U = np.array([np.average(self.C[self.up == g], 0, self.W[self.up == g] + 1e-6) if (self.up == g).any() else np.full(7, 1e6) for g in range(3)])
        leaf = np.flatnonzero(self.up == d2(y, U).argmin()); i = int(leaf[d2(y, self.C[leaf]).argmin()])
        if d2(y, self.C[i]) < (.5 * self.p[0]) ** 2: self.W[i] += w; self.C[i] += w / self.W[i] * (y - self.C[i]); return i
        if len(self.W) >= 60: j = int(self.W.argmin()); self.C[j], self.W[j], self.A[j] = y, w, -1; return j
        return self.add(y, w)
    def big(self): return dbscan(self.C, self.W, self.p[1], .5)
class StreamKM(Micro):
    """StreamKM++: small weighted samples of the past (coresets), then k-means++. p = price of a cluster"""
    eager = False
    def __init__(self, p): super().__init__(p); self.r = np.random.RandomState(1); self.new = 0
    def micro(self, y, w):
        i = self.add(y, w); self.new += 1
        if len(self.W) >= 120:                                         # reduce to 40 by D2 sampling
            P, W = self.C, self.W; pick = [int(self.r.choice(len(W), p=W / W.sum()))]; D = d2(P[pick[0]], P)
            while len(pick) < 40:
                q = W * D
                if q.sum() <= 0: break
                pick.append(int(self.r.choice(len(W), p=q / q.sum()))); D = np.minimum(D, d2(P[pick[-1]], P))
            a = ((P[:, None] - P[pick][None]) ** 2).sum(-1).argmin(1); A = self.A; self.C = P[pick].copy(); self.W = np.bincount(a, W, len(pick)); self.A = A[pick]; i = int(a[-1])
        return i
    def big(self): return choose_k(self.C, self.W + 1e-9, self.p[0])[0]
class SoStream(Micro):
    """self-organizing: the winner pulls its neighbours along, close ones melt together. p = radius, neighbours"""
    def micro(self, y, w):
        if len(self.W) < 3: return self.add(y, w)
        D = d2(y, self.C); i = int(D.argmin()); q = np.sort(d2(self.C[i], self.C))[min(int(self.p[1]), len(self.W) - 1)]; r2 = min(q, self.p[0] ** 2)
        if D[i] > max(r2, .05 * self.p[0] ** 2): return self.add(y, w)
        self.W[i] += w; self.C[i] += .1 * (y - self.C[i]); near = np.flatnonzero(d2(self.C[i], self.C) < r2)
        for j in near:
            if j != i: self.C[j] += .05 * math.exp(-d2(self.C[i], self.C[j]) / (2 * r2 + 1e-9)) * (self.C[i] - self.C[j])
        close = [j for j in near if j != i and d2(self.C[i], self.C[j]) < (.15 * self.p[0]) ** 2]
        if close:
            j = close[0]; a = self.W[i] + self.W[j]; self.C[i] = (self.C[i] * self.W[i] + self.C[j] * self.W[j]) / a; self.W[i] = a; k = np.arange(len(self.W)) != j; self.drop(k); i -= j < i
        return i
    def big(self): return dbscan(self.C, self.W, self.p[0], 1.)
class Cedas(Micro):
    """small clusters of fixed size with energy; touching ones form one cluster of any shape. p = radius, needed, energy (frames)"""
    def __init__(self, p): super().__init__(p); self.En = np.zeros(0)
    def add(self, y, w=1.): self.En = np.r_[self.En, 1.]; return super().add(y, w)
    def micro(self, y, w):
        self.En = self.En - 1 / self.p[2]; k = self.En > 0
        if not k.all() and k.any(): self.En = self.En[k]; self.drop(k)
        if len(self.W):
            D = d2(y, self.C); i = int(D.argmin())
            if D[i] < self.p[0] ** 2:
                self.W[i] += w; self.En[i] = 1.
                if D[i] > (.5 * self.p[0]) ** 2: self.C[i] += w / self.W[i] * (y - self.C[i])
                return i
        return self.add(y, w)
    def big(self):
        ok = self.W >= self.p[1]; D = ((self.C[:, None] - self.C[None]) ** 2).sum(-1); lab = components(len(ok), np.argwhere(np.triu((D < (1.5 * self.p[0]) ** 2) & ok[:, None] & ok[None], 1))); lab[~ok] = -1; return lab
class EvoStream(CluStream):
    """an evolutionary search improves the big clusters a little in every free moment. p = radius, price"""
    eager = False
    def __init__(self, p): super().__init__(p); self.r = np.random.RandomState(2); self.pop_ = []
    def _cost(self, G): return _spread(self.C, self.W, np.ascontiguousarray(G)) + self.p[1] * len(G)
    def big(self):
        if len(self.C) < 3: return np.zeros(len(self.C), int)
        while len(self.pop_) < 12: self.pop_.append(self.C[self.r.choice(len(self.C), self.r.randint(1, min(6, len(self.C)) + 1), False)].copy())
        f = [self._cost(g) for g in self.pop_]
        for _ in range(60):
            a, b = (min(self.r.choice(12, 2, False), key=lambda i: f[i]) for _ in (0, 1)); both = np.vstack([self.pop_[a], self.pop_[b]]); k = int(np.clip(self.r.choice([len(self.pop_[a]), len(self.pop_[b])]) + self.r.choice([-1, 0, 0, 1]), 1, 6))
            c = both[self.r.choice(len(both), min(k, len(both)), False)] + self.r.randn(min(k, len(both)), 7) * .15
            s = self._cost(c); j = int(np.argmax(f))
            if s < f[j]: self.pop_[j], f[j] = c, s
        G = self.pop_[int(np.argmin(f))]; return ((self.C[:, None] - G[None]) ** 2).sum(-1).argmin(1)
class DpMeans(Micro):
    """DP-means (Kulis & Jordan 2012): k-means in which a new cluster costs lambda = p squared"""
    def __init__(self, p): super().__init__(p); self.B = []; self.every = 10 ** 9
    def learn(self, y, w, pop):
        self.t += 1; self.B.append(y); self.B = self.B[-600:]
        if self.t % 30 == 0:
            P = np.array(self.B)
            for _ in range(3):
                D = ((P[:, None] - self.C[None]) ** 2).sum(-1); a = D.argmin(1)
                for i in range(len(self.C)):
                    if (a == i).any(): self.C[i] = P[a == i].mean(0)
        if len(self.C):
            i = int(d2(y, self.C).argmin())
            if d2(y, self.C[i]) < self.p[0] ** 2 or len(self.C) >= MOST: return i
        return self.add(y, 1.)
class Leader:
    """leader clustering (Hartigan 1975): the first of a cluster stays its leader for ever. p = radius"""
    def __init__(self, p): self.p = p; self.C = []
    def learn(self, y, w, pop):
        if self.C:
            D = d2(y, np.array(self.C)); i = int(D.argmin())
            if D[i] < self.p[0] ** 2 or len(self.C) >= MOST: return i
        self.C.append(y.copy()); return len(self.C) - 1
class StrAp(Micro):
    """affinity propagation: points elect their exemplars. Strange moments wait until the next election. p = radius, price"""
    every = 40
    eager = False
    def micro(self, y, w):
        if len(self.W):
            i = int(d2(y, self.C).argmin())
            if d2(y, self.C[i]) < (.35 * self.p[0]) ** 2: self.W[i] += w; return i
        if len(self.W) > 60: self.drop(np.arange(len(self.W)) != self.W.argmin())
        return self.add(y, w)
    def big(self):
        n = len(self.W)
        if n < 2: return np.zeros(n, int)
        S = -((self.C[:, None] - self.C[None]) ** 2).sum(-1); S[np.diag_indices(n)] = -self.p[1] ** 2 * 3 + np.log(self.W + .1); S += 1e-6 * np.random.RandomState(0).randn(n, n); R, A = np.zeros((n, n)), np.zeros((n, n)); r = np.arange(n)
        for _ in range(60):
            Q = A + S; i = Q.argmax(1); m = Q[r, i]; Q[r, i] = -1e18; m2 = Q.max(1); N = S - m[:, None]; N[r, i] = S[r, i] - m2; R = .6 * R + .4 * N
            Z = np.maximum(R, 0); Z[r, r] = R[r, r]; N = Z.sum(0)[None] - Z; g = N[r, r].copy(); N = np.minimum(N, 0); N[r, r] = g; A = .6 * A + .4 * N
        ex = np.flatnonzero((A + R)[r, r] > 0)
        if not len(ex): return np.zeros(n, int)
        lab = S[:, ex].argmax(1); lab[ex] = np.arange(len(ex)); return lab
class FuzzyC(Micro):
    """single-pass fuzzy c-means (Hore 2007): chunk by chunk, the old centres go on as heavy points. p = price, fuzziness"""
    every = 40
    eager = False
    def micro(self, y, w): return self.add(y, w)
    def big(self):
        P, W = self.C, self.W; best = None; f = 1 / (self.p[1] - 1)
        for k in range(1, min(6, len(P)) + 1):
            C = kmeans(P, W, k, rounds=2)[1]
            for _ in range(8):
                D = ((P[:, None] - C[None]) ** 2).sum(-1) + 1e-9; U = D ** -f; U /= U.sum(1, keepdims=True); M = U ** self.p[1] * W[:, None]; C = (M.T @ P) / (M.sum(0)[:, None] + 1e-12)
            s = (M * D).sum() / W.sum() + self.p[0] * k
            if best is None or s < best[0]: best = (s, U.argmax(1), C)
        a = best[1]
        if len(P) > 80:                                                     # keep the centres and the newest chunk
            old = np.arange(len(P)) < len(P) - 40; k = len(best[2]); CC = [c for i, c in enumerate(best[2]) if (a[old] == i).any()]; ii = [i for i in range(k) if (a[old] == i).any()]
            AA = [np.bincount(self.A[old & (a == i)] + 1).argmax() - 1 for i in ii]; WW = [W[old & (a == i)].sum() for i in ii]
            self.C, self.W, self.A = np.vstack([CC, P[~old]]), np.r_[WW, W[~old]], np.r_[AA, self.A[~old]].astype(int); a = np.r_[ii, a[~old]].astype(int)
        return a
    def learn(self, y, w, pop): r = super().learn(y, w, pop); return r

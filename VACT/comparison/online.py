"""19 more methods that are online by nature: they take one frame, update a small state, and forget the frame."""
import numpy as np, math, numba as nb
from streams import Micro, components, d2, MOST
HEARD = .05

class Votes:
    """shared: a score per frame, votes for "too much for too long", and where that began"""
    memory = None; alt = None
    def __init__(self, noise, between, p): self.R, self.B, self.p = np.asarray(noise, float), np.asarray(between, float), p; self.start()
    def start(self): self.v, self.calm, self.k = 0., None, 0; self.begin()
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        if self.alt is not None: x = self.alt[t]
        self.k += 1; g = self.score(x, w, self.v < .3 * self.need)
        if g is None or self.calm is None: self.calm = t; return None
        self.v = max(0., self.v + g)
        if self.v == 0: self.calm = t
        if self.v > self.need: self.v = 0.; return self.calm
        return None

# ---- noticing a border -------------------------------------------------------------------------
class Flux:
    """Spectral flux: how much energy is NEW in the spectrum, compared with the usual flux. p = times, memory"""
    memory = None; alt = None
    def __init__(self, noise, between, p): self.p = p; self.start()
    def start(self): self.old = []; self.m = self.s = None; self.k = 0; self.up = False
    def step(self, t, x, w):
        x = self.alt[t]; self.old = (self.old + [x])[-3:]; self.k += 1
        if len(self.old) < 3: return None
        f = float(np.maximum(x - self.old[0], 0).mean()); out = None
        if self.m is None: self.m, self.s = f, 1.
        high = f > self.m + self.p[0] * self.s
        if self.k > 20 and high and not self.up: out = max(0, t - 1)
        self.up = high; r = max(1 / self.p[1], 1 / self.k); g = min(f, self.m + 3 * self.s)
        self.s = math.sqrt((1 - r) * self.s ** 2 + r * (g - self.m) ** 2 + 1e-3); self.m += r * (g - self.m); return out
class ZScore:
    """Smoothed z-score (van Brakel 2014): how many standard deviations is the newest sound away from the last
    `lag` frames? Strange values count less in the average (influence). p = limit, lag, influence"""
    memory = None
    def __init__(self, noise, between, p): self.p = p; self.start()
    def start(self): self.F = []; self.e = None; self.n = 0; self.t0 = None
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        self.e = x.copy() if self.e is None else self.e + .25 * (x - self.e); y = self.e
        if len(self.F) < 20: self.F.append(y.copy()); return None
        A = np.array(self.F); z = (y - A.mean(0)) / (A.std(0) + .5); hit = math.sqrt((z * z).mean()) > self.p[0]
        self.F.append(self.p[2] * y + (1 - self.p[2]) * self.F[-1] if hit else y.copy()); self.F = self.F[-int(self.p[1]):]
        if hit:
            if self.n == 0: self.t0 = t
            self.n += 1
        else: self.n = max(0, self.n - 1)
        if self.n >= 10: return max(0, self.t0 - 2)
        return None
class Crosier(Votes):
    """Multivariate CUSUM (Crosier 1988): the deviations are added as a vector and shrunk by k. p = limit, k"""
    def begin(self): self.need = self.p[0]; self.m, self.c, self.S = 0., 0., np.zeros(self.R.size)
    def step(self, t, x, w):
        if w < HEARD: return None
        if self.c >= 8:
            S = self.S + math.sqrt(w) * (x - self.m) / np.sqrt(1 + self.R); C = math.sqrt(S @ S) + 1e-9
            self.S = S * max(0., 1 - self.p[1] / C); n = math.sqrt(self.S @ self.S)
            if n == 0: self.calm = t
            if n > self.need: return self.calm if self.calm is not None else t
            if n > .3 * self.need: return None
        self.c += w; self.m = self.m + w / self.c * (x - self.m); return None
class Hotelling:
    """Hotelling's T2 chart (Shewhart): the mean of the newest frames against the layer, with the covariance learned
    in this layer. No memory of earlier alarms. p = limit, frames"""
    memory = None
    def __init__(self, noise, between, p): self.R, self.p = np.asarray(noise, float), p; self.start()
    def start(self): self.q = []; self.n = 0; self.m = np.zeros(self.R.size); self.C = np.diag(self.R + 1) * 20.
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        b = int(self.p[1]); self.q.append((t, x))
        if len(self.q) <= b: return None
        _, y = self.q.pop(0); self.n += 1; g = y - self.m; self.m = self.m + g / self.n; self.C = self.C + np.outer(g, y - self.m)
        if self.n < 15: return None
        z = np.mean([a[1] for a in self.q], 0) - self.m; S = self.C / (self.n + 20) * (5.3 / b + 5.3 / self.n) + .5 * np.eye(z.size)
        return self.q[0][0] if z @ np.linalg.solve(S, z) / z.size > self.p[0] else None
class Hddm:
    """HDDM (Frias-Blanco 2015): Hoeffding's bound says how far two averages may be apart by chance. Every number is
    squeezed to 0..1. p = -log10(chance), frames that count as one look"""
    memory = None
    def __init__(self, noise, between, p): self.s = np.sqrt(1 + np.asarray(between) + .19 * np.asarray(noise)); self.p = p; self.start()
    def start(self): d = self.s.size; self.S = np.zeros(d); self.n = 0; self.lo = [np.zeros(d), np.full(d, 1e-9), np.full(d, 9.), np.zeros(d, int)]; self.hi = [np.zeros(d), np.full(d, 1e-9), np.full(d, -9.), np.zeros(d, int)]; self.first = None
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        self.S = self.S + 1 / (1 + np.exp(-x / self.s)); self.n += 1; n, S = self.n, self.S; L = self.p[0] * math.log(10) / 2 * self.p[1]; e = math.sqrt(L / n); m = S / n
        a = m + e <= self.lo[2]; self.lo[0][a], self.lo[1][a], self.lo[2][a], self.lo[3][a] = S[a], n, m[a] + e, t
        a = m - e >= self.hi[2]; self.hi[0][a], self.hi[1][a], self.hi[2][a], self.hi[3][a] = S[a], n, m[a] - e, t
        best = None
        for (s0, n0, _, at), sign in ((self.lo, 1), (self.hi, -1)):
            k = n - n0; ok = k > 0
            if ok.any():
                g = sign * ((S - s0) / np.maximum(k, 1) - s0 / n0) - np.sqrt(L * (1 / n0 + 1 / np.maximum(k, 1))); g[~ok] = -1; i = int(g.argmax())
                if g[i] > 0 and (best is None or g[i] > best[0]): best = (g[i], int(at[i]))
        return best[1] + 1 if best else None
class ChangeFinder(Votes):
    """ChangeFinder (Takeuchi & Yamanishi 2006): an AR model that forgets gives every frame a surprise; the smoothed
    surprise is judged by a second such model. p = limit, forgetting, smoothing"""
    def begin(self): self.need = self.p[0]; self.a = None; self.q = []; self.m2, self.v2 = 0., 1.; self.z = 0.
    def score(self, x, w, calm):
        r = max(self.p[1], 1 / self.k)
        if self.a is None: self.a = True; self.m = x.copy(); self.c0 = 1 + self.R; self.c1 = np.zeros(x.size); self.o = x.copy(); return None
        phi = np.clip(self.c1 / self.c0, -.95, .95); e = x - self.m - phi * (self.o - self.m); v = np.maximum(self.c0 * (1 - phi ** 2), .3); s = float(.5 * (np.log(v) + e * e / v).mean())
        self.m = self.m + r * (x - self.m); self.c0 = (1 - r) * self.c0 + r * (x - self.m) ** 2 + 1e-3; self.c1 = (1 - r) * self.c1 + r * (x - self.m) * (self.o - self.m); self.o = x.copy()
        self.q = (self.q + [s])[-int(self.p[2]):]; y = float(np.mean(self.q))
        if self.k < 15: self.m2, self.v2 = y, .1; return None
        u = (y - self.m2) ** 2 / self.v2 if y > self.m2 else 0.; g = min(y, self.m2 + 3 * math.sqrt(self.v2)); self.m2 += r * (g - self.m2); self.v2 = (1 - r) * self.v2 + r * (g - self.m2) ** 2 + 1e-4; return min(u, 20.) / 2 - 1.
class KernelCusum:
    """Online kernel CUSUM (Wei & Xie 2022): distance (MMD) to a sample of the layer, the largest over many possible
    beginnings at once. p = limit, kernel width"""
    memory = None; B = (10, 16, 24, 36, 50)
    def __init__(self, noise, between, p): self.p = p; self.s = 1 / (2 * p[1] ** 2 * len(noise) * (1 + .19 * np.asarray(noise))); self.start()
    def start(self): self.q = []; self.ref = []; self.K = np.zeros((50, 50)); self.kr = np.zeros(50); self.r = np.random.RandomState(0); self.n = 0; self.T = []
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        self.q.append(x); self.T.append(t)
        if len(self.q) > 50:
            y = self.q.pop(0); self.T.pop(0); self.n += 1; self.K[:-1, :-1] = self.K[1:, 1:].copy()
            self._sample(y)
        elif len(self.q) == 50 and not self.ref: pass
        k = len(self.q); X = np.array(self.q); a = np.exp(-((X - x) ** 2 @ self.s)); self.K[k - 1, :k] = self.K[:k, k - 1] = a
        if len(self.ref) < 12:
            if k >= 30 and self.n == 0 and not self.ref: [self._sample(v) for v in self.q[:15]]
            return None
        Z = np.array(self.ref); C = np.exp(-(((X[:, None] - Z[None]) ** 2) @ self.s)).mean(1); rr = np.exp(-(((Z[:, None] - Z[None]) ** 2) @ self.s)); m = len(Z); rr = (rr.sum() - m) / (m * m - m); best = (self.p[0], None)
        for b in self.B:
            if b > k - 5: break
            A = self.K[k - b:k, k - b:k]; g = ((A.sum() - b) / (b * b - b) + rr - 2 * C[k - b:k].mean()) * math.sqrt(b / 50)
            if g > best[0]: best = (g, b)
        return self.T[-best[1]] if best[1] else None
    def _sample(self, y):
        self.n += 1
        if len(self.ref) < 40: self.ref.append(y)
        else:
            j = self.r.randint(self.n)
            if j < 40: self.ref[j] = y
class Conformal(Votes):
    """Conformal martingale (Vovk; Volkhonskiy 2017): how strange is a frame among the earlier ones (p-value)? Somebody who
    bets on small p-values gets rich when the sound has changed. p = limit (log money), epsilon"""
    def begin(self): self.need = self.p[0]; self.A = []; self.a = []; self.e = None; self.r = np.random.RandomState(0); self.n = 0
    def score(self, x, w, calm):
        self.e = x.copy() if self.e is None else self.e + .3 * (x - self.e); y = self.e
        if len(self.A) < 20: self.A.append(y.copy()); return None
        Z = np.array(self.A)
        if self.k % 10 == 1 or not len(self.a): D = ((Z[:, None] - Z[None]) ** 2).sum(-1); self.a = np.sort(D, 1)[:, 1:6].mean(1)
        s = np.sort(((Z - y) ** 2).sum(1))[:5].mean(); pv = (1 + (self.a >= s).sum()) / (len(self.a) + 1.)
        if calm and self.k % 3 == 0:
            self.n += 1
            if len(self.A) < 80: self.A.append(y.copy())
            else: self.A[self.r.randint(80)] = y.copy()
            self.a = np.r_[self.a, s][-len(self.A):] if len(self.a) < len(self.A) else self.a
        e = self.p[1]; return math.log(e) + (e - 1) * math.log(pv)
class HalfSpace(Votes):
    """Half-space trees (Tan 2011): 20 random trees cut the space into boxes and count how full they are. Frames in boxes that
    were empty before are strange. p = votes, strangeness needed, window"""
    def __init__(self, noise, between, p):
        r = np.random.RandomState(0); d = len(noise); H = 6; self.H = H; self.lim = 1.5 * np.sqrt(1 + np.asarray(between)); lo = np.tile(-self.lim, (20, 1)) + r.uniform(-1, 1, (20, d)); hi = lo + 2 * self.lim
        self.dim = np.zeros((20, 2 ** H), int); self.cut = np.zeros((20, 2 ** H)); L = {1: (lo, hi)}
        for node in range(1, 2 ** H):
            a, b = L[node]; q = r.randint(0, min(d, 5), 20); i = np.arange(20); m = (a[i, q] + b[i, q]) / 2; self.dim[:, node] = q; self.cut[:, node] = m; b1 = b.copy(); b1[i, q] = m; a2 = a.copy(); a2[i, q] = m; L[2 * node], L[2 * node + 1] = (a, b1), (a2, b)
        super().__init__(noise, between, p)
    def begin(self): self.need = self.p[0]; self.M = np.zeros((20, 2 ** (self.H + 1))); self.e = None; self.u = None; self.n = 0
    def score(self, x, w, calm):
        self.e = x.copy() if self.e is None else self.e + .3 * (x - self.e)
        if self.k <= 10: self.o = self.e.copy(); return None                    # the boxes lie around the layer
        i = np.arange(20); node = np.ones(20, int); path = []
        for _ in range(self.H): node = 2 * node + ((self.e - self.o)[self.dim[i, node]] > self.cut[i, node]); path.append(node)
        s = None
        if self.n > 20: s = float(np.mean(self.M[i, path[-1]] / self.M[:, 1:2].T.max() * 2 ** self.H))
        if calm or self.n <= 20:
            self.n += 1; self.M *= 1 - 1 / self.p[2]; self.M[:, 1] += 1
            for q in path: self.M[i, q] += 1
        if s is None: return None
        self.u = s if self.u is None else self.u + (.05 * (s - self.u) if calm else 0); return 1. if s < self.p[1] * self.u else -1.
class Predictor(Votes):
    """Adaptive filter (RLS): every frame is predicted from the three before it; where the prediction fails, something is new.
    p = votes, times the usual error, forgetting"""
    def begin(self): self.need = self.p[0]; self.h = None; self.u = None; self.y = None
    def inputs(self): return np.r_[1., self.h]
    def score(self, x, w, calm):
        z = x / np.sqrt(1 + self.R); d = z.size; self.y = z if self.y is None else self.y + .3 * (z - self.y); z = self.y
        if self.h is None: self.h = np.tile(z, 3); self.W = None; return None
        u = self.inputs(); n = u.size
        if self.W is None: self.W, self.P = np.zeros((n, d)), np.eye(n) * 1.
        l = 1 - self.p[2]; e = z - u @ self.W; g = self.P @ u / (l + u @ self.P @ u); self.W = self.W + np.outer(g, e); self.P = np.clip((self.P - np.outer(g, u @ self.P)) / l, -50, 50); self.h = np.r_[z, self.h[:-d]]
        s = float((e * e).mean())
        if self.k < 20: self.u = s if self.u is None else self.u + .15 * (s - self.u); return None
        r = s / (self.u + 1e-3); self.u += (.03 if calm else .005) * (min(s, 4 * self.u) - self.u); return min(r, 10.) - self.p[1]
class Echo(Predictor):
    """Echo state network (Jaeger 2001): 40 fixed random neurons remember the past, only the readout learns (RLS)"""
    def begin(self):
        super().begin(); r = np.random.RandomState(0); W = r.randn(40, 40) * (r.rand(40, 40) < .15); self.Wr = W * .9 / np.abs(np.linalg.eigvals(W)).max(); self.Wi = r.uniform(-.5, .5, (40, self.R.size)); self.x = np.zeros(40)
    def inputs(self): self.x = .6 * self.x + .4 * np.tanh(self.Wr @ self.x + self.Wi @ self.h[:self.R.size]); return np.r_[1., self.x]
class Particles:
    """Particle filter: 100 guesses of "what does this layer sound like, and since when?"; bad guesses die, good ones multiply.
    p = chance of a border, evidence"""
    memory = None
    def __init__(self, noise, between, p): self.R = np.asarray(noise) * .19 / p[1]; self.B = np.asarray(between) + 1; self.p = p; self.c = np.zeros(self.R.size); self.n = 0.; self.r = np.random.RandomState(0); self.start()
    def start(self): self.m = None; self.old = None
    def step(self, t, x, w):
        N = 100; self.n += w; self.c = self.c + min(1, w / self.n) * (x - self.c); R = self.R / w
        if self.m is None: self.m = np.tile(self.c, (N, 1)); self.P = np.tile(self.B, (N, 1)); self.t = np.full(N, t); self.old = t
        jump = self.r.rand(N) < max(self.p[0], .02); boost = np.where(jump, math.log(self.p[0] / max(self.p[0], .02)), 0.)     # looked at more often than likely
        self.m[jump] = self.c; self.P[jump] = self.B; self.t[jump] = t
        v = self.P + R; g = x - self.m; l = boost - .5 * (np.log(v) + g * g / v).sum(1); K = self.P / v; self.m += K * g; self.P = np.maximum(self.P * (1 - K), .02)
        self.l = l + (self.l if hasattr(self, "l") and self.l is not None else 0.); q = np.exp(self.l - self.l.max()); q /= q.sum()
        T = np.unique(self.t); mass = np.array([q[np.abs(self.t - a) <= 4].sum() for a in T]); best = int(T[mass.argmax()]) if mass.max() > .5 else self.old
        if 1 / (q * q).sum() < N / 2: i = np.minimum(np.searchsorted(np.cumsum(q), (np.arange(N) + self.r.rand()) / N), N - 1); self.m, self.P, self.t, self.l = self.m[i].copy(), self.P[i].copy(), self.t[i].copy(), np.zeros(N)
        out = best if best > self.old + 8 else None
        if out: self.old = best
        return out
class Subspace(Votes):
    """Subspace tracking (Oja 1982, CCIPCA): the layer's band levels lie near a plane that is learned live; frames far from it are
    new. alt = band levels. p = votes, times the usual distance, learning"""
    def begin(self): self.need = self.p[0]; self.m = None; self.u = None; self.e = None
    def score(self, x, w, calm):
        self.e = x.copy() if self.e is None else self.e + .3 * (x - self.e); x = self.e
        if self.m is None: self.m = x.copy(); self.U = np.linalg.qr(np.random.RandomState(0).randn(x.size, 3))[0]; return None
        r = max(self.p[2], 1 / self.k); g = x - self.m; a = g @ self.U; rest = g - self.U @ a; s = float((rest ** 2).mean() + .1 * (a * a).mean())
        if calm: self.m += r * g; self.U = np.linalg.qr(self.U + r * np.outer(g, a) / (a @ a + 1.))[0]
        if self.k < 20: self.u = s if self.u is None else self.u + .15 * (s - self.u); return None
        q = s / (self.u + .5); self.u += (.03 if calm else .003) * (min(s, 4 * self.u) - self.u); return min(q, 10.) - self.p[1]

# ---- stream clustering -----------------------------------------------------------------------------
class Som(Micro):
    """Kohonen's map (1982), 4 x 4 nodes, learning online; nodes closer than `distance` are one tissue. p = distance, rate, reach"""
    def __init__(self, p): super().__init__(p); self.g = np.array([(i, j) for i in range(4) for j in range(4)], float); self.r = np.random.RandomState(0)
    def micro(self, y, w):
        if not len(self.W): self.C = y + self.r.randn(16, y.size) * .1; self.W = np.zeros(16); self.A = np.full(16, -1)
        i = int(d2(y, self.C).argmin()); q = max(self.p[1], .5 / (1 + self.t / 10)); s = max(self.p[2], 2 / (1 + self.t / 50)); self.C += (q * np.exp(-((self.g - self.g[i]) ** 2).sum(1) / (2 * s * s)))[:, None] * (y - self.C); self.W[i] += w; return i
    eager = False
    def big(self):
        near = ((self.g[:, None] - self.g[None]) ** 2).sum(-1) <= 1; D = ((self.C[:, None] - self.C[None]) ** 2).sum(-1); lab = components(16, np.argwhere(np.triu(near & (D < self.p[0] ** 2), 1))); lab[self.W == 0] = -1; return lab
class Ecm:
    """Evolving clustering method (Kasabov & Song 2002): a cluster may grow until its radius reaches the limit. p = limit"""
    def __init__(self, p): self.p = p; self.C, self.r = np.zeros((0, 7)), np.zeros(0)
    def learn(self, y, w, pop):
        if len(self.r):
            D = np.sqrt(d2(y, self.C)); i = int(D.argmin())
            if D[i] <= self.r[i] or len(self.r) >= MOST: return i
            S = D + self.r; a = int(S.argmin())
            if S[a] <= 2 * self.p[0]: self.r[a] = S[a] / 2; self.C[a] = y + (self.C[a] - y) * (self.r[a] / D[a]); return a
        self.C, self.r = np.vstack([self.C, y]), np.r_[self.r, 0.]; return len(self.r) - 1
class AutoCloud:
    """AutoCloud (Bezerra, Angelov 2020): a moment joins every cloud in which it is not eccentric (Chebyshev). p = m, smallest spread"""
    def __init__(self, p): self.p = p; self.C, self.v, self.n, self.id = np.zeros((0, 7)), np.zeros(0), np.zeros(0), []; self.k = 0
    def learn(self, y, w, pop):
        if len(self.n):
            n = self.n + 1; mu = self.C + (y - self.C) / n[:, None]; D = d2(y, mu); v = np.maximum((n - 1) / n * self.v + D / np.maximum(n - 1, 1), self.p[1]); ecc = (1 / n + D / (n * v)) / 2; ok = (ecc <= (self.p[0] ** 2 + 1) / (2 * n)) | ((n <= 3) & (D < 2 * self.p[1]))
            if not ok.any() and len(n) >= MOST: ok[int(D.argmin())] = True
            if ok.any():
                a = np.minimum(n[ok], 400); self.C[ok], self.v[ok], self.n[ok] = mu[ok], v[ok], a; i = int(np.where(ok, D, 1e9).argmin()); both = np.flatnonzero(ok)
                if len(both) > 1:                                          # clouds that share most moments melt together
                    a, b = both[np.argsort(-self.n[both])[:2]]
                    if d2(self.C[a], self.C[b]) < self.p[1]: k = np.arange(len(self.n)) != b; keep = self.id[a]; self.C, self.v, self.n = self.C[k], self.v[k], self.n[k]; self.id = [q for z, q in enumerate(self.id) if z != b]; return keep
                return self.id[i]
        self.C, self.v, self.n = np.vstack([self.C, y]), np.r_[self.v, self.p[1]], np.r_[self.n, 1.]; self.id.append(self.k); self.k += 1; return self.id[-1]
class HpStream:
    """HPStream (Aggarwal 2004): every cluster has its own few directions in which it is narrow, and fades. p = radius, directions, fading"""
    def __init__(self, p): self.p = p; self.m, self.s, self.n = np.zeros((0, 7)), np.zeros((0, 7)), np.zeros(0)
    def learn(self, y, w, pop):
        self.n = self.n * (1 - self.p[2]); k = len(self.n)
        if k:
            l = int(self.p[1]); o = np.argsort(self.s, 1)[:, :l]; i = np.arange(k)[:, None]; D = np.sqrt(((y - self.m) ** 2)[i, o].mean(1)); a = int(D.argmin()); lim = self.p[0] * math.sqrt(self.s[a, o[a]].mean() + .15)
            if D[a] < lim or k >= MOST: self.n[a] += w; r = w / self.n[a]; g = y - self.m[a]; self.m[a] += r * g; self.s[a] += r * (g * g - self.s[a]); return a
        self.m, self.s, self.n = np.vstack([self.m, y]), np.vstack([self.s, np.full(7, .15)]), np.r_[self.n, w]; return k
class Rpcl:
    """Rival penalized competitive learning (Xu 1993): the winner is pulled closer, the second best is pushed away, so units that
    are not needed leave. p = learning, share for the rival, spread at the start"""
    def __init__(self, p): self.p = p; self.C = None
    def learn(self, y, w, pop):
        if self.C is None: r = np.random.RandomState(0); self.C = y + r.randn(MOST, 7) * self.p[2]; self.C[0] = y; self.n = np.ones(MOST)
        D = d2(y, self.C) * self.n / self.n.sum(); a, b = np.argsort(D)[:2]; self.n[a] += w; self.C[a] += self.p[0] * w * (y - self.C[a]); self.C[b] -= self.p[0] * self.p[1] * w * (y - self.C[b]); return int(d2(y, self.C).argmin())
class Variational:
    """Dirichlet process mixture learned by online variational Bayes (Sato 2001; Wang & Blei 2012): no hard decisions, all clusters
    learn a share of every moment. p = alpha, evidence, forgetting"""
    def __init__(self, p): self.p = p; K = MOST; self.N, self.S = np.zeros(K), np.zeros((K, 7)); self.c, self.t = np.zeros(7), 0
    def learn(self, y, w, pop):
        from scipy.special import digamma
        al, ev, f = self.p; self.t += 1; self.c = self.c + (y - self.c) / self.t; pr = 1 / 2.5; nv = 2 * ev; post = 1 / (pr + nv * self.N); m = post[:, None] * (pr * self.c + nv * self.S)
        o = np.argsort(-self.N); n = self.N[o]; a, b = 1 + n, al + n.sum() - np.cumsum(n); la, lb = digamma(a) - digamma(a + b), digamma(b) - digamma(a + b); lp = np.empty(len(n)); lp[o] = la + np.r_[0, np.cumsum(lb)[:-1]]
        l = lp - .5 * nv * (d2(y, m) + 7 * post); free = self.N < .5; l[free] = -1e9
        if free.any(): i = int(np.argmax(free)); l[i] = lp[i] - .5 * d2(y, self.c) / (1 / nv + 1 / pr) - 3.5 * math.log(1 + nv / pr) # a new one
        q = np.exp(l - l.max()); q /= q.sum(); self.N = self.N * (1 - f) + w * q; self.S = self.S * (1 - f) + w * q[:, None] * y; return int(q.argmax())

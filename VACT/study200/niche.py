"""66 niche or forgotten online methods that were not among the first 230. None of them gets marked examples ("it does not study the data").
Every method sees one frame (10 ms) after the other and keeps a bounded memory."""
from more import *
from more import _ps
import zlib
# =============== the newest frames against a sample of the layer so far (base class Windows of more.py) ================================
class Win(Windows):
    every = 3
    def begin(self): super().begin(); self.c = 0; self.open()
    def open(self): pass
    def step(self, t, x, w):
        if w < HEARD: return None
        b = int(self.p[1]); self.q.append(x / np.sqrt(1 + .19 * self.R)); self.T.append(t)
        if len(self.q) > b:
            y = self.q.pop(0); self.T.pop(0); self.k += 1
            if len(self.ref) < 80: self.ref.append(y)
            else:
                j = self.r.randint(self.k)
                if j < 80: self.ref[j] = y
        self.c += 1
        if len(self.ref) < 20 or self.c % self.every: return None
        return self.T[0] if self.far(np.array(self.ref), np.array(self.q)) > self.p[0] else None
def sq(X, Y): return np.maximum((X * X).sum(1)[:, None] + (Y * Y).sum(1)[None] - 2 * X @ Y.T, 0)
class Hdddm(Win):
    """HDDDM (Ditzler & Polikar 2011): Hellinger distance of histograms; its jump is compared with its usual jumps"""
    def open(self): self.old = None; self.J = []
    def far(self, A, B):
        d = 0.
        for a, b in zip(A.T, B.T): e = np.linspace(min(a.min(), b.min()), max(a.max(), b.max()) + 1e-6, 9); p, q = np.histogram(a, e)[0] / len(a), np.histogram(b, e)[0] / len(b); d += np.sqrt(((np.sqrt(p) - np.sqrt(q)) ** 2).sum())
        d /= A.shape[1]; self.J.append(d); H = np.array(self.J[:-1]); return (d - H.mean()) / (H.std() + .03) if len(H) >= 6 else 0.
class KdqTree(Win):
    """kdq-tree (Dasu 2006): the space is cut into cells by a tree; Kullback-Leibler distance of the cell counts"""
    def far(self, A, B):
        cells = []
        def cut(a, b, depth):
            if len(a) <= 12 or depth >= 4: cells.append((len(a), len(b))); return
            j = int((a.max(0) - a.min(0)).argmax()); m = (a[:, j].max() + a[:, j].min()) / 2; u, v = a[:, j] < m, b[:, j] < m; cut(a[u], b[v], depth + 1); cut(a[~u], b[~v], depth + 1)
        cut(A, B, 0); C = np.array(cells, float) + .5; p, q = C[:, 0] / C[:, 0].sum(), C[:, 1] / C[:, 1].sum(); return float((q * np.log(q / p)).sum())
class PcaCd(Win):
    """PCA-CD (Qahtan 2015): the old frames give main directions; the largest density difference along them counts"""
    def far(self, A, B):
        m = A.mean(0); s_, V = np.linalg.eigh(np.cov(A.T)); V = V[:, -3:]; d = 0.
        for a, b in zip(((A - m) @ V).T, ((B - m) @ V).T): g = np.linspace(min(a.min(), b.min()) - 1, max(a.max(), b.max()) + 1, 24); h = 1.06 * a.std() * len(a) ** -.2 + .1; f = lambda z: np.exp(-.5 * ((g[:, None] - z[None]) / h) ** 2).sum(1); p, q = f(a), f(b); d = max(d, 1 - np.minimum(p / p.sum(), q / q.sum()).sum())
        return float(d)
class QuantTree(Win):
    """QuantTree (Boracchi 2018): random cuts make cells that hold equally many old frames; Pearson test for the new ones"""
    def far(self, A, B):
        r = np.random.RandomState(1); v = 0.
        for _ in range(4):
            a, b, s_ = A, B, 0.; K = 8; pi = len(A) / K; e = len(B) / K
            for c in range(K - 1):
                j = r.randint(A.shape[1]); k = int(round(len(a) / (K - c))); z = np.sort(a[:, j])
                if r.rand() < .5: g = z[k - 1]; u, w = a[:, j] <= g, b[:, j] <= g
                else: g = z[-k]; u, w = a[:, j] >= g, b[:, j] >= g
                s_ += (w.sum() - e) ** 2 / e; a, b = a[~u], b[~w]
                if not len(a): break
            v += (s_ + (len(b) - e) ** 2 / e) / K / 4
        return v
class Ocdd(Win):
    """OCDD (Gozuacik & Can 2021): a one-class judge learns the old frames; the share of new frames it rejects"""
    every = 5
    def far(self, A, B):
        from sklearn.svm import OneClassSVM; g = 1 / (A.shape[1] * (A.var() + .1)); m = OneClassSVM(nu=.1, gamma=g).fit(A); return float((m.predict(B) < 0).mean() + .3 * np.maximum(-m.decision_function(B), 0).mean())
class NnDvi(Win):
    """NN-DVI (Liu 2018): how differently do old and new frames fill the neighborhoods?"""
    def far(self, A, B): Z = np.vstack([A, B]); D = sq(Z, Z); k = 8; N = D <= np.partition(D, k, 1)[:, k:k + 1]; a, b = N[:len(A)].mean(0), N[len(A):].mean(0); return float((np.abs(a - b) / (a + b + 1e-9)).mean())
class Lsdd(Win):
    """LSDD (Bu 2016): least-squares fit of the density difference with Gauss bells"""
    def far(self, A, B):
        Z = np.vstack([A[::4], B[::2]]); s2 = np.median(sq(A, A)) + .5; d = A.shape[1]; H = np.exp(-sq(Z, Z) / (4 * s2)); h = np.exp(-sq(A, Z) / (2 * s2)).mean(0) - np.exp(-sq(B, Z) / (2 * s2)).mean(0); t = np.linalg.solve(H + .1 * np.eye(len(Z)), h); return float(2 * t @ h - t @ H @ t)
class Rulsif(Win):
    """RuLSIF (Liu 2013): relative density ratio of new to old, both ways"""
    def one(self, A, B, s2): Z = B[::2]; a = .1; f, g = np.exp(-sq(B, Z) / (2 * s2)), np.exp(-sq(A, Z) / (2 * s2)); H = a * f.T @ f / len(B) + (1 - a) * g.T @ g / len(A); h = f.mean(0); t = np.linalg.solve(H + .1 * np.eye(len(Z)), h); u, v = f @ t, g @ t; return -a * (u * u).mean() / 2 - (1 - a) * (v * v).mean() / 2 + u.mean() - .5
    def far(self, A, B): s2 = np.median(sq(A, A)) + .5; return float(self.one(A, B, s2) + self.one(B, A, s2))
class Spll(Win):
    """SPLL (Kuncheva 2013): the old frames as three clouds; how far are the new ones from the nearest cloud?"""
    def far(self, A, B):
        C = A[[0, len(A) // 2, -1]].copy()
        for _ in range(5): i = sq(A, C).argmin(1); C = np.array([A[i == c].mean(0) if (i == c).any() else C[c] for c in range(3)])
        S = np.cov((A - C[i]).T) + .2 * np.eye(A.shape[1]); I = np.linalg.inv(S); f = lambda X: np.min([np.einsum("ij,jk,ik->i", X - c, I, X - c) for c in C], 0).mean() / A.shape[1]; return float(max(f(B) - f(A), 0))
def tree_cross(D, lab):
    n = len(D); inn = np.zeros(n, bool); d = D[0].copy(); p = np.zeros(n, int); inn[0] = True; c = 0; d[0] = np.inf
    for _ in range(n - 1): j = int(np.where(inn, np.inf, d).argmin()); c += lab[j] != lab[p[j]]; inn[j] = True; u = D[j] < d; d = np.where(u, D[j], d); p[u] = j
    return c
class FriedmanRafsky(Win):
    """Friedman-Rafsky (1979): the shortest tree through all frames; few edges between old and new = different"""
    every = 5
    def far(self, A, B): Z = np.vstack([A, B]); m, n = len(A), len(B); e = 2 * m * n / (m + n); N = m + n; v = e / (N - 1) * ((2 * m * n - N) / N + .5); return float((e - tree_cross(sq(Z, Z), np.r_[np.zeros(m), np.ones(n)])) / np.sqrt(max(v, 1)))
class KnnGraph(Win):
    """k-nearest-neighbor graph (Schilling 1986, Chen 2019): are the neighbors of new frames new as well?"""
    def far(self, A, B): Z = np.vstack([A, B]); D = sq(Z, Z); np.fill_diagonal(D, np.inf); N = np.argpartition(D, 5, 1)[:, :5]; m, n = len(A), len(B); return float((N[m:] >= m).mean() - (n - 1) / (m + n - 1))
class Sinkhorn(Win):
    """Sinkhorn divergence (Cuturi 2013): earth mover's distance with some blur"""
    every = 5
    def ot(self, X, Y, e):
        C = np.sqrt(sq(X, Y)); K = np.exp(-C / e) + 1e-200; u = np.ones(len(X)) / len(X)
        for _ in range(25): v = 1 / len(Y) / (K.T @ u); u = 1 / len(X) / (K @ v)
        return float((u[:, None] * K * v[None] * C).sum())
    def far(self, A, B): A = A[::2]; return self.ot(A, B, .5) - .5 * self.ot(A, A, .5) - .5 * self.ot(B, B, .5)
class Riemann(Win):
    """Riemannian distance of covariance matrices (from brain-computer interfaces, Barachant 2012), averages included"""
    def spd(self, X): m = X.mean(0) / 2; S = np.cov(X.T) + .3 * np.eye(X.shape[1]); return np.block([[S + np.outer(m, m), m[:, None]], [m[None], np.ones((1, 1))]])
    def far(self, A, B): from scipy.linalg import eigh; return float(np.sqrt((np.log(np.maximum(eigh(self.spd(B), self.spd(A), eigvals_only=True), 1e-6)) ** 2).sum()))
class Kl2(Win):
    """KL2 (Siegler 1997, broadcast news): symmetric Kullback-Leibler distance of two Gauss curves per direction"""
    def far(self, A, B): a, b = A.var(0) + .2, B.var(0) + .2; d = (A.mean(0) - B.mean(0)) ** 2; return float((a / b + b / a + d * (1 / a + 1 / b) - 2).mean())
def ranks(A, B): Z = np.vstack([A, B]); return np.argsort(np.argsort(Z, 0, kind="stable"), 0, kind="stable") + 1.
class Cucconi(Win):
    """Cucconi test (1968, almost forgotten): a rank test for place and spread at once"""
    def far(self, A, B):
        n, m = len(B), len(A); N = n + m; R = ranks(A, B)[m:]; k = np.sqrt(n * m * (N + 1) * (2 * N + 1) * (8 * N + 11) / 5); u = (6 * (R ** 2).sum(0) - n * (N + 1) * (2 * N + 1)) / k; v = (6 * ((N + 1 - R) ** 2).sum(0) - n * (N + 1) * (2 * N + 1)) / k; r = 2 * (N * N - 4) / ((2 * N + 1) * (8 * N + 11)) - 1; return float(((u * u + v * v - 2 * r * u * v) / (2 * (1 - r * r))).mean())
class Bws(Win):
    """Baumgartner-Weiss-Schindler test (1998): a rank test that looks at the edges as well"""
    def far(self, A, B):
        m, n = len(A), len(B); N = m + n; out = 0.
        for a, b in zip(A.T, B.T):
            o = np.argsort(np.r_[a, b], kind="stable"); w = np.empty(N); w[o] = np.arange(1, N + 1); G, H = np.sort(w[:m]), np.sort(w[m:]); i, j = np.arange(1, m + 1), np.arange(1, n + 1); out += .5 * ((G - N / m * i) ** 2 / (i / (m + 1) * (1 - i / (m + 1)) * n * N / m)).mean() + .5 * ((H - N / n * j) ** 2 / (j / (n + 1) * (1 - j / (n + 1)) * m * N / n)).mean()
        return out / A.shape[1]
def steps(a, b): z = np.sort(np.r_[a, b]); return np.searchsorted(np.sort(a), z, "right") / len(a), np.searchsorted(np.sort(b), z, "right") / len(b)
class Kuiper(Win):
    """Kuiper test (1960): largest distance above plus largest distance below"""
    def far(self, A, B): v = [(lambda p, q: (p - q).max() + (q - p).max())(*steps(a, b)) for a, b in zip(A.T, B.T)]; return float(np.mean(v)) * np.sqrt(len(A) * len(B) / (len(A) + len(B)))
class AndersonDarling(Win):
    """Anderson-Darling test for two samples (Pettitt 1976)"""
    def far(self, A, B):
        n, m = len(A), len(B); N = n + m; i = np.arange(1, N); return float(np.mean([(((np.searchsorted(np.sort(a), np.sort(np.r_[a, b])[:-1], "right") * N - n * i) ** 2) / (i * (N - i))).sum() / (n * m) for a, b in zip(A.T, B.T)]))
class Mmdew:
    """MMDEW (Kalinke 2022): kernel distance on windows that double in size with age. p: limit, width"""
    memory = None
    def __init__(self, noise, between, p): self.u = np.sqrt(1 + .19 * np.asarray(noise)); self.p = p; r = np.random.RandomState(0); self.W = r.randn(60, self.u.size) / p["width"]; self.b = r.rand(60) * 2 * np.pi; self.start()
    def start(self): self.B = []; self.c = 0
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        self.B.append([1, np.sqrt(2 / 60) * np.cos(self.W @ (x / self.u) + self.b), t]); self.c += 1; B = self.B
        while len(B) > 2 and B[-1][0] == B[-2][0] == B[-3][0]: B[-3:-1] = [[B[-3][0] * 2, B[-3][1] + B[-2][1], B[-3][2]]]
        if self.c < 30 or self.c % 2: return None
        n = np.cumsum([b[0] for b in B]); S = np.cumsum([b[1] for b in B], 0); best = (0., None)
        for i in range(len(B) - 1):
            a, b = n[i], n[-1] - n[i]
            if a < 15 or b < 8: continue
            d = S[i] / a - (S[-1] - S[i]) / b; v = np.sqrt(d @ d) - np.sqrt(1 / a + 1 / b) * .7; best = max(best, (v * np.sqrt(a * b / (a + b)), B[i + 1][2]))
        return best[1] if best[0] > self.p["limit"] else None
class Dmd(Win):
    """Dynamic mode decomposition (Schmid 2010; as a change detector 2024): a linear law of motion learned on the layer; does it still predict?"""
    def open(self): self.S = np.zeros((7, 7)); self.U = np.zeros((7, 7)); self.o = None
    def far(self, A, B): return 0.
    def step(self, t, x, w):
        if w < HEARD: self.o = None; return None
        z = x / np.sqrt(1 + .19 * self.R); b = int(self.p[1]); self.q.append((self.o, z, t)); self.o = z
        if len(self.q) > b:
            a, y, _ = self.q.pop(0)
            if a is not None: self.k += 1; self.S = .995 * self.S + np.outer(a, a); self.U = .995 * self.U + np.outer(y, a); e = y - (self.L @ a if self.k > 20 else a); self.need += ((e @ e) - self.need) / min(self.k, 150)
        self.L = self.U @ np.linalg.inv(self.S + 2. * np.eye(7)) if self.k % 5 == 0 or self.k <= 21 else self.L
        if self.k < 25 or self.k % 2: return None
        P = [q for q in self.q if q[0] is not None]; v = np.mean([((y - self.L @ a) ** 2).sum() for a, y, _ in P]) / (self.need + .3) if P else 0.; return self.q[0][2] if v > self.p[0] else None
class Sst(Win):
    """Singular spectrum transformation (Ide 2005): do the main movements of the past still describe the present?"""
    def step(self, t, x, w):
        if w < HEARD: return None
        b = int(self.p[1]); self.q.append(x / np.sqrt(1 + .19 * self.R)); self.T.append(t); self.c += 1
        if len(self.q) > 3 * b: self.q.pop(0); self.T.pop(0)
        if len(self.q) < 2 * b + 6 or self.c % 4: return None
        Z = np.array(self.q); L = 5; H = np.lib.stride_tricks.sliding_window_view(Z, L, 0).reshape(len(Z) - L + 1, -1); P, F = H[:-b], H[-b + L - 1:]; U = np.linalg.svd(P, full_matrices=False)[2][:3]; V = np.linalg.svd(F, full_matrices=False); s_ = V[1][:3] ** 2 / (V[1][:3] ** 2).sum(); v = float((s_ * (1 - ((U @ V[2][:3].T) ** 2).sum(0))).sum()); return self.T[-b] if v > self.p[0] else None
class Checkerboard(Win):
    """Checkerboard novelty (Foote 2000, music): the self-similarity picture is compared with a checkerboard, b frames after the border"""
    def step(self, t, x, w):
        if w < HEARD: return None
        b = int(self.p[1]); self.q.append(x / np.sqrt(1 + .19 * self.R)); self.T.append(t); self.c += 1
        if len(self.q) > 2 * b: self.q.pop(0); self.T.pop(0)
        if len(self.q) < 2 * b or self.c % 3: return None
        Z = np.array(self.q); C = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + .5); S = C @ C.T; g = np.exp(-.5 * ((np.arange(2 * b) - b + .5) / (.5 * b)) ** 2); s_ = np.sign(np.arange(2 * b) - b + .5); return self.T[b] if float((g * s_) @ S @ (g * s_) / (g.sum() ** 2)) > self.p[0] else None
# =============== classic control charts and sequential tests ======================================================================
class AdaptiveCusum(Votes):
    """Adaptive CUSUM (Sparks 2000): the size of the change that is looked for is estimated on the way. p: votes, smallest shift"""
    def begin(self): self.need = self.p[0]; self.m = 0.; self.e = 0.
    def score(self, x, w, calm):
        x = x / np.sqrt(1 + self.R)
        if self.k <= 20: self.m = self.m + (x - self.m) / self.k; return None
        self.e = .9 * self.e + .1 * (x - self.m); d = np.sign(self.e) * np.maximum(np.abs(self.e), self.p[1]); 
        if calm: self.m += .01 * (x - self.m)
        return float((d * (x - self.m) - d * d / 2).mean())
class EDetector(Votes):
    """e-detector (Shin, Ramdas & Rinaldo 2022): bets that a bounded strangeness is above its usual average; the winnings are the alarm"""
    def begin(self): self.H = []; self.need = self.p[0]; self.m = 0.; self.v = 0.
    def score(self, x, w, calm):
        x = x / np.sqrt(1 + self.R); s_ = 0. if self.k == 1 else float(((x - self.m) ** 2).mean()); s_ = s_ / (1 + s_)
        if self.k <= 25: self.m = self.m + (x - self.m) / self.k; self.H.append(s_); return None
        mu = float(np.mean(self.H)) + self.p[1]
        if calm: self.m = self.m + .01 * (x - self.m); self.H = (self.H + [s_])[-150:]
        return math.log(max(1 + min(.9 / max(mu, .05), 2.) * (s_ - mu), .05))
class RobustBocpd:
    """Robust Bayesian change points (Knoblauch 2018, beta divergence): one wild frame cannot fake a border. p: hazard, beta"""
    memory = None
    def __init__(self, noise, between, p): self.p = p; self.u = np.sqrt(1 + .19 * np.asarray(noise)); self.start()
    def start(self): self.L = np.zeros(1); self.n = np.zeros(1); self.m = np.zeros((1, self.u.size)); self.T = []; self.e = None
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        x = x / self.u; self.e = x if self.e is None else self.e + .3 * (x - self.e); x = self.e; self.T.append(t); v = 1. + 1 / (self.n + .3); q = ((x - self.m) ** 2).mean(1) / v; be = self.p["beta"]; l = (np.exp(-be * q / 2) - 1) / be * 1. - .5 * np.log(v); h = 1 / self.p["hazard"]; L = self.L + l * self.p["evidence"]; top = L.max(); new = top + math.log(h) + math.log(np.exp(L - top).sum()) - .5 * self.p["evidence"]; self.m = np.vstack([np.zeros(x.size) + x, self.m + (x - self.m) / (self.n[:, None] + 1)]); self.n = np.r_[1., self.n + 1]; self.L = np.r_[new, L + math.log(1 - h)]
        if len(self.L) > 160: k = np.r_[np.argsort(-self.L[:-1])[:150], len(self.L) - 1]; k.sort(); self.L, self.n, self.m = self.L[k], self.n[k], self.m[k]
        self.L -= self.L.max(); r = int(self.n[self.L.argmax()]); return self.T[-r] if len(self.T) > 25 and 8 <= r < len(self.T) - 12 else None
class SequentialRanks(Votes):
    """CUSUM of sequential ranks (McDonald 1990): where does each frame rank among all before? p: votes, slack"""
    def begin(self): self.need = self.p[0]; self.Z = []; self.C = None
    def step(self, t, x, w):
        if w < HEARD: return None
        self.k += 1; g = self.score(x, w, True)
        if g is None or g < .35 * self.need: self.calm = t; return None
        return self.calm if g > self.need else None
    def score(self, x, w, calm):
        x = x / np.sqrt(1 + self.R); self.Z.append(x)
        if self.k <= 15: return None
        Z = np.array(self.Z[-250:-1]); u = ((Z < x).mean(0) - .5) * np.sqrt(12); self.C = np.zeros((2, x.size)) if self.C is None else self.C; self.C = np.maximum(self.C + np.array([u, -u]) - self.p[1], 0); return float(np.sort(self.C.max(0))[-3:].mean())
class SpatialSign:
    """Multivariate sign EWMA (Zou & Tsung 2011): only the direction of each deviation counts. p: limit, smoothing"""
    memory = None
    def __init__(self, noise, between, p): self.u = np.sqrt(1 + .19 * np.asarray(noise)); self.p = p; self.start()
    def start(self): self.m = None; self.z = 0.; self.k = 0; self.calm = 0
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        x = x / self.u; self.k += 1; self.m = x if self.m is None else self.m; d = x - self.m; s_ = d / (np.linalg.norm(d) + 1e-6); self.m = self.m + max(.6 / np.sqrt(self.k), .03) * s_ * (self.k > 1)
        if self.k < 20: self.calm = t; return None
        l = self.p["smooth"]; self.z = (1 - l) * self.z + l * s_; v = float(np.linalg.norm(self.z)) * np.sqrt((2 - l) / l)
        if v < .5 * self.p["limit"]: self.calm = t
        return self.calm if v > self.p["limit"] else None
class DepthChart(Votes):
    """Data depth chart (Liu 1995): how deep inside the cloud of old frames is the new one? (random projections). p: votes, slack"""
    def begin(self): self.need = self.p[0]; self.Z = []; self.V = np.random.RandomState(0).randn(self.R.size, 25)
    def score(self, x, w, calm):
        z = (x / np.sqrt(1 + self.R)) @ self.V
        if self.k <= 25: self.Z.append(z); return None
        Z = np.array(self.Z); m = np.median(Z, 0); o = float((np.abs(z - m) / (1.48 * np.median(np.abs(Z - m), 0) + .3)).max())
        if calm: self.Z = (self.Z + [z])[-120:]
        return 3 * (o / (1 + o)) - self.p[1]
class WesternElectric:
    """Western Electric rules (1956) for the newest smoothed frames: 1 of 1 beyond 3, 2 of 3 beyond 2, 4 of 5 beyond 1, 8 on one side"""
    memory = None
    def __init__(self, noise, between, p): self.u = np.sqrt(1 + .19 * np.asarray(noise)); self.p = p; self.start()
    def start(self): self.Q = []; self.H = []; self.b = []; self.T = []
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        self.b.append(x / self.u); self.T.append(t); g = int(self.p["group"])
        if len(self.b) % g: return None
        y = np.mean(self.b[-g:], 0); self.H.append(y)
        if len(self.H) < 6: return None
        base = np.array(self.H[:-1][:40]) if len(self.H) < 14 else np.array(self.H[:-8][-60:]); z = np.array(self.H[-8:]); z = (z - base.mean(0)) / (base.std(0) + .25) / self.p["sigma"]; A = np.abs(z); s_ = np.sign(z); r = np.zeros(z.shape[1], bool); r |= A[-1] > 3
        for n, k, l in ((3, 2, 2.), (5, 4, 1.), (8, 8, 0.)):
            if len(z) >= n and len(self.H) >= 14: r |= ((z[-n:] > l).sum(0) >= k) | ((z[-n:] < -l).sum(0) >= k)
        return self.T[-g * 2] if r.sum() >= self.p["rows"] else None
class Trigg:
    """Trigg's tracking signal (1964): the smoothed error divided by the smoothed size of the error. p: limit, smoothing"""
    memory = None
    def __init__(self, noise, between, p): self.u = np.sqrt(1 + .19 * np.asarray(noise)); self.p = p; self.start()
    def start(self): self.m = None; self.E = 0.; self.A = 1e-3; self.k = 0; self.calm = 0
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        x = x / self.u; self.k += 1; self.m = x if self.m is None else self.m; e = x - self.m; self.m = self.m + max(1 / self.k, .01) * e; a = self.p["smooth"]; self.E = (1 - a) * self.E + a * e; self.A = (1 - a) * self.A + a * np.abs(e)
        if self.k < 25: self.calm = t; return None
        v = float(np.sqrt(((self.E / self.A) ** 2).mean()))
        if v < .6 * self.p["limit"]: self.calm = t
        return self.calm if v > self.p["limit"] else None
class Mosum(Votes):
    """MOSUM (Bauer & Hackl 1978): the sum over the newest b frames leaves its corridor. p: limit, b"""
    def begin(self): self.need = 1e9; self.Z = []; self.T = []
    def step(self, t, x, w):
        if w < HEARD: return None
        b = int(self.p[1]); self.Z.append(x / np.sqrt(1 + .19 * self.R)); self.T.append(t); n = len(self.Z)
        if n < b + 20 or n % 2: return None
        Z = np.array(self.Z[-400:]); a, c = Z[:-b], Z[-b:]; v = np.abs(c.mean(0) - a.mean(0)) / (a.std(0) + .3) * np.sqrt(b / 6); return self.T[-b] if float(np.sqrt((v * v).mean())) > self.p[0] else None
class Spot(Votes):
    """SPOT (Siffer 2017): extreme value theory says how strange "too strange" is. p: votes, log10 of the allowed risk"""
    def begin(self): self.need = self.p[0]; self.m = 0.; self.H = []; self.e = None
    def score(self, x, w, calm):
        x = x / np.sqrt(1 + .19 * self.R); self.e = x if self.e is None else self.e + .3 * (x - self.e); s_ = float(((self.e - self.m) ** 2).mean()) if self.k > 1 else 0.
        if self.k <= 30: self.m = self.m + (self.e - self.m) / self.k; self.H.append(s_); return None
        H = np.array(self.H); t = np.quantile(H, .85); y = H[H > t] - t; m, v = y.mean() + 1e-3, y.var() + 1e-4; g = .5 * (1 - m * m / v); s2 = .5 * m * (m * m / v + 1); g = min(max(g, -.4), .4); r = 10 ** -self.p[1] / .15; z = t + (s2 / g * (r ** -g - 1) if abs(g) > 1e-3 else -s2 * math.log(r))
        if calm: self.H = (self.H + [s_])[-200:]; self.m = self.m + .01 * (self.e - self.m)
        return 1. if s_ > z else -.5
class Surprise(Votes):
    """Bayesian surprise (Itti & Baldi 2005, human attention): how much does a sound change the belief about the layer? p: votes, times"""
    def begin(self): self.need = self.p[0]; self.a = np.full(self.R.size, 1.); self.b = np.full(self.R.size, 1.); self.m = None; self.u = None
    def score(self, x, w, calm):
        x = x / np.sqrt(1 + self.R); f = .97
        if self.m is None: self.m = x.copy(); self.n = 1.; return None
        n1 = f * self.n + 1; m1 = (f * self.n * self.m + x) / n1; a1 = f * self.a + .5; b1 = f * self.b + .5 * f * self.n / n1 * (x - self.m) ** 2; q = b1 / a1; v = self.b / self.a; s_ = float((.5 * ((m1 - self.m) ** 2 * n1 / (v + .1)) + .5 * (q / v - 1 - np.log(q / v)).clip(0)).mean()); self.n, self.m, self.a, self.b = n1, m1, a1, b1
        if self.k <= 25: self.u = s_ if self.u is None else self.u + .15 * (s_ - self.u); return None
        g = s_ / (self.u + .02) - self.p[1]
        if calm: self.u += .02 * (s_ - self.u)
        return min(g, 5.)
# ---- picks from earthquakes and music (they hear the 26 bands of the picture) -------------------------------
class Pick:
    memory = None; alt = None
    def __init__(self, noise, between, p): self.p = p; self.start()
    def start(self): self.k = 0; self.H = []; self.up = False; self.open()
    def open(self): pass
    def border(self, cut): self.start()
    def step(self, t, x, w):
        v = self.value(self.alt[t]); self.k += 1; out = None
        if v is None: return None
        H = np.array(self.H[-150:]) if len(self.H) > 12 else None; self.H.append(v)
        if H is None: return None
        high = v > np.median(H) + self.p["times"] * (np.median(np.abs(H - np.median(H))) * 1.48 + self.floor)
        if high and not self.up and self.k > 20: out = max(0, t - 1)
        self.up = high; return out
class SuperFlux(Pick):
    """SuperFlux (Boeck 2013, music onsets): only energy that is new also compared with the neighboring bands"""
    floor = .3
    def open(self): self.o = []
    def value(self, x): self.o = (self.o + [x])[-4:]; y = self.o[0]; m = np.maximum(np.maximum(np.r_[y[:1], y[:-1]], y), np.r_[y[1:], y[-1:]]); return float(np.maximum(x - m, 0).mean()) if len(self.o) == 4 else None
class HighFrequency(Pick):
    """High-frequency content (Masri 1996): loudness weighted with the pitch"""
    floor = .5
    def open(self): self.o = 0.
    def value(self, x): v = float((x * np.arange(1, 27)).sum() / 351); self.o += .4 * (v - self.o); return self.o
class Baer(Pick):
    """Baer-Kradolfer picker (1987, earthquakes): the fourth power of the envelope against its usual spread"""
    floor = .05
    def open(self): self.o = None; self.a = 1.
    def value(self, x): e = float(np.expm1(x.mean() / 10)); d = 0. if self.o is None else e - self.o; self.o = e; self.a = .98 * self.a + .02 * d * d; c = (e * e + d * d / (self.a + .1)) ** 2; return math.log1p(c)
class KurtosisPicker(Pick):
    """PAI-K (Saragiotis 2002, earthquakes): the kurtosis of the last 0.4 s jumps when something begins"""
    floor = .3
    def open(self): self.o = []
    def value(self, x): self.o = (self.o + [float(np.expm1(x.mean() / 10))])[-40:]; z = np.array(self.o); z = z - z.mean(); return float((z ** 4).mean() / ((z * z).mean() ** 2 + 1e-6)) if len(z) >= 15 else None
# ---- sounds as letters (24 typical sounds, learned without marks) ---------------------------------------------
def letter(C, x): return int(((C - x) ** 2).sum(1).argmin())
class Letters(Votes):
    def __init__(self, noise, between, p): self.C = np.load(os.path.join(CACHE2, "codebook.npy")); super().__init__(noise, between, p)
class Ppm(Letters):
    """Text prediction (PPM, Cleary & Witten 1984): the sound as text; how surprising is the next letter? p: votes, slack"""
    def begin(self): self.need = self.p[0]; self.D = {}; self.s = ""; self.u = None
    def prob(self, c):
        p, miss = 0., 1.
        for o_ in (2, 1, 0):
            d = self.D.get(self.s[-o_:] if o_ else "", None) if len(self.s) >= o_ else None
            if d: n = sum(d.values()); k = len(d); p += miss * d.get(c, 0) / (n + k); miss *= k / (n + k)
        return p + miss / 24
    def score(self, x, w, calm):
        c = chr(65 + letter(self.C, x)); b = -math.log2(self.prob(c)); g = None
        if self.k > 25: g = b - self.u - self.p[1]
        self.u = b if self.u is None else self.u + max(1 / self.k, .02) * (b - self.u) * (calm or self.k <= 25)
        for o_ in (0, 1, 2):
            if len(self.s) >= o_: d = self.D.setdefault(self.s[-o_:] if o_ else "", {}); d[c] = d.get(c, 0) + 1
        self.s = (self.s + c)[-2:]; return g
class LetterWindow(Win):
    def __init__(self, noise, between, p): self.C = np.load(os.path.join(CACHE2, "codebook.npy")); super().__init__(noise, between, p)
    def step(self, t, x, w):
        if w < HEARD: return None
        b = int(self.p[1]); self.q.append(letter(self.C, self.alt[t])); self.T.append(t); self.c += 1; n = len(self.q)
        if n < b + 25 or self.c % 4: return None
        return self.T[-b] if self.far(self.q[:-b][-200:], self.q[-b:]) > self.p[0] else None
class Compression(LetterWindow):
    """Compression distance (Keogh 2004, Cilibrasi 2005): does a zip program save space when old and new are packed together?"""
    def far(self, a, b): z = lambda s_: len(zlib.compress(bytes(65 + q for q in s_), 9)) - 8; a = a[-3 * len(b):]; x, y, xy = z(a), z(b), z(a + b); return (xy - min(x, y)) / max(x, y)
class DMarkov(LetterWindow):
    """D-Markov machine (Ray 2004, machine faults): which sound follows which? The tables of old and new are compared"""
    def far(self, a, b):
        def tab(s_): M_ = np.full((24, 24), .05); np.add.at(M_, (s_[:-1], s_[1:]), 1); q = M_.sum(1) / M_.sum(); return M_ / M_.sum(1, keepdims=True), q
        A, p = tab(np.array(a)); B, q = tab(np.array(b)); return float((q[:, None] * np.abs(A - B)).sum() / 2 + np.abs(p - q).sum() / 2)
class Swab:
    """SWAB (Keogh 2001): straight lines are fitted to the newest sounds; where the best two lines meet and jump is a border. p: limit, frames"""
    memory = None
    def __init__(self, noise, between, p): self.u = np.sqrt(1 + .19 * np.asarray(noise)); self.p = p; self.start()
    def start(self): self.Z = []; self.T = []
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        self.Z.append(x / self.u); self.T.append(t); n = int(self.p["frames"])
        if len(self.Z) > 3 * n: self.Z.pop(0); self.T.pop(0)
        if len(self.Z) < 40 or len(self.Z) % 1 or t % 4: return None
        Z = np.array(self.Z); N = len(Z); i = np.arange(N, dtype=float); C = lambda a: np.r_[np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0)]; c1, ci, cii, cz, ciz, czz = C(np.ones(N)), C(i), C(i * i), C(Z), C(Z * i[:, None]), C((Z * Z).sum(1))
        def err(a, b): k = c1[b] - c1[a]; mi = (ci[b] - ci[a]) / k; mz = (cz[b] - cz[a]) / k[..., None]; sii = cii[b] - cii[a] - k * mi ** 2 + 1e-3; siz = ciz[b] - ciz[a] - (k * mi)[..., None] * mz; return czz[b] - czz[a] - k * (mz ** 2).sum(-1) - (siz ** 2).sum(-1) / (sii + 200)
        g = np.arange(20, N - 12, 3)
        if not len(g): return None
        o_ = np.zeros(len(g), int); e = err(o_, g) + err(g, o_ + N); j = int(e.argmin()); return self.T[g[j]] if (float(err(np.array([0]), np.array([N]))[0]) - e[j]) / Z.shape[1] > self.p["limit"] else None
class Mddm:
    """MDDM (Pesaranghader 2018): McDiarmid's inequality on the newest answers, new ones count more"""
    def __init__(self, n, d): self.n = int(n); w = 1 + .02 * np.arange(self.n); self.w = w / w.sum(); self.e = math.sqrt((self.w ** 2).sum() / 2 * math.log(1 / d)); self.q = []; self.top = 0.; self.drift_detected = False
    def update(self, x):
        self.q = (self.q + [float(x)])[-self.n:]
        if len(self.q) < self.n: return
        v = float(self.w @ self.q); self.top = max(self.top, v); self.drift_detected = self.top - v >= self.e
class Ftdd:
    """FTDD (Cabral & Barros 2018): Fisher's exact test, newest answers against as many older ones"""
    def __init__(self, n, a): self.n, self.a = int(n), a; self.q = []; self.r = 0; self.k = 0; self.drift_detected = False
    def update(self, x):
        self.q.append(float(x))
        if len(self.q) > self.n: self.r += self.q.pop(0); self.k += 1
        if self.k < 15: return
        from scipy.stats import hypergeom; b = int(sum(self.q)); a = int(round(self.r / self.k * self.n)); self.drift_detected = b > a and hypergeom.sf(b - 1, 2 * self.n, a + b, self.n) < self.a
class Wstd:
    """WSTD (Barros 2018): Wilcoxon rank sum test on the errors, newest against older ones"""
    def __init__(self, n, z): self.n, self.z = int(n), z; self.q = []; self.o = []; self.drift_detected = False
    def update(self, x):
        self.q.append(float(x))
        if len(self.q) > self.n: self.o = (self.o + [self.q.pop(0)])[-200:]
        m, n = len(self.o), len(self.q)
        if m < 15: return
        N = m + n; one = sum(self.o) + sum(self.q); zero = N - one; r = sum(self.q) * (zero + (one + 1) / 2) + (n - sum(self.q)) * (zero + 1) / 2; v = m * n / 12 * ((N + 1) - (one ** 3 - one + zero ** 3 - zero) / (N * (N - 1))); self.drift_detected = v > 0 and (r - n * (N + 1) / 2) / math.sqrt(v) > self.z
# =============== strangeness detectors ==========================================================================================
class Seldom:
    """a slow model is asked every 4th frame only"""
    def __init__(self, m): self.m = m; self.k = 0; self.v = np.nan
    def ask(self, x):
        if self.k % 4 == 0 or not np.isfinite(self.v): self.v = self.m.ask(x)
        self.k += 1; return self.v
    def learn(self, x): self.m.learn(x)
class NegativeSelection:
    """Negative selection (Forrest 1994, artificial immune system): random detectors that never met the normal sound; a match is a foreign body"""
    def __init__(self, p, d): r = np.random.RandomState(0); n = 400; self.p = p; self.S = []; self.J = np.array([r.permutation(d)[:2] for _ in range(n)]); self.D = r.uniform(-5, 5, (n, 2)); self.m = None
    def ask(self, x):
        if len(self.S) < 20: return np.nan
        if self.m is None or self.new: S = np.array(self.S); self.m = S[:20].mean(0); self.rad = self.p["radius"] * np.sqrt(((S[:, self.J] - self.m[self.J] - self.D) ** 2).sum(2)).min(0); self.new = False
        return float((np.sqrt(((x[self.J] - self.m[self.J] - self.D) ** 2).sum(1)) < self.rad).mean() * 20)
    def learn(self, x): self.S = (self.S + [x])[-100:]; self.new = len(self.S) % 5 == 0 or len(self.S) == 100
class Wisard:
    """WiSARD (Aleksander 1984, network without weights): the sound is written as bits; small memories know which bit patterns occurred"""
    def __init__(self, p, d): r = np.random.RandomState(0); self.g = np.linspace(-4, 4, int(p["levels"])); n = d * len(self.g); n_ = 6; self.P = r.permutation(n)[:n // n_ * n_].reshape(-1, n_); self.M = [dict() for _ in self.P]; self.k = 0; self.c = None
    def bits(self, x): self.c = x.copy() if self.c is None else self.c; b = ((x - self.c)[:, None] > self.g).ravel(); return [bytes(b[q]) for q in self.P]
    def ask(self, x):
        if self.k < 5: return np.nan
        return float(np.mean([math.exp(-m.get(b, 0.)) for m, b in zip(self.M, self.bits(x))]))
    def learn(self, x):
        self.k += 1
        for m, b in zip(self.M, self.bits(x)): m[b] = m.get(b, 0.) + 1
class IncrementalLof:
    """Incremental local outlier factor (Pokrajac 2007): is it lonelier here than at its neighbors?"""
    def __init__(self, p, d): self.k = int(p["k"]); self.X = []
    def ask(self, x):
        k = self.k
        if len(self.X) < k + 8: return np.nan
        X = np.array(self.X); D = np.sqrt(sq(X, X)); np.fill_diagonal(D, np.inf); N = np.argpartition(D, k, 1)[:, :k]; kd = np.partition(D, k - 1, 1)[:, k - 1]; l = 1 / (np.maximum(np.take_along_axis(D, N, 1), kd[N]).mean(1) + .05); d = np.sqrt(((X - x) ** 2).sum(1)); n = np.argpartition(d, k)[:k]; return float(l[n].mean() * (np.maximum(d[n], kd[n]).mean() + .05))
    def learn(self, x): self.X = (self.X + [x])[-90:]
class Sdo:
    """SDOstream (Hartl 2020): a few observers watch; who is far from its nearest active observers is strange"""
    def __init__(self, p, d): self.p = p; self.r = np.random.RandomState(0); self.O = np.zeros((0, d)); self.a = np.zeros(0); self.k = 0
    def ask(self, x):
        if len(self.O) < 8: return np.nan
        on = self.a >= np.quantile(self.a, .3); return float(np.median(np.sort(np.sqrt(((self.O[on] - x) ** 2).sum(1)))[:int(self.p["near"])]))
    def learn(self, x):
        self.k += 1; self.a = self.a * .985
        if len(self.O): i = np.argsort(((self.O - x) ** 2).sum(1))[:int(self.p["near"])]; self.a[i] += 1
        if len(self.O) < 12: self.O = np.vstack([self.O, x]); self.a = np.r_[self.a, 1.]
        elif self.r.rand() < 25 / max(self.k, 25) * .5:
            if len(self.O) < 40: self.O = np.vstack([self.O, x]); self.a = np.r_[self.a, 1.]
            else: j = int(self.a.argmin()); self.O[j] = x; self.a[j] = 1.
# =============== clustering frame by frame =======================================================================================
class Classit(Neighbours):
    """COBWEB / CLASSIT (Fisher 1987, Gennari 1989): joins or founds a category, whichever makes the categories more useful"""
    def start(self): self.S = np.zeros((0, 7)); self.g = [0., 0., 0.]
    def use(self, N, S2):
        ac = self.p["acuity"]; n = N.sum(); m = self.g[1] / self.g[0]; sd = np.sqrt(np.maximum(self.g[2] / self.g[0] - m * m, 0) + ac ** 2); return float(((N / n)[:, None] * (1 / np.sqrt(S2 + ac ** 2) - 1 / sd)).sum() / len(N))
    def learn(self, y, w, pop):
        self.g = [self.g[0] + 1, self.g[1] + y, self.g[2] + y * y]
        if not len(self.C): self.S = np.zeros((1, y.size)); return self.new(y)
        i = int(((self.C - y) ** 2).sum(1).argmin()); N = self.n.copy(); S2 = self.S / N[:, None]; a = N.copy(); a[i] += 1; d = y - self.C[i]; s_ = self.S[i] + d * d * N[i] / (N[i] + 1); A2 = S2.copy(); A2[i] = s_ / a[i]
        if len(N) < 8 and self.use(np.r_[N, 1.], np.vstack([S2, np.zeros(y.size)])) > self.use(a, A2): self.S = np.vstack([self.S, np.zeros(y.size)]); return self.new(y)
        self.S[i] = s_; self.n[i] += 1; self.C[i] += d / self.n[i]; return i
class MacQueen(Neighbours):
    """MacQueen's original k-means (1967) with "coarsening" and "refinement": near centers melt, a far sound founds one"""
    def start(self): self.id = []; self.c = 0
    def learn(self, y, w, pop):
        if len(self.C):
            i = int(((self.C - y) ** 2).sum(1).argmin()); d = math.sqrt(((self.C[i] - y) ** 2).sum())
            if d <= self.p["refine"] or len(self.C) >= 8:
                self.n[i] += 1; self.C[i] += (y - self.C[i]) / self.n[i]
                if len(self.C) > 1:
                    D = np.sqrt(((self.C - self.C[i]) ** 2).sum(1)); D[i] = 9e9; j = int(D.argmin())
                    if D[j] < self.p["refine"] * self.p["coarse"]: a, b = (i, j) if self.n[i] >= self.n[j] else (j, i); self.C[a] = (self.C[a] * self.n[a] + self.C[b] * self.n[b]) / (self.n[a] + self.n[b]); self.n[a] += self.n[b]; k = self.id[a]; self.C = np.delete(self.C, b, 0); self.n = np.delete(self.n, b); self.id.pop(b); return k
                return self.id[i]
        self.new(y); self.id.append(self.c); self.c += 1; return self.id[-1]
class AddC(Neighbours):
    """AddC (Guedalia 1999): every sound founds a center; then the two nearest centers melt. Small centers are ignored"""
    def learn(self, y, w, pop):
        K = int(self.p["kmax"])
        if len(self.C): i = int(((self.C - y) ** 2).sum(1).argmin()); self.n[i] += 1; self.C[i] += (y - self.C[i]) / self.n[i]
        if len(self.C) == K:
            D = sq(self.C, self.C) * (self.n[:, None] * self.n[None] / (self.n[:, None] + self.n[None])); np.fill_diagonal(D, 9e9); a, b = np.unravel_index(D.argmin(), D.shape); a, b = (a, b) if self.n[a] >= self.n[b] else (b, a); self.C[a] = (self.C[a] * self.n[a] + self.C[b] * self.n[b]) / (self.n[a] + self.n[b]); self.n[a] += self.n[b]; self.C[b] = y; self.n[b] = 0.5
        else: self.new(y); self.n[-1] = .5
        big = np.flatnonzero(self.n >= min(self.p["small"] * self.n.sum(), self.n.max())); j = big[((self.C[big] - y) ** 2).sum(1).argmin()]; D = np.sqrt(((self.C - self.C[j]) ** 2).sum(1)); near = [q for q in big if D[q] < self.p["join"]]; return int(min(near)) if near else int(j)
class Facility(Neighbours):
    """Online facility location (Meyerson 2001): a new center costs f; far sounds buy one with a matching probability"""
    def start(self): self.r = np.random.RandomState(0)
    def learn(self, y, w, pop):
        if not len(self.C): return self.new(y)
        D = ((self.C - y) ** 2).sum(1); i = int(D.argmin())
        if len(self.C) < 8 and self.r.rand() < D[i] / self.p["cost"]: return self.new(y)
        self.n[i] += 1; self.C[i] += self.p["rate"] * (y - self.C[i]); return i
class Doubling(Neighbours):
    """Doubling algorithm (Charikar 1997, incremental k-center): too many centers -> the radius doubles and near centers melt"""
    def start(self): self.R_ = self.p["radius"]; self.id = []; self.c = 0
    def learn(self, y, w, pop):
        if len(self.C):
            D = np.sqrt(((self.C - y) ** 2).sum(1)); i = int(D.argmin())
            if D[i] <= self.R_: self.n[i] += 1; return self.id[i]
        self.new(y); self.id.append(self.c); self.c += 1
        while len(self.C) > int(self.p["k"]):
            self.R_ *= 1.5; keep = []
            for q in np.argsort(-self.n):
                if all(((self.C[q] - self.C[h]) ** 2).sum() > self.R_ ** 2 for h in keep): keep.append(q)
            keep = sorted(keep); self.C, self.n, self.id = self.C[keep], self.n[keep], [self.id[h] for h in keep]
        return self.id[int(((self.C - y) ** 2).sum(1).argmin())]
class Spectral(Neighbours):
    """Incremental spectral clustering (Ning 2007) on at most 60 representatives; numbers follow the overlap with before"""
    def start(self): self.L = np.zeros(0, int); self.c = 1; self.r = np.random.RandomState(0)
    def learn(self, y, w, pop):
        self.t += 1; i = int(((self.C - y) ** 2).sum(1).argmin()) if len(self.C) else -1
        if i < 0 or ((self.C[i] - y) ** 2).sum() > self.p["fine"] ** 2:
            if len(self.C) >= 60: j = int(self.n.argmin()); self.C[j] = y; self.n[j] = 1; self.L[j] = self.L[i]; i = j
            else: self.new(y); self.L = np.r_[self.L, self.L[i] if i >= 0 else 0]; i = len(self.C) - 1
        else: self.n[i] += 1; self.C[i] += (y - self.C[i]) / min(self.n[i], 50)
        if self.t % 12 == 0 and len(self.C) >= 6:
            S = np.exp(-sq(self.C, self.C) / (2 * self.p["width"] ** 2)); d = S.sum(1); e, V = np.linalg.eigh(S / np.sqrt(d[:, None] * d[None])); e, V = e[::-1], V[:, ::-1]; k = 1 + int((e[1:7] > self.p["gap"]).sum()); U = V[:, :k] / (np.linalg.norm(V[:, :k], axis=1, keepdims=True) + 1e-9); Q = [U[int(self.n.argmax())]]
            while len(Q) < k: Q.append(U[int(np.min([((U - q) ** 2).sum(1) for q in Q], 0).argmax())])
            Q = np.array(Q)
            for _ in range(4): a = sq(U, Q).argmin(1); Q = np.array([U[a == c].mean(0) if (a == c).any() else Q[c] for c in range(k)])
            new = np.zeros(len(a), int); used = set()
            for c in sorted(range(k), key=lambda c: -self.n[a == c].sum()):
                if not (a == c).any(): continue
                v = {l: self.n[(a == c) & (self.L == l)].sum() for l in set(self.L[a == c]) - used}; l = max(v, key=v.get) if v else self.c
                if not v: self.c += 1
                used.add(l); new[a == c] = l
            self.L = new
        return int(self.L[i])
class GaussianArt(Neighbours):
    """Gaussian ART (Williamson 1996): resonance with Gauss clouds; a sound that no cloud expects founds a new one"""
    def start(self): self.V = np.zeros((0, 7))
    def learn(self, y, w, pop):
        g2 = self.p["gamma"] ** 2
        if len(self.C):
            q = ((self.C - y) ** 2 / self.V).sum(1); T_ = -.5 * q - .5 * np.log(self.V).sum(1) + np.log(self.n / self.n.sum())
            for i in np.argsort(-T_):
                if q[i] / y.size < self.p["vigilance"] or len(self.C) >= 8: self.n[i] += 1; e = 1 / min(self.n[i], 200); d = y - self.C[i]; self.C[i] += e * d; self.V[i] = np.maximum((1 - e) * self.V[i] + e * d * (y - self.C[i]), .1 * g2); return int(i)
        self.V = np.vstack([self.V, np.full(y.size, g2)]); return self.new(y)
class Art2a(Neighbours):
    """ART 2-A (Carpenter 1991): resonance by angle, after weak parts are set to zero"""
    def norm(self, y): z = np.r_[np.maximum(y, 0), np.maximum(-y, 0)]; z = z / (np.linalg.norm(z) + 1e-9); z = np.where(z > self.p["theta"], z, 0); return z / (np.linalg.norm(z) + 1e-9)
    def learn(self, y, w, pop):
        z = self.norm(y)
        if len(self.C):
            c = self.C @ z; i = int(c.argmax())
            if c[i] >= self.p["vigilance"] or len(self.C) >= 8: v = self.C[i] + self.p["rate"] * (z - self.C[i]); self.C[i] = v / (np.linalg.norm(v) + 1e-9); return i
        return self.new(z)
class TopoArt:
    """TopoART (Tscherepanow 2010): boxes that grow; boxes that win together are connected to one tissue"""
    def __init__(self, p): self.p = p; self.W_ = np.zeros((0, 14)); self.n = np.zeros(0); self.E = set(); self.t = 0
    def learn(self, y, w, pop):
        from streams import components; z = np.clip((y + 6) / 12, 0, 1); I = np.r_[z, 1 - z]; d = z.size; r = self.p["vigilance"]; self.t += 1
        if len(self.W_):
            m = np.minimum(I, self.W_).sum(1); T_ = m / (.001 + self.W_.sum(1)); ok = [i for i in np.argsort(-T_) if m[i] / d >= r][:2]
        else: ok = []
        if not ok and len(self.W_) < 60: self.W_ = np.vstack([self.W_, I]); self.n = np.r_[self.n, 1.]; i = len(self.n) - 1
        else:
            i = int(ok[0]) if ok else int(m.argmax()); self.W_[i] = np.minimum(I, self.W_[i]) if ok else self.W_[i]; self.n[i] += 1
            if len(ok) > 1: j = int(ok[1]); self.W_[j] = .6 * np.minimum(I, self.W_[j]) + .4 * self.W_[j]; self.E.add((min(i, j), max(i, j)))
        return int(components(len(self.n), np.array([e for e in self.E if min(self.n[e[0]], self.n[e[1]]) >= self.p["least"]]).reshape(-1, 2).astype(np.int64))[i])
class Dignet(Neighbours):
    """DIGNET (Thomopoulos 1995): wells with a depth; the deeper the well, the less it moves; losers become shallower"""
    def learn(self, y, w, pop):
        if len(self.C):
            D = np.sqrt(((self.C - y) ** 2).sum(1)); i = int(D.argmin())
            if D[i] < self.p["width"] or len(self.C) >= 8: self.C[i] += (y - self.C[i]) / (self.n[i] + 1); self.n = np.maximum(self.n - .02, 1.); self.n[i] = min(self.n[i] + 1.02, self.p["deep"]); return i
        return self.new(y)
class Evq(Neighbours):
    """Evolving vector quantization (Lughofer 2008): distance to the edge of a cluster, not to its center, decides"""
    def start(self): self.V = np.zeros((0, 7))
    def learn(self, y, w, pop):
        if len(self.C):
            d = y - self.C; D = np.sqrt((d * d).sum(1)); edge = 1 / np.sqrt((d * d / (D[:, None] ** 2 + 1e-9) / (self.V + .05)).sum(1)); e = np.where(D < edge, 0., D - edge); i = int(np.lexsort((D, e))[0])
            if e[i] < self.p["vigilance"] or len(self.C) >= 8: self.n[i] += 1; a = max(.5 / self.n[i], self.p["rate"]); self.C[i] += a * d[i]; self.V[i] += (d[i] ** 2 - self.V[i]) / min(self.n[i], 100); return i
        self.V = np.vstack([self.V, np.full(y.size, .1)]); return self.new(y)
class EStream(Neighbours):
    """E-Stream (Udommanetanakit 2007): clusters appear, fade, merge and vanish"""
    def start(self): self.V = np.zeros((0, 7)); self.id = []; self.c = 0
    def learn(self, y, w, pop):
        self.n = self.n * (1 - self.p["fade"])
        if len(self.C):
            D = np.sqrt((((self.C - y) ** 2) / (self.V + .1)).mean(1)); i = int(D.argmin())
            if D[i] < self.p["radius"] or len(self.C) >= 8:
                self.n[i] += 1; a = 1 / max(self.n[i], 1.5); d = y - self.C[i]; self.C[i] += a * d; self.V[i] = (1 - a) * self.V[i] + a * d * d
                if len(self.C) > 1:
                    Q = np.sqrt((((self.C - self.C[i]) ** 2) / (self.V + self.V[i] + .1)).mean(1)); Q[i] = 9e9; j = int(Q.argmin())
                    if Q[j] < self.p["merge"]: a_, b = (i, j) if self.id[i] < self.id[j] else (j, i); s_ = self.n[a_] + self.n[b]; self.C[a_] = (self.C[a_] * self.n[a_] + self.C[b] * self.n[b]) / s_; self.V[a_] = (self.V[a_] * self.n[a_] + self.V[b] * self.n[b]) / s_; self.n[a_] = s_; k = self.id[a_]; self.C, self.V, self.n = (np.delete(q, b, 0) for q in (self.C, self.V, self.n)); self.id.pop(b); return k
                return self.id[i]
        self.V = np.vstack([self.V, np.full(y.size, .3)]); self.new(y); self.id.append(self.c); self.c += 1; return self.id[-1]
class Codas:
    """CODAS (Hyde & Angelov 2015): micro-clusters of fixed radius; dense ones whose cores touch are one tissue of any shape"""
    def __init__(self, p): self.p = p; self.C = np.zeros((0, 7)); self.n = np.zeros(0)
    def learn(self, y, w, pop):
        from streams import components; r = self.p["radius"]
        if len(self.C):
            D = np.sqrt(((self.C - y) ** 2).sum(1)); i = int(D.argmin())
        if not len(self.C) or (D[i] > r and len(self.C) < 80): self.C = np.vstack([self.C, y]); self.n = np.r_[self.n, 1.]; i = len(self.n) - 1
        else:
            self.n[i] += 1
            if D[i] > r / 2: self.C[i] += (y - self.C[i]) / self.n[i]
        thick = self.n >= self.p["dense"]
        if not thick.any(): return None
        E = np.sqrt(sq(self.C, self.C)); L = components(len(self.n), np.argwhere(np.triu((E < 1.5 * r) & thick[:, None] & thick[None], 1)).astype(np.int64)); return int(L[i]) if thick[i] else int(L[np.where(thick, E[i], 9e9).argmin()])
class AiNet:
    """aiNet (de Castro 2001, artificial immune network): cells are cloned toward the sound, too similar cells are suppressed; linked cells = tissue"""
    def __init__(self, p): self.p = p; self.C = np.zeros((0, 7)); self.a = np.zeros(0); self.r = np.random.RandomState(0); self.L = None; self.t = 0
    def learn(self, y, w, pop):
        from streams import components; self.t += 1; s_ = self.p["suppress"]
        if len(self.C): D = np.sqrt(((self.C - y) ** 2).sum(1)); i = int(D.argmin()); self.a *= .997; self.a[i] += 1; self.C[i] += .1 * (y - self.C[i])
        if not len(self.C) or D[i] > s_: self.C = np.vstack([self.C, y]); self.a = np.r_[self.a, 1.]; i = len(self.a) - 1
        if len(self.C) > 50: j = int(self.a.argmin()); self.C = np.delete(self.C, j, 0); self.a = np.delete(self.a, j); i = int(((self.C - y) ** 2).sum(1).argmin())
        strong = self.a > 2; E = np.sqrt(sq(self.C, self.C)); L = components(len(self.a), np.argwhere(np.triu((E < s_ * self.p["link"]) & strong[:, None] & strong[None], 1)).astype(np.int64)); return int(L[i]) if strong[i] else None
class SpikeNet(Neighbours):
    """Evolving spiking network (Kasabov 2007): strong inputs fire first, and only the order counts"""
    def code(self, y): g = np.linspace(-3, 3, 5); f = np.exp(-.5 * ((y[:, None] - g) / .9) ** 2).ravel(); o_ = np.argsort(-f); z = np.zeros(f.size); z[o_] = self.p["mod"] ** np.arange(f.size); return z / np.linalg.norm(z)
    def learn(self, y, w, pop):
        z = self.code(y)
        if len(self.C):
            c = self.C @ z / (np.linalg.norm(self.C, axis=1) + 1e-9); i = int(c.argmax())
            if c[i] > self.p["same"] or len(self.C) >= 8: self.n[i] += 1; self.C[i] += (z - self.C[i]) / min(self.n[i], 100); return i
        return self.new(z)
class Perch:
    """Online hierarchical clustering (after PERCH, Kobren 2017): a tree that is rotated when a neighbor fits better; cut at a distance"""
    def __init__(self, p): self.p = p; self.C = np.zeros((0, 7)); self.n = np.zeros(0); self.L = np.zeros(0, int); self.c = 0; self.t = 0
    def learn(self, y, w, pop):
        self.t += 1
        if len(self.C): D = ((self.C - y) ** 2).sum(1); i = int(D.argmin())
        if len(self.C) and (D[i] < .16 or len(self.C) >= 50): self.n[i] += 1; self.C[i] += (y - self.C[i]) / self.n[i]
        else: l = self.L[i] if len(self.C) else 0; self.C = np.vstack([self.C, y]); self.n = np.r_[self.n, 1.]; self.L = np.r_[self.L, l]; i = len(self.n) - 1
        if self.t % 10 == 0 and len(self.C) > 2:
            from scipy.cluster.hierarchy import linkage, fcluster; g = fcluster(linkage(self.C, "average"), self.p["cut"], "distance"); new = np.zeros(len(g), int); used = set()
            for c in sorted(set(g), key=lambda c: -self.n[g == c].sum()):
                v = {l: self.n[(g == c) & (self.L == l)].sum() for l in set(self.L[g == c]) - used}
                if v: l = max(v, key=v.get)
                else: self.c += 1; l = self.c
                used.add(l); new[g == c] = l
            self.L = new
        return int(self.L[i])
# =============== the list ==========================================================================================================
FR = W(30, 12, 50); wn = lambda c, a, b, m, fr=FR: (V(c, "limit", "frames"), {"limit": R(m, a, b), "frames": fr}, OWN); vo = lambda c, a, b, m, sl: (V(c, "votes", "slack"), {"votes": R(m, a, b), "slack": sl}, OWN)
class _Alt:                                       # these hear the picture (26 bands)
    pass
NICHE = {
 "HDDDM (Hellinger)": wn(Hdddm, 1., 8., 3.), "kdq-tree": wn(KdqTree, .15, 2.5, .7), "PCA-CD": wn(PcaCd, .2, .85, .5), "QuantTree": wn(QuantTree, 1., 12., 3.5), "OCDD (one-class judge)": wn(Ocdd, .2, 1.1, .6),
 "NN-DVI": wn(NnDvi, .35, .95, .65), "LSDD": wn(Lsdd, .02, .6, .12), "RuLSIF": wn(Rulsif, .1, 4., .8), "SPLL": wn(Spll, .3, 8., 1.5), "Friedman-Rafsky tree test": wn(FriedmanRafsky, 2., 8., 4.5), "Neighbor graph test": wn(KnnGraph, .15, .75, .45),
 "Sinkhorn distance": wn(Sinkhorn, .2, 4., 1.), "Riemannian covariance distance": wn(Riemann, 1.5, 8., 3.5), "KL2 (Siegler)": wn(Kl2, .5, 12., 2.5), "Cucconi rank test": wn(Cucconi, 1., 15., 4.), "Baumgartner-Weiss-Schindler test": wn(Bws, 1.5, 25., 6.),
 "Kuiper test": wn(Kuiper, 1.2, 4., 2.), "Anderson-Darling test": wn(AndersonDarling, 1.5, 25., 6.), "Dynamic mode decomposition": wn(Dmd, 1.1, 6., 2.), "Singular spectrum transformation": wn(Sst, .03, .7, .2, W(25, 12, 45)), "Checkerboard novelty (Foote)": wn(Checkerboard, .02, .4, .12, W(30, 12, 50)),
 "MMDEW": (lambda no, be, p: Mmdew(no, be, p), {"limit": R(1.5, .3, 6.), "width": R(3., 1., 8.)}, OWN),
 "Adaptive CUSUM (Sparks)": vo(AdaptiveCusum, 3., 60., 12., R(.6, .2, 2.)), "e-detector": vo(EDetector, 2., 40., 8., R(.05, .01, .3)), "Sequential ranks CUSUM": vo(SequentialRanks, 5., 80., 20., R(.5, .1, 1.2)), "Data depth chart": vo(DepthChart, 5., 80., 20., R(2., 1.3, 2.7)),
 "SPOT (extreme values)": vo(Spot, 4., 60., 15., R(3., 1.2, 8.)), "Bayesian surprise": vo(Surprise, 5., 80., 20., R(1.6, 1.05, 4.)), "MOSUM": wn(Mosum, .8, 5., 2.),
 "Robust Bayesian change points": (lambda no, be, p: RobustBocpd(no, be, p), {"hazard": R(1e3, 30., 1e6), "beta": R(.3, .05, 2.), "evidence": R(2., .5, 7.)}, OWN),
 "Multivariate sign chart": (lambda no, be, p: SpatialSign(no, be, p), {"limit": R(3.5, 1.5, 7.), "smooth": R(.06, .02, .3)}, OWN),
 "Western Electric rules": (lambda no, be, p: WesternElectric(no, be, p), {"group": W(8, 3, 15), "sigma": R(1., .5, 3.), "rows": W(2, 1, 5)}, OWN),
 "Trigg's tracking signal": (lambda no, be, p: Trigg(no, be, p), {"limit": R(.55, .25, .9), "smooth": R(.05, .015, .2)}, OWN),
 "SWAB (straight lines)": (lambda no, be, p: Swab(no, be, p), {"limit": R(20., 4., 90.), "frames": W(70, 30, 130)}, OWN),
 "SuperFlux": (lambda no, be, p: SuperFlux(no, be, p), {"times": R(6., 2., 40.)}, OWN), "High-frequency content": (lambda no, be, p: HighFrequency(no, be, p), {"times": R(4., 1.5, 30.)}, OWN),
 "Baer-Kradolfer picker": (lambda no, be, p: Baer(no, be, p), {"times": R(4., 1.5, 30.)}, OWN), "Kurtosis picker (PAI-K)": (lambda no, be, p: KurtosisPicker(no, be, p), {"times": R(4., 1.5, 30.)}, OWN),
 "Text prediction (PPM)": vo(Ppm, 8., 150., 35., R(.6, .1, 2.)), "Compression distance": wn(Compression, .5, 1.1, .85, W(35, 20, 60)), "D-Markov machine": wn(DMarkov, .5, 1.7, 1.1, W(35, 20, 60)),
 "MDDM": (errors(lambda p: Mddm(p["window"], p["conf"]), right=True), {"window": W(30, 12, 60), "conf": R(1e-4, 1e-12, .1), "times": R(2., 1.1, 5.), "back": BACK}, OWN),
 "FTDD (Fisher's exact test)": (errors(lambda p: Ftdd(p["window"], p["conf"])), {"window": W(30, 12, 60), "conf": R(1e-4, 1e-10, .05), "times": R(2., 1.1, 5.), "back": BACK}, OWN),
 "WSTD (Wilcoxon)": (errors(lambda p: Wstd(p["window"], p["limit"])), {"window": W(25, 10, 50), "limit": R(3.5, 1.5, 9.), "times": R(2., 1.1, 5.), "back": BACK}, OWN),
 "KitNET": (strange(_ps("KitNet", max_size_ae=lambda p, d: 4, grace_feature_mapping=lambda p, d: 10, grace_anomaly_detector=lambda p, d: 10, learning_rate=lambda p, d: p["rate"], hidden_ratio=lambda p, d: .6)), {**SV, "rate": R(.1, .02, .4)}, "pysad"),
 "Exact-STORM": (strange(_ps("ExactStorm", window_size=lambda p, d: 100, max_radius=lambda p, d: p["radius"])), {**SV, "radius": R(2., .7, 5.)}, "pysad"),
 "Negative selection (immune)": (strange(lambda p, d: NegativeSelection(p, d)), {**SV, "radius": (.8, .4, 1., lin)}, OWN), "WiSARD (no weights)": (strange(lambda p, d: Wisard(p, d)), {**SV, "levels": W(12, 6, 24)}, OWN),
 "Incremental LOF": (strange(lambda p, d: IncrementalLof(p, d)), {**SV, "k": W(8, 4, 20)}, OWN), "SDOstream": (strange(lambda p, d: Sdo(p, d)), {**SV, "near": W(3, 1, 7)}, OWN)}
PICTURE = {"SuperFlux", "High-frequency content", "Baer-Kradolfer picker", "Kurtosis picker (PAI-K)", "Text prediction (PPM)", "Compression distance", "D-Markov machine"}
CLUSTER = {
 "COBWEB / CLASSIT": (Classit, {"acuity": R(1., .3, 3.)}, OWN), "MacQueen's k-means (1967)": (MacQueen, {"refine": R(1.8, .6, 4.), "coarse": (.6, .2, 1., lin)}, OWN), "AddC": (AddC, {"kmax": W(10, 4, 20), "small": R(.05, .01, .2), "join": R(1.2, .4, 3.)}, OWN),
 "Online facility location": (Facility, {"cost": R(60., 6., 900.), "rate": R(.03, .005, .2)}, OWN), "Doubling algorithm": (Doubling, {"radius": R(1.5, .4, 4.), "k": W(4, 2, 8)}, OWN), "Incremental spectral clustering": (Spectral, {"fine": R(.4, .15, .9), "width": R(1., .3, 2.5), "gap": (.85, .5, .995, lin)}, OWN),
 "Gaussian ART": (GaussianArt, {"gamma": R(1., .3, 3.), "vigilance": R(3., 1., 12.)}, OWN), "ART 2-A": (Art2a, {"vigilance": (.6, .1, .97, lin), "theta": R(.1, .01, .3), "rate": R(.03, .005, .2)}, OWN), "TopoART": (TopoArt, {"vigilance": (.9, .7, .98, lin), "least": W(4, 1, 12)}, OWN),
 "DIGNET": (Dignet, {"width": R(1.8, .6, 4.), "deep": R(100., 10., 1000.)}, OWN), "Evolving vector quantization": (Evq, {"vigilance": R(1.2, .3, 4.), "rate": R(.01, .001, .1)}, OWN), "E-Stream": (EStream, {"radius": R(2., .8, 6.), "fade": R(.002, .0002, .02), "merge": R(.5, .1, 1.5)}, OWN),
 "CODAS": (Codas, {"radius": R(.7, .25, 2.), "dense": W(4, 2, 15)}, OWN), "Immune network (aiNet)": (AiNet, {"suppress": R(.6, .2, 1.5), "link": (1.5, 1., 2.5, lin)}, OWN), "Spiking network (eSNN)": (SpikeNet, {"mod": (.9, .7, .99, lin), "same": (.8, .4, .99, lin)}, OWN), "Online hierarchy (PERCH)": (Perch, {"cut": R(1.6, .5, 4.)}, OWN)}

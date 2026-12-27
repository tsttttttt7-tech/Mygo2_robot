"""Online classifiers: they learn from marked examples, one after the other, and then name the sound.
Own ones: learn(x, y) and which(x) -> class. x: numbers in units of their spread. y: 0 .. K-1."""
import numpy as np, math, warnings
warnings.filterwarnings("ignore")
def softmax(z): z = z - z.max(); e = np.exp(z); return e / e.sum()
class Own:
    def __init__(self, p, d, K): self.p, self.d, self.K = p, d, K; self.r = np.random.RandomState(0); self.seen = np.zeros(K); self.start()
    def start(self): pass
    def which(self, x): s = np.asarray(self.value(x), float); s = np.where(self.seen > 0, s, -np.inf); return int(np.argmax(s))
# --- statistics of the classes -----------------------------------------------------------------
class Ncm(Own):
    """Nearest class mean"""
    def start(self): self.M = np.zeros((self.K, self.d))
    def learn(self, x, y): self.seen[y] += 1; self.M[y] += (x - self.M[y]) / self.seen[y]
    def value(self, x): return -((self.M - x) ** 2).sum(1)
class Lda(Own):
    """Linear discriminant analysis, updated sample by sample (one covariance for all). p: shrink"""
    def start(self): self.M = np.zeros((self.K, self.d)); self.S = np.zeros((self.d, self.d)); self.n = 0; self.W = None
    def learn(self, x, y): self.seen[y] += 1; self.n += 1; g = x - self.M[y]; self.M[y] += g / self.seen[y]; self.S += np.outer(g, x - self.M[y]); self.W = None
    def value(self, x):
        if self.W is None: S = self.S / max(self.n - (self.seen > 0).sum(), 1); a = self.p["shrink"]; S = (1 - a) * S + a * np.trace(S) / self.d * np.eye(self.d) + 1e-9 * np.eye(self.d); self.W = np.linalg.solve(S, self.M.T); self.b = -.5 * (self.M * self.W.T).sum(1) + np.log(np.maximum(self.seen, 1e-9) / self.n)
        return x @ self.W + self.b
class Qda(Own):
    """Quadratic discriminant analysis: every class has its own covariance. p: shrink"""
    def start(self): self.M = np.zeros((self.K, self.d)); self.S = np.zeros((self.K, self.d, self.d)); self.W = None
    def learn(self, x, y): self.seen[y] += 1; g = x - self.M[y]; self.M[y] += g / self.seen[y]; self.S[y] += np.outer(g, x - self.M[y]); self.W = None
    def value(self, x):
        if self.W is None:
            a = self.p["shrink"]; self.W = []
            for k in range(self.K): S = self.S[k] / max(self.seen[k] - 1, 1); S = (1 - a) * S + (a * np.trace(S) / self.d + 1e-6) * np.eye(self.d); self.W.append((np.linalg.inv(S), np.linalg.slogdet(S)[1]))
        g = x - self.M; return [-.5 * (g[k] @ self.W[k][0] @ g[k] + self.W[k][1]) + math.log(max(self.seen[k], 1e-9)) for k in range(self.K)]
class ClassMixture(Own):
    """Gaussian mixture per class, learned online: a sample far from all parts founds a new one. p: radius, many"""
    def start(self): self.P = [[] for _ in range(self.K)]
    def learn(self, x, y):
        self.seen[y] += 1; P = self.P[y]
        if P:
            D = [((x - m) ** 2 / v).mean() for n, m, v in P]; i = int(np.argmin(D))
            if D[i] < self.p["radius"] ** 2 or len(P) >= self.p["many"]: n, m, v = P[i]; n += 1; g = x - m; m = m + g / n; v = v + (g * (x - m) - v) / (n + 5); P[i] = [n, m, np.maximum(v, .02)]; return
        P.append([1, x.copy(), np.full(self.d, .5)])
    def value(self, x): return [np.logaddexp.reduce([math.log(n / self.seen[k]) - .5 * ((x - m) ** 2 / v + np.log(v)).sum() for n, m, v in P]) if P else -np.inf for k, P in enumerate(self.P)]
class HistogramBayes(Own):
    """Naive Bayes with a histogram per number and class. p: bins"""
    def start(self): self.b = int(self.p["bins"]); self.H = np.ones((self.K, self.d, self.b))
    def cell(self, x): return np.clip(((x + 3) / 6 * self.b).astype(int), 0, self.b - 1)
    def learn(self, x, y): self.seen[y] += 1; self.H[y, np.arange(self.d), self.cell(x)] += 1
    def value(self, x): return np.log(self.H[:, np.arange(self.d), self.cell(x)] / self.H.sum(2)).sum(1) + np.log(np.maximum(self.seen, 1e-9))
class Fern(Own):
    """Random ferns (Ozuysal 2010): groups of random yes/no questions, a table per group. p: ferns, depth"""
    def start(self): f, q = int(self.p["ferns"]), int(self.p["depth"]); self.D = self.r.randint(0, self.d, (f, q)); self.T = self.r.uniform(-1, 1, (f, q)); self.H = np.ones((f, 2 ** q, self.K)); self.b = 2 ** np.arange(q)
    def cell(self, x): return (x[self.D] > self.T) @ self.b
    def learn(self, x, y): self.seen[y] += 1; self.H[np.arange(len(self.H)), self.cell(x), y] += 1
    def value(self, x): return np.log(self.H[np.arange(len(self.H)), self.cell(x)] / (self.seen + 2 ** len(self.b))).sum(0) / len(self.b)
# --- linear, margin based ------------------------------------------------------------------------
class Rls(Own):
    """Recursive least squares classifier = ridge regression on the class, updated exactly. p: ridge"""
    def lift(self, x): return np.r_[1., x]
    def start(self): n = self.lift(np.zeros(self.d)).size; self.P = np.eye(n) / self.p["ridge"]; self.W = np.zeros((n, self.K))
    def learn(self, x, y): self.seen[y] += 1; u = self.lift(x); g = self.P @ u; g = g / (1 + u @ g); e = -u @ self.W; e[y] += 1; self.W += np.outer(g, e); self.P -= np.outer(g, u @ self.P)
    def value(self, x): return self.lift(x) @ self.W
class OsElm(Rls):
    """Online sequential extreme learning machine (Liang 2006): fixed random neurons, exact update of the output. p: neurons, ridge"""
    def start(self): h = int(self.p["neurons"]); self.A = self.r.randn(h, self.d) * self.p["steep"] / math.sqrt(self.d); self.c = self.r.uniform(-1, 1, h); super().start()
    def lift(self, x): return np.tanh(self.A @ x + self.c)
class Fourier(Rls):
    """Random Fourier features (Rahimi & Recht 2007) with exact online ridge regression. p: neurons, width, ridge"""
    def start(self): h = int(self.p["neurons"]); self.A = self.r.randn(h, self.d) / (self.p["width"] * math.sqrt(self.d)); self.c = self.r.uniform(0, 2 * math.pi, h); super().start()
    def lift(self, x): return math.sqrt(2 / len(self.c)) * np.cos(self.A @ x + self.c)
class Rbf(Rls):
    """Radial basis function network: neurons sit on the first different samples, exact update of the output. p: width, ridge"""
    H = 60
    def start(self): self.C = np.zeros((0, self.d)); self.P = np.eye(self.H) / self.p["ridge"]; self.W = np.zeros((self.H, self.K))
    def lift(self, x): u = np.zeros(self.H); u[:len(self.C)] = np.exp(-((self.C - x) ** 2).mean(1) / (2 * self.p["width"] ** 2)); return u
    def learn(self, x, y):
        if len(self.C) < self.H and (not len(self.C) or ((self.C - x) ** 2).mean(1).min() > (.5 * self.p["width"]) ** 2): self.C = np.vstack([self.C, x])
        super().learn(x, y)
class Margin(Own):
    """base of the multi-class margin learners: the right class against the best wrong one"""
    def start(self): self.W = np.zeros((self.K, self.d + 1)); self.S = np.ones((self.K, self.d + 1)); self.begin()
    def begin(self): pass
    def learn(self, x, y):
        self.seen[y] += 1; u = np.r_[x, 1.]; s = self.W @ u; s2 = s.copy(); s2[y] = -1e9; z = int(s2.argmax()); self.update(u, y, z, s[y] - s[z])
    def value(self, x): return self.W @ np.r_[x, 1.]
class Mira(Margin):
    """MIRA (Crammer & Singer 2003): smallest change that gives a margin of 1. p: C"""
    def update(self, u, y, z, m):
        if m < 1: a = min(self.p["C"], (1 - m) / (2 * u @ u)); self.W[y] += a * u; self.W[z] -= a * u
class Arow(Margin):
    """AROW (Crammer 2009): remembers how sure it is of every weight. p: r"""
    def update(self, u, y, z, m):
        if m < 1: v = ((self.S[y] + self.S[z]) * u * u).sum(); b = 1 / (v + self.p["r"]); a = (1 - m) * b; self.W[y] += a * self.S[y] * u; self.W[z] -= a * self.S[z] * u; self.S[y] -= b * (self.S[y] * u) ** 2; self.S[z] -= b * (self.S[z] * u) ** 2
class Scw(Margin):
    """Soft confidence-weighted learning SCW-I (Wang 2012). p: C, sure"""
    def update(self, u, y, z, m):
        f = self.p["sure"]; v = ((self.S[y] + self.S[z]) * u * u).sum(); psi, xi = 1 + f * f / 2, 1 + f * f
        if f * math.sqrt(v) - m <= 0: return
        a = max(0., (-m * psi + math.sqrt(m * m * f ** 4 / 4 + v * f * f * xi)) / (v * xi)); a = min(a, self.p["C"])
        if a <= 0: return
        q = .25 * (-a * v * f + math.sqrt(a * a * v * v * f * f + 4 * v)) ** 2; b = a * f / (math.sqrt(q) + v * a * f); self.W[y] += a * self.S[y] * u; self.W[z] -= a * self.S[z] * u; self.S[y] -= b * (self.S[y] * u) ** 2; self.S[z] -= b * (self.S[z] * u) ** 2
class SecondOrder(Margin):
    """Second-order perceptron (Cesa-Bianchi 2005): the perceptron in the space whitened so far. p: a"""
    def begin(self): self.V = np.zeros((self.K, self.d + 1)); self.A = np.eye(self.d + 1) / self.p["a"]
    def learn(self, x, y):
        self.seen[y] += 1; u = np.r_[x, 1.]; g = self.A @ u; self.A -= np.outer(g, g) / (1 + u @ g); s = self.V @ (self.A @ u); z = int(s.argmax())
        if z != y: self.V[y] += u; self.V[z] -= u
    def value(self, x): return self.V @ (self.A @ np.r_[x, 1.])
class BayesProbit(Margin):
    """Bayesian online probit (Graepel 2010, "adPredictor"), one against the rest. p: beta"""
    def learn(self, x, y):
        self.seen[y] += 1; u = np.r_[x, 1.]
        for k in range(self.K): t = 1. if k == y else -1.; v = self.p["beta"] ** 2 + (self.S[k] * u * u).sum(); z = np.clip(t * (self.W[k] @ u) / math.sqrt(v), -6, 6); g = math.exp(-z * z / 2) / math.sqrt(2 * math.pi) / max(.5 * math.erfc(-z / math.sqrt(2)), 1e-12); self.W[k] += t * self.S[k] * u * g / math.sqrt(v); self.S[k] *= np.maximum(1 - self.S[k] * u * u / v * g * (g + z), 1e-3)
    def value(self, x): u = np.r_[x, 1.]; return (self.W @ u) / np.sqrt(self.p["beta"] ** 2 + (self.S * u * u).sum(1))
class Softmax2(Margin):
    """Online Newton step for logistic regression (Hazan 2007). p: a"""
    def begin(self): self.A = np.eye(self.d + 1) / self.p["a"]
    def learn(self, x, y): self.seen[y] += 1; u = np.r_[x, 1.]; q = softmax(self.W @ u); g = self.A @ u; c = max(q[y] * (1 - q[y]), .05); self.A -= c * np.outer(g, g) / (1 + c * (u @ g)); e = -q; e[y] += 1; self.W += np.outer(e, self.A @ u)
# --- examples and kernels --------------------------------------------------------------------
class Kernel(Own):
    B = 150
    def start(self): self.X = np.zeros((0, self.d)); self.A = np.zeros((0, self.K))
    def k(self, x): return np.exp(-((self.X - x) ** 2).mean(1) / (2 * self.p["width"] ** 2))
    def value(self, x): return self.k(x) @ self.A if len(self.X) else np.zeros(self.K)
    def add(self, x, a): self.X = np.vstack([self.X, x]); self.A = np.vstack([self.A, a])
    def hot(self, y, z): a = np.zeros(self.K); a[y] = 1; a[z] -= 1; return a
class Forgetron(Kernel):
    """Forgetron (Dekel 2008): kernel perceptron with a budget; old mistakes fade and leave. p: width, fade"""
    def learn(self, x, y):
        self.seen[y] += 1; z = int(np.argmax(self.value(x)))
        if z != y or not len(self.X):
            self.A = self.A * self.p["fade"]; self.add(x, self.hot(y, z) if len(self.X) else np.eye(self.K)[y])
            if len(self.X) > self.B: self.X, self.A = self.X[1:], self.A[1:]
class Projectron(Kernel):
    """Projectron (Orabona 2009): a mistake that the stored examples can explain is projected onto them. p: width, eta"""
    def start(self): super().start(); self.Ki = np.zeros((0, 0))
    def learn(self, x, y):
        self.seen[y] += 1; n = len(self.X); k = self.k(x) if n else np.zeros(0); z = int(np.argmax(k @ self.A)) if n else y
        if n and z == y: return
        a = self.hot(y, z) if n else np.eye(self.K)[y]; d = self.Ki @ k if n else np.zeros(0); r = 1. - (k @ d if n else 0.)
        if n and (r < self.p["eta"] or n >= self.B): self.A += np.outer(d, a); return
        r = max(r, 1e-6); Q = np.zeros((n + 1, n + 1)); Q[:n, :n] = self.Ki + np.outer(d, d) / r; Q[:n, n] = Q[n, :n] = -d / r; Q[n, n] = 1 / r; self.Ki = Q; self.add(x, a)
class Norma(Kernel):
    """NORMA (Kivinen 2004): support vector machine by online gradient descent with forgetting. p: width, rate, decay"""
    def learn(self, x, y):
        self.seen[y] += 1; s = self.value(x); s2 = s.copy(); s2[y] = -1e9; z = int(s2.argmax()); self.A = self.A * (1 - self.p["rate"] * self.p["decay"])
        if s[y] - s[z] < 1:
            self.add(x, self.p["rate"] * self.hot(y, z))
            if len(self.X) > self.B: self.X, self.A = self.X[1:], self.A[1:]
class Krls(Kernel):
    """Kernel recursive least squares (Engel 2004): exact kernel regression on a dictionary. p: width, eta, ridge"""
    def start(self): super().start(); self.Ki, self.P = np.zeros((0, 0)), np.zeros((0, 0))
    def learn(self, x, y):
        self.seen[y] += 1; n = len(self.X); t = np.eye(self.K)[y]; k0 = 1 + self.p["ridge"]
        if not n: self.X = x[None].copy(); self.Ki = np.array([[1 / k0]]); self.P = np.eye(1); self.A = t[None] / k0; return
        k = self.k(x); a = self.Ki @ k; r = k0 - k @ a; e = t - k @ self.A
        if r > self.p["eta"] and n < self.B:
            Q = np.zeros((n + 1, n + 1)); Q[:n, :n] = r * self.Ki + np.outer(a, a); Q[:n, n] = Q[n, :n] = -a; Q[n, n] = 1; self.Ki = Q / r; P = np.eye(n + 1); P[:n, :n] = self.P; self.P = P; self.A = np.vstack([self.A - np.outer(a, e) / r, e / r]); self.X = np.vstack([self.X, x])
        else: q = self.P @ a; q = q / (1 + a @ q); self.P -= np.outer(q, a @ self.P); self.A += np.outer(self.Ki @ q, e)
class Parzen(Kernel):
    """Probabilistic neural network (Specht 1990): a bump on every stored example, the same number for each class. p: width"""
    def learn(self, x, y):
        self.seen[y] += 1; at = np.flatnonzero(self.A[:, y]) if len(self.A) else []; m = self.B // self.K
        if len(at) < m: self.add(x, np.eye(self.K)[y])
        elif self.r.rand() < m / self.seen[y]: self.X[at[self.r.randint(m)]] = x
    def value(self, x): return self.k(x) @ self.A / np.maximum(self.A.sum(0), 1)
class SamKnn(Own):
    """kNN with self-adjusting memory (Losing 2016): a short memory of the newest and a cleaned long one; the better one votes. p: k"""
    def start(self): self.X, self.Y, self.LX, self.LY = np.zeros((0, self.d)), np.zeros(0, int), np.zeros((0, self.d)), np.zeros(0, int); self.good = np.zeros(2)
    def vote(self, X, Y, x):
        v = np.zeros(self.K)
        if len(Y): D = ((X - x) ** 2).sum(1); i = np.argsort(D)[:int(self.p["k"])]; np.add.at(v, Y[i], 1 / (D[i] + 1e-3))
        return v
    def learn(self, x, y):
        self.seen[y] += 1; self.good = .99 * self.good + [self.vote(self.X, self.Y, x).argmax() == y, self.vote(self.LX, self.LY, x).argmax() == y]; self.X, self.Y = np.vstack([self.X, x]), np.r_[self.Y, y]
        if len(self.LY):                                           # the long memory must not contradict the newest
            D = ((self.LX - x) ** 2).sum(1); D0 = ((self.X[:-1] - x) ** 2).sum(1) if len(self.X) > 1 else np.array([1.]); bad = (D < D0.min()) & (self.LY != y); self.LX, self.LY = self.LX[~bad], self.LY[~bad]
        if len(self.Y) > 150: self.LX, self.LY = np.vstack([self.LX, self.X[:50]])[-400:], np.r_[self.LY, self.Y[:50]][-400:]; self.X, self.Y = self.X[50:], self.Y[50:]
    def value(self, x): a, b = self.vote(self.X, self.Y, x), self.vote(self.LX, self.LY, x); return a if self.good[0] >= self.good[1] or not len(self.LY) else b
# --- prototypes ----------------------------------------------------------------------------------
class Lvq(Own):
    """Learning vector quantization LVQ1 (Kohonen 1990). p: rate, each"""
    def start(self): self.C, self.Y = np.zeros((0, self.d)), np.zeros(0, int); self.L = np.ones(self.d); self.t = 0
    def learn(self, x, y):
        self.seen[y] += 1; self.t += 1
        if (self.Y == y).sum() < self.p["each"]: self.C = np.vstack([self.C, x]); self.Y = np.r_[self.Y, y]; return
        self.move(x, y, self.p["rate"] / (1 + self.t / 500))
    def dist(self, x): return ((self.C - x) ** 2 * self.L).sum(1)
    def move(self, x, y, a): i = int(self.dist(x).argmin()); self.C[i] += (a if self.Y[i] == y else -a) * (x - self.C[i])
    def value(self, x): D = self.dist(x); return [-D[self.Y == k].min() if (self.Y == k).any() else -np.inf for k in range(self.K)]
class Glvq(Lvq):
    """Generalized LVQ (Sato & Yamada 1996): moves the nearest right and the nearest wrong prototype along a cost"""
    relevance = 0.
    def move(self, x, y, a):
        D = self.dist(x); w = self.Y == y
        if w.all(): return
        i = np.flatnonzero(w)[D[w].argmin()]; j = np.flatnonzero(~w)[D[~w].argmin()]; p, q = D[i], D[j]; s = p + q + 1e-9; m = (p - q) / s; f = 1 / (1 + math.exp(-np.clip(3 * m, -30, 30))); g = 3 * f * (1 - f) * 4 * a; gi, gj = x - self.C[i], x - self.C[j]
        self.C[i] += g * q / s * self.L * gi * 2; self.C[j] -= g * p / s * self.L * gj * 2
        if self.relevance: self.L = np.maximum(self.L - self.relevance * g * (q / s ** 2 * gi ** 2 - p / s ** 2 * gj ** 2), 0); self.L *= self.d / self.L.sum()
class Grlvq(Glvq):
    """Relevance LVQ, GRLVQ (Hammer & Villmann 2002): also learns which numbers matter"""
    relevance = .3
class Rslvq(Lvq):
    """Robust soft LVQ (Seo & Obermayer 2003): prototypes as a mixture, moved by the likelihood ratio. p: rate, each, width"""
    def move(self, x, y, a):
        D = self.dist(x); q = softmax(-D / (2 * self.p["width"] ** 2 * self.d)); w = self.Y == y; qy = np.where(w, q, 0); qy = qy / max(qy.sum(), 1e-12); self.C += a * np.where(w, qy - q, -q)[:, None] * (x - self.C)
class Ilvq(Own):
    """Incremental LVQ (Xu 2012): a prototype is added where a sample is strange or of another class. p: radius, rate"""
    def start(self): self.C, self.Y, self.n = np.zeros((0, self.d)), np.zeros(0, int), np.zeros(0); self.t = 0
    def learn(self, x, y):
        self.seen[y] += 1; self.t += 1; D = ((self.C - x) ** 2).mean(1) if len(self.C) else np.zeros(0); same = np.flatnonzero(self.Y == y)
        if not len(same) or D[same].min() > self.p["radius"] ** 2 and len(self.C) < 80: self.C = np.vstack([self.C, x]); self.Y = np.r_[self.Y, y]; self.n = np.r_[self.n, 1.]; return
        i = int(D.argmin()); self.n[i] += 1
        if self.Y[i] == y: self.C[i] += (x - self.C[i]) / self.n[i]
        else: self.C[i] -= self.p["rate"] / self.n[i] * (x - self.C[i])
        if self.t % 300 == 0 and len(self.C) > 20: keep = self.n > 1; keep |= np.array([(self.Y == c).sum() <= 2 for c in self.Y]); self.C, self.Y, self.n = self.C[keep], self.Y[keep], self.n[keep]
    def value(self, x): D = ((self.C - x) ** 2).mean(1); return [-D[self.Y == k].min() if (self.Y == k).any() else -np.inf for k in range(self.K)]
class ArtMap(Own):
    """Fuzzy ARTMAP (Carpenter 1992): boxes that grow; a box of the wrong class raises the vigilance. p: vigilance, rate"""
    def code(self, x): v = np.clip((x + 3) / 6, 0, 1); return np.r_[v, 1 - v]
    def start(self): self.W, self.Y = np.zeros((0, 2 * self.d)), np.zeros(0, int)
    def learn(self, x, y):
        self.seen[y] += 1; I = self.code(x); rho = self.p["vigilance"]
        if len(self.W):
            m = np.minimum(I, self.W).sum(1); T = m / (.01 + self.W.sum(1))
            for i in np.argsort(-T):
                if m[i] / self.d < rho: continue
                if self.Y[i] == y: self.W[i] += self.p["rate"] * (np.minimum(I, self.W[i]) - self.W[i]); return
                rho = m[i] / self.d + 1e-3
        if len(self.W) < 200: self.W = np.vstack([self.W, I]); self.Y = np.r_[self.Y, y]
    def value(self, x): I = self.code(x); T = np.minimum(I, self.W).sum(1) / (.01 + self.W.sum(1)); return [T[self.Y == k].max() if (self.Y == k).any() else -np.inf for k in range(self.K)]
class EClass(Own):
    """eClass0 (Angelov & Zhou 2008): evolving fuzzy rules; a sample with a higher density than all rules of its class becomes a rule. p: radius"""
    def start(self): self.R = [[] for _ in range(self.K)]; self.m = np.zeros((self.K, self.d)); self.q = np.zeros(self.K)
    def dens(self, k, x): return 1 / (1 + ((x - self.m[k]) ** 2).sum() + max(self.q[k] - self.m[k] @ self.m[k], 0.))
    def learn(self, x, y):
        self.seen[y] += 1; n = self.seen[y]; self.m[y] += (x - self.m[y]) / n; self.q[y] += (x @ x - self.q[y]) / n; R = self.R[y]; d = self.dens(y, x); D = [((x - c) ** 2).mean() for c in R]
        if not R or ((d > max(self.dens(y, c) for c in R) or d < min(self.dens(y, c) for c in R)) and min(D) > self.p["radius"] ** 2 and len(R) < 30): R.append(x.copy())
    def value(self, x): return [max([math.exp(-((x - c) ** 2).mean() / (2 * self.p["radius"] ** 2)) for c in R], default=-np.inf) - 1e-6 * min([((x - c) ** 2).mean() for c in R], default=0) for R in self.R]
class Almmo(Own):
    """ALMMo-0 (Angelov & Gu 2017): clouds around prototypes found by the density of the data, no setting for the radius"""
    def start(self): self.C = [[] for _ in range(self.K)]; self.m = np.zeros((self.K, self.d))
    def learn(self, x, y):
        x = x / (np.linalg.norm(x) + 1e-9); self.seen[y] += 1; n = self.seen[y]; self.m[y] += (x - self.m[y]) / n; v = max(1 - self.m[y] @ self.m[y], 1e-6); C = self.C[y]
        if not C: C.append([1, x.copy(), self.p["radius"]]); return
        f = lambda z: 1 / (1 + ((z - self.m[y]) ** 2).sum() / v); F = [f(c[1]) for c in C]; D = [np.linalg.norm(x - c[1]) for c in C]; i = int(np.argmin(D))
        if (f(x) > max(F) or f(x) < min(F) or D[i] > C[i][2]) and len(C) < 60: C.append([1, x.copy(), self.p["radius"]])
        else: c = C[i]; c[0] += 1; c[1] = c[1] + (x - c[1]) / c[0]; c[2] = math.sqrt(.5 * c[2] ** 2 + .5 * max(1 - c[1] @ c[1], 0))
    def value(self, x): x = x / (np.linalg.norm(x) + 1e-9); return [max([math.exp(-.5 * ((x - c[1]) ** 2).sum()) for c in C], default=-np.inf) for C in self.C]
class Hyper(Own):
    """Hyperdimensional computing, OnlineHD (Hernandez-Cano 2021): random high-dimensional codes are added up per class. p: rate, width"""
    D = 1000
    def start(self): self.A = self.r.randn(self.D, self.d) / (self.p["width"] * math.sqrt(self.d)); self.c = self.r.uniform(0, 2 * math.pi, self.D); self.M = np.zeros((self.K, self.D))
    def code(self, x): z = self.A @ x; h = np.cos(z + self.c) * np.sin(z); return h / np.linalg.norm(h)
    def sim(self, h): return self.M @ h / (np.linalg.norm(self.M, axis=1) + 1e-9)
    def learn(self, x, y):
        h = self.code(x); s = self.sim(h); z = int(s.argmax()); self.seen[y] += 1
        if z != y or self.seen[y] == 1: self.M[y] += self.p["rate"] * (1 - s[y]) * h; self.M[z] -= self.p["rate"] * (1 - s[z]) * h * (z != y)
    def value(self, x): return self.sim(self.code(x))
# --- several learners ---------------------------------------------------------------------------
class Majority(Own):
    """Dynamic weighted majority (Kolter & Maloof 2007): learners that err lose weight, new ones are founded. p: beta, period"""
    def start(self): self.E = [[1., self.new()]]; self.t = 0
    def new(self): z = Bayes(self.p, self.d, self.K); return z
    def learn(self, x, y):
        self.seen[y] += 1; self.t += 1; v = np.zeros(self.K); due = self.t % int(self.p["period"]) == 0
        for e in self.E:
            z = e[1].which(x) if e[1].seen.any() else 0; v[z] += e[0]
            if z != y and due: e[0] *= self.p["beta"]
        if due:
            m = max(e[0] for e in self.E); self.E = [[e[0] / m, e[1]] for e in self.E if e[0] / m > .01]
            if v.argmax() != y: self.E = self.E[-9:] + [[1., self.new()]]
        for e in self.E: e[1].learn(x, y)
    def value(self, x):
        v = np.zeros(self.K)
        for w, e in self.E: v[e.which(x)] += w
        return v
class Bayes(Own):
    """Gaussian naive Bayes"""
    def start(self): self.M, self.V = np.zeros((self.K, self.d)), np.zeros((self.K, self.d))
    def learn(self, x, y): self.seen[y] += 1; n = self.seen[y]; g = x - self.M[y]; self.M[y] += g / n; self.V[y] += (g * (x - self.M[y]) - self.V[y]) / n
    def value(self, x): v = self.V + .05; return -.5 * ((x - self.M) ** 2 / v + np.log(v)).sum(1) + np.log(np.maximum(self.seen, 1e-9))
class LearnNse(Own):
    """Learn++.NSE (Elwell & Polikar 2011): one learner per block of data, weighted by its error on the newest block. p: block, slope"""
    def start(self): self.E, self.L, self.Q = [], [], []
    def learn(self, x, y):
        self.seen[y] += 1; self.Q.append((x, y))
        if len(self.Q) < self.p["block"]: return
        b = Bayes(self.p, self.d, self.K); [b.learn(*q) for q in self.Q]; self.E = (self.E + [b])[-15:]; self.L = (self.L + [[]])[-15:]; t = len(self.E)
        for i, e in enumerate(self.E): err = np.clip(np.mean([e.which(a) != c for a, c in self.Q]), 1e-3, .5); self.L[i].append(err / (1 - err))
        self.Q = []
    def value(self, x):
        v = np.zeros(self.K)
        if not self.E: b = Bayes(self.p, self.d, self.K); [b.learn(*q) for q in self.Q]; return b.value(x)
        for e, l in zip(self.E, self.L): w = 1 / (1 + np.exp(-self.p["slope"] * (np.arange(len(l)) - len(l) + 5.))); v[e.which(x)] += math.log(1 / ((np.array(l) * w).sum() / w.sum()))
        return v
class Hedge(Own):
    """Hedge (Freund & Schapire 1997): LDA, naive Bayes, kNN, ridge and LVQ vote, weighted by how rarely they erred. p: rate"""
    def start(self): p = self.p; self.E = [Lda({"shrink": .1}, self.d, self.K), Bayes(p, self.d, self.K), SamKnn({"k": 7}, self.d, self.K), Rls({"ridge": 1.}, self.d, self.K), Glvq({"rate": .05, "each": 4}, self.d, self.K)]; self.w = np.zeros(5)
    def learn(self, x, y):
        self.seen[y] += 1
        for i, e in enumerate(self.E):
            if e.seen.any(): self.w[i] -= self.p["rate"] * (e.which(x) != y)
            e.learn(x, y)
    def value(self, x):
        v = np.zeros(self.K); w = softmax(self.w)
        for a, e in zip(w, self.E): v[e.which(x)] += a
        return v
class Network(Own):
    """A small neural network with one hidden layer, trained sample by sample with Adam. p: neurons, rate"""
    def start(self): h = int(self.p["neurons"]); self.T = [self.r.randn(h, self.d) / math.sqrt(self.d), np.zeros(h), np.zeros((self.K, h)), np.zeros(self.K)]; self.m = [np.zeros_like(a) for a in self.T]; self.v = [np.zeros_like(a) for a in self.T]; self.t = 0
    def value(self, x): return self.T[2] @ np.tanh(self.T[0] @ x + self.T[1]) + self.T[3]
    def learn(self, x, y):
        self.seen[y] += 1; self.t += 1; A, b, C, c = self.T; h = np.tanh(A @ x + b); e = softmax(C @ h + c); e[y] -= 1; g = (C.T @ e) * (1 - h * h)
        for a, m, v, q in zip(self.T, self.m, self.v, (np.outer(g, x), g, np.outer(e, h), e)): m += .1 * (q - m); v += .001 * (q * q - v); a -= self.p["rate"] * (m / (1 - .9 ** self.t)) / (np.sqrt(v / (1 - .999 ** self.t)) + 1e-8)
# --- wrappers for published libraries ---------------------------------------------------------------
class River(Own):
    """a classifier of the library river. make(p, K) -> model"""
    make = None
    def start(self): import random; random.seed(0); np.random.seed(0); self.model = self.make(self.p, self.K); self.names = list(range(self.d))
    def learn(self, x, y): self.seen[y] += 1; self.model.learn_one(dict(zip(self.names, map(float, x))), int(y))
    def which(self, x): z = self.model.predict_one(dict(zip(self.names, map(float, x)))); return int(z) if z is not None else int(self.seen.argmax())
def river(f): return type("River_", (River,), {"make": staticmethod(f)})
class Sk(Own):
    """a classifier of scikit-learn with partial_fit"""
    make = None; low = None
    def start(self): self.model = self.make(self.p, self.K); self.Q = []
    def learn(self, x, y):
        self.seen[y] += 1; self.Q.append((x, y))
        if len(self.Q) == self.p.get("batch", 1): self.flush()
    def flush(self):
        if self.Q: self.model.partial_fit(self.view(np.array([q[0] for q in self.Q])), [q[1] for q in self.Q], classes=np.arange(self.K)); self.Q = []
    def view(self, X): return X if self.low is None else np.maximum(X + 3, 0)
    def which(self, x): self.flush(); return int(self.model.predict(self.view(x[None]))[0])
def sk(f, low=None): return type("Sk_", (Sk,), {"make": staticmethod(f), "low": low})
class Vw(Own):
    """Vowpal Wabbit, the online learner of Yahoo/Microsoft. line(p, K) -> its options"""
    line = None; sign = False
    def start(self): from vowpalwabbit import Workspace; self.model = Workspace(self.line(self.p, self.K) + " --quiet --random_seed 1", enable_logging=False)
    def text(self, x, y=None): return ("" if y is None else f"{y + 1} ") + "| " + " ".join(f"f{i}:{v:.5f}" for i, v in enumerate(x))
    def learn(self, x, y): self.seen[y] += 1; self.model.learn(self.text(x, y))
    def which(self, x): z = self.model.predict(self.text(x)); return int(z) - 1 if np.isscalar(z) else int(np.argmax(z))
def vw(f): return type("Vw_", (Vw,), {"line": staticmethod(f)})

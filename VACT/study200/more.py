"""New methods without labels: change and drift detectors, anomaly detectors, stream clustering."""
from core import *
import methods as M, streams as s, online as o, finders as f, math
from online import Votes, HEARD
# --- drift detectors: they watch one row of numbers. Here: 7 rows (one per direction), or "is this frame unusual?" -------
class Rows:
    """one published detector per direction; the first alarm is a border. back: the border was so many frames ago"""
    memory = None; make = None; smooth = .3
    def __init__(self, noise, between, p): self.p, self.d = p, len(noise); self.u = np.sqrt(1 + .19 * np.asarray(noise)); self.start()
    def start(self): self.D = [self.make(self.p) for _ in range(self.d)]; self.e = None; self.n = 0
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        z = x / self.u; self.e = z if self.e is None else self.e + self.smooth * (z - self.e); self.n += 1; hit = False
        for v, D in zip(self.e, self.D): D.update(float(v)); hit |= D.drift_detected
        return max(0, t - int(self.p["back"])) if hit and self.n > 20 else None
class Errors:
    """detectors made for "right or wrong?": wrong = the frame is unusual for the layer so far"""
    memory = None; make = None; right = False           # right: this detector wants 1 = right, the others 1 = wrong
    def __init__(self, noise, between, p): self.p, self.d = p, len(noise); self.R = 1 + .19 * np.asarray(noise); self.start()
    def start(self): self.D = self.make(self.p); self.m = np.zeros(self.d); self.n = 0; self.u = None; self.e = None
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        self.e = x.copy() if self.e is None else self.e + .3 * (x - self.e); self.n += 1; y = self.e; s_ = float(((y - self.m) ** 2 / self.R).mean())
        if self.n <= 15: self.m += (y - self.m) / self.n; self.u = s_ if self.u is None else self.u + (s_ - self.u) / self.n; return None
        wrong = s_ > self.p["times"] * (self.u + .1)
        if not wrong: self.m += (y - self.m) / min(self.n, 200); self.u += (s_ - self.u) / min(self.n, 200)
        self.D.update(bool(wrong) != self.right); return max(0, t - int(self.p["back"])) if self.D.drift_detected else None
class Ecdd:
    """ECDD (Ross 2012): moving average of the errors against its own spread"""
    def __init__(self, l, L): self.l, self.L = l, L; self.p = 0.; self.z = 0.; self.t = 0; self.drift_detected = False
    def update(self, x): self.t += 1; self.p += (x - self.p) / self.t; self.z = (1 - self.l) * self.z + self.l * x; q = math.sqrt(self.p * (1 - self.p) * self.l / (2 - self.l) * (1 - (1 - self.l) ** (2 * self.t))); self.drift_detected = self.t > 15 and self.z > self.p + self.L * q + 1e-9
class Stepd:
    """STEPD (Nishida 2007): test of equal proportions, newest frames against all before"""
    def __init__(self, n, z): self.n, self.z = int(n), z; self.q = []; self.r = 0; self.k = 0; self.drift_detected = False
    def update(self, x):
        self.q.append(x)
        if len(self.q) > self.n: self.r += self.q.pop(0); self.k += 1
        self.drift_detected = False
        if self.k >= 15: a, b = self.r / self.k, sum(self.q) / self.n; p = (self.r + sum(self.q)) / (self.k + self.n); v = p * (1 - p) * (1 / self.k + 1 / self.n); self.drift_detected = b > a and v > 0 and (abs(a - b) - .5 * (1 / self.k + 1 / self.n)) / math.sqrt(v) > self.z
class Rddm:
    """RDDM (Barros 2017): DDM that forgets very old frames"""
    def __init__(self, a): self.a = a; self.start()
    def start(self): self.q = []; self.lo = 9.; self.drift_detected = False
    def update(self, x):
        self.q = (self.q + [x])[-250:]; n = len(self.q)
        if n < 20: return
        p = (sum(self.q) + 1) / (n + 2); e = math.sqrt(p * (1 - p) / n)
        if p + e < self.lo: self.lo, self.pm, self.sm = p + e, p, e
        self.drift_detected = p + e > self.pm + self.a * self.sm
def rows(f): return type("Rows_", (Rows,), {"make": staticmethod(f)})
def errors(f, right=False): return type("Errors_", (Errors,), {"make": staticmethod(f), "right": right})
def _d(n, **kw):
    def g(p): from river import drift; return getattr(drift, n)(**{k: v(p) for k, v in kw.items()})
    return g
def _b(n, **kw):
    def g(p): from river.drift import binary; return getattr(binary, n)(**{k: v(p) for k, v in kw.items()})
    return g
# --- change detectors, own ---------------------------------------------------------------------------------
class Windows(Votes):
    """base: the newest b frames against a sample of the layer, a distance that needs both"""
    memory = None
    def begin(self): self.q = []; self.T = []; self.ref = []; self.k = 0; self.r = np.random.RandomState(0); self.need = 0
    def step(self, t, x, w):
        if w < HEARD: return None
        b = int(self.p[1]); self.q.append(x / np.sqrt(1 + .19 * self.R)); self.T.append(t)
        if len(self.q) > b:
            y = self.q.pop(0); self.T.pop(0); self.k += 1
            if len(self.ref) < 80: self.ref.append(y)
            else:
                j = self.r.randint(self.k)
                if j < 80: self.ref[j] = y
        if len(self.ref) < 15 or self.k % 2: return None
        return self.T[0] if self.far(np.array(self.ref), np.array(self.q)) > self.p[0] else None
class Energy(Windows):
    """Energy distance (Szekely & Rizzo)"""
    def far(self, A, B): d = lambda X, Y: np.sqrt(np.maximum((X * X).sum(1)[:, None] + (Y * Y).sum(1)[None] - 2 * X @ Y.T, 0)); return 2 * d(A, B).mean() - d(A, A).mean() - d(B, B).mean()
class Wasserstein(Windows):
    """Wasserstein distance per direction (how far does the earth have to be moved?)"""
    def far(self, A, B): q = np.linspace(.05, .95, 13); return float(np.sqrt(((np.quantile(A, q, 0) - np.quantile(B, q, 0)) ** 2).mean()))
class Kliep(Windows):
    """Density ratio by classification: can a small linear judge (logistic regression) tell new from old frames?"""
    def far(self, A, B):
        X = np.vstack([A, B]); X = (X - X.mean(0)) / (X.std(0) + .3); X = np.c_[X, np.ones(len(X))]; y = np.r_[np.zeros(len(A)), np.ones(len(B))]; c = np.r_[np.full(len(A), .5 / len(A)), np.full(len(B), .5 / len(B))]; W = np.zeros(X.shape[1])
        for _ in range(6): p = 1 / (1 + np.exp(-np.clip(X @ W, -30, 30))); H = (X * (c * p * (1 - p) + 1e-9)[:, None]).T @ X + .05 * np.eye(len(W)); W += np.linalg.solve(H, X.T @ (c * (y - p)) - .05 * W)
        p = X @ W; return float(p[len(A):].mean() - p[:len(A)].mean())
class Bhatta(Windows):
    """Bhattacharyya distance of two Gauss clouds, old and new"""
    def far(self, A, B): I = .3 * np.eye(A.shape[1]); S, Q = np.cov(A.T) + I, np.cov(B.T) + I; P = (S + Q) / 2; g = A.mean(0) - B.mean(0); return float(g @ np.linalg.solve(P, g) / 8 + .5 * (np.linalg.slogdet(P)[1] - .5 * (np.linalg.slogdet(S)[1] + np.linalg.slogdet(Q)[1])))
class Spread(Votes):
    """CUSUM of squares: not the average sound but how much it flickers changes"""
    def begin(self): self.need = self.p[0]; self.o = None; self.u = None
    def score(self, x, w, calm):
        x = x / np.sqrt(1 + self.R)
        if self.o is None: self.o = x; return None
        s_ = math.log(float(((x - self.o) ** 2).mean()) + 1e-3); self.o = x
        if self.k <= 20: self.u = s_ if self.u is None else self.u + (s_ - self.u) / self.k; return None
        g = abs(s_ - self.u) - self.p[1]
        if calm: self.u += .02 * (s_ - self.u)
        return g
# --- anomaly detectors: a border is where everything stays strange --------------------------------------------------
class Strange(Votes):
    """the score of a published anomaly detector, compared with its usual value in this layer. p: votes, times, model settings"""
    make = None; up = 1
    def __init__(self, noise, between, p): self.q = p; super().__init__(noise, between, [p["votes"], p["times"]])
    def begin(self): import random; random.seed(0); np.random.seed(0); self.need = self.p[0]; self.A = self.make(self.q, self.R.size); self.H = []; self.e = None
    def score(self, x, w, calm):
        z = x / np.sqrt(1 + .19 * self.R); self.e = z if self.e is None else self.e + .3 * (z - self.e); v = self.A.ask(self.e)
        if calm or self.k <= 25: self.A.learn(self.e)
        if self.k <= 25 or not np.isfinite(v): 
            if self.k > 12 and np.isfinite(v): self.H.append(v)
            return None
        if len(self.H) < 5: self.H.append(v); return None
        m = np.median(self.H); d = np.median(np.abs(np.array(self.H) - m)) + 1e-3 * abs(m) + 1e-6; g = (v - m) / (1.48 * d)
        if calm: self.H = (self.H + [v])[-60:]
        return min(g, 6.) - self.p[1]
class RiverAnomaly:
    def __init__(self, m): self.m = m
    def ask(self, x): return float(self.m.score_one(dict(enumerate(map(float, x)))))
    def learn(self, x): self.m.learn_one(dict(enumerate(map(float, x))))
class PySad:
    def __init__(self, m): self.m = m; self.ok = False
    def ask(self, x):
        if not self.ok: return np.nan
        try: return float(np.ravel(self.m.score_partial(x))[0])
        except Exception: return np.nan
    def learn(self, x): self.m.fit_partial(x); self.ok = True
def strange(f): return type("Strange_", (Strange,), {"make": staticmethod(f)})
def _ra(n, **kw):
    def g(p, d): from river import anomaly; return RiverAnomaly(getattr(anomaly, n)(**{k: v(p) for k, v in kw.items()}))
    return g
def _ps(n, **kw):
    def g(p, d): import pysad.models as P; return PySad(getattr(P, n)(**{k: v(p, d) for k, v in kw.items()}))
    return g
class NearestPast:
    """distance to the k nearest earlier frames"""
    def __init__(self, p): self.k = int(p["k"]); self.X = []
    def ask(self, x): return float(np.sort(((np.array(self.X) - x) ** 2).sum(1))[:self.k].mean()) if len(self.X) > self.k else np.nan
    def learn(self, x): self.X = (self.X + [x])[-120:]
class Autoencoder:
    """a tiny neural network that repeats its input through 3 neurons; what it cannot repeat is strange"""
    def __init__(self, p, d): r = np.random.RandomState(0); self.a = p["rate"]; self.A, self.B = r.randn(3, d) * .3, r.randn(d, 3) * .3; self.b = np.zeros(3); self.c = np.zeros(d)
    def go(self, x): h = np.tanh(self.A @ x + self.b); return h, self.B @ h + self.c
    def ask(self, x): return float(((self.go(x)[1] - x) ** 2).mean())
    def learn(self, x):
        for _ in range(3): h, y = self.go(x); e = y - x; g = (self.B.T @ e) * (1 - h * h); self.B -= self.a * np.outer(e, h); self.c -= self.a * e; self.A -= self.a * np.outer(g, x); self.b -= self.a * g
# --- stream clustering -----------------------------------------------------------------------------------------
class RiverCluster:
    """a stream clustering of the library river"""
    make = None
    def __init__(self, p): self.m = self.make(p); self.n = 0
    def learn(self, y, w, pop):
        d = dict(enumerate(map(float, y))); self.m.learn_one(d); self.n += 1
        if self.n < 12: return None
        try: return self.m.predict_one(d)
        except Exception: return None
def rcluster(f): return type("RiverCluster_", (RiverCluster,), {"make": staticmethod(f)})
def _c(n, **kw):
    def g(p): from river import cluster; return getattr(cluster, n)(**{k: v(p) for k, v in kw.items()})
    return g
class MiniBatch:
    """MiniBatchKMeans of scikit-learn (Sculley 2010), 10 frames at a time"""
    def __init__(self, p):
        from sklearn.cluster import MiniBatchKMeans; self.m = MiniBatchKMeans(int(p["k"]), random_state=0, n_init=1, reassignment_ratio=0.); self.Q = []; self.ok = False
    def learn(self, y, w, pop):
        self.Q.append(y)
        if len(self.Q) >= 10: self.m.partial_fit(np.array(self.Q)); self.Q = []; self.ok = True
        return int(((self.m.cluster_centers_ - y) ** 2).sum(1).argmin()) if self.ok else None
class Neighbours:
    """centers that are founded when a sound is far from all"""
    def __init__(self, p): self.p = p; self.C = np.zeros((0, 7)); self.n = np.zeros(0); self.t = 0; self.start()
    def start(self): pass
    def new(self, y): self.C = np.vstack([self.C, y]) if len(self.C) else y[None].copy(); self.n = np.r_[self.n, 1.]; return len(self.n) - 1
class Fscl(Neighbours):
    """Frequency-sensitive competitive learning (Ahalt 1990): who wins often is handicapped"""
    def learn(self, y, w, pop):
        self.t += 1
        if not len(self.C): self.C = y + np.random.RandomState(0).randn(int(self.p["k"]), y.size) * self.p["spread"]; self.C[0] = y; self.n = np.ones(len(self.C))
        i = int((((self.C - y) ** 2).sum(1) * self.n / self.n.sum()).argmin()); self.n[i] += w; self.C[i] += max(self.p["rate"], 1 / self.n[i]) * (y - self.C[i]); return i
class Sphere(Neighbours):
    """Online spherical k-means (Zhong 2005): only the direction of the sound counts, not its strength"""
    def learn(self, y, w, pop):
        z = y / (np.linalg.norm(y) + 1e-9)
        if len(self.C):
            c = self.C @ z; i = int(c.argmax())
            if c[i] > self.p["cos"] or len(self.C) >= 8: self.C[i] += self.p["rate"] * (z - self.C[i]); self.C[i] /= np.linalg.norm(self.C[i]); return i
        return self.new(z)
class Ttsas(Neighbours):
    """Two-threshold sequential scheme (Theodoridis): near = joins, far = founds, between = waits"""
    def learn(self, y, w, pop):
        if not len(self.C): return self.new(y)
        D = np.sqrt(((self.C - y) ** 2).sum(1)); i = int(D.argmin())
        if D[i] < self.p["near"] or len(self.C) >= 8: self.n[i] += 1; self.C[i] += (y - self.C[i]) / self.n[i]; return i
        return self.new(y) if D[i] > self.p["near"] * self.p["far"] else None
class Gas(Neighbours):
    """Neural gas online (Martinetz 1991): all units learn, ordered by their distance; near ones are one tissue"""
    def learn(self, y, w, pop):
        self.t += 1; K = 12
        if not len(self.C): self.C = y + np.random.RandomState(0).randn(K, y.size) * .1; self.n = np.zeros(K)
        D = ((self.C - y) ** 2).sum(1); rank = np.argsort(np.argsort(D)); a = max(.02, .5 / (1 + self.t / 30)); l = max(.3, 4 / (1 + self.t / 60)); self.C += (a * np.exp(-rank / l))[:, None] * (y - self.C); i = int(D.argmin()); self.n[i] += 1
        if self.t % 5 == 1: from streams import components; E = ((self.C[:, None] - self.C[None]) ** 2).sum(-1); self.lab = components(K, np.argwhere(np.triu(E < self.p["join"] ** 2, 1)))
        return int(self.lab[i])
class Potential(Neighbours):
    """eClustering (Angelov 2004): a sound with a higher density than all centers becomes one, or replaces a near one"""
    def start(self): self.m, self.q, self.k = 0., 0., 0; self.id = []; self.c = 0
    def dens(self, z): return 1 / (1 + ((z - self.m) ** 2).sum() + max(self.q - self.m @ self.m, 0))
    def learn(self, y, w, pop):
        self.k += 1; a = max(1 / self.k, .003); self.m = self.m + a * (y - self.m); self.q += a * (y @ y - self.q)
        if not len(self.C): self.new(y); self.id = [0]; self.c = 1; return 0
        D = np.sqrt(((self.C - y) ** 2).sum(1)); i = int(D.argmin()); P = [self.dens(c) for c in self.C]; d = self.dens(y)
        if (d > max(P) or d < min(P)):
            if D[i] < self.p["radius"]: self.C[i] = y
            elif len(self.C) < 8: self.new(y); self.id.append(self.c); self.c += 1; return self.id[-1]
        return self.id[i]
class CrpFilter:
    """Dirichlet process mixture with a particle filter (Fearnhead 2004): 20 stories of how the sounds belong together. p: alpha, evidence"""
    def __init__(self, p): self.p = p; self.S = [(0., [], None)]; self.r = np.random.RandomState(0); self.k = 0
    def learn(self, y, w, pop):
        ev = self.p["evidence"]; self.k += 1; new = []
        for l, C, last in self.S:
            N = sum(c[0] for c in C) + self.p["alpha"]
            for i in range(min(len(C) + 1, 8)):
                n, m = C[i] if i < len(C) else (0., np.zeros(y.size)); pr = 1 / (n * ev * 2 + .4) if n else 2.5; v = pr + 1 / (2 * ev); g = y - m; s_ = l + math.log((n if n else self.p["alpha"]) / N) - .5 * ((g * g).sum() / v + y.size * math.log(v)) + (self.p["stay"] if i == last else 0.); new.append((s_, l, C, i))
        new.sort(key=lambda q: -q[0]); top = new[0][0]; S = []
        for s_, l, C, i in new[:20]:
            if s_ < top - 25: break
            D = list(C); n, m = D[i] if i < len(D) else (0., np.zeros(y.size)); a = ((n * m) + w * y) / (n + w); D[i:i + 1] = [(n + w, a)]; S.append((s_ - top, D, i))
        self.S = S; return S[0][2]
class MeanField:
    """Online EM for a Gaussian mixture (Cappe & Moulines 2009): soft membership, all parts learn. p: k, forget"""
    def __init__(self, p): self.p = p; self.C = None; self.t = 0
    def learn(self, y, w, pop):
        K = int(self.p["k"]); self.t += 1
        if self.C is None: r = np.random.RandomState(0); self.C = y + r.randn(K, y.size) * .5; self.N = np.full(K, 1 / K); self.S = self.N[:, None] * self.C; self.v = .5
        D = ((self.C - y) ** 2).sum(1); q = np.exp(-.5 * (D - D.min()) / self.v) * self.N; q /= q.sum(); a = max(self.p["forget"], (self.t + 2.) ** -.7); self.N = (1 - a) * self.N + a * q; self.S = (1 - a) * self.S + a * q[:, None] * y; self.v = max((1 - a) * self.v + a * (q @ D) / y.size, .03); self.C = self.S / np.maximum(self.N, 1e-6)[:, None]; return int(q.argmax())
R = lambda d, a, b: (d, a, b, log); W = lambda d, a, b: (d, a, b, whole)
BACK = W(12, 4, 40); SV = {"votes": R(25., 6., 120.), "times": R(1.5, .5, 5.)}
OWN = "own"
FINDERS = {
 "ADWIN": (rows(_d("ADWIN", delta=lambda p: p["delta"], clock=lambda p: 4, min_window_length=lambda p: 5, grace_period=lambda p: 10)), {"delta": R(1e-3, 1e-12, .5), "back": BACK}, "river"),
 "KSWIN": (rows(_d("KSWIN", alpha=lambda p: p["alpha"], window_size=lambda p: int(p["window"]), stat_size=lambda p: int(p["window"] * .35), seed=lambda p: 1)), {"alpha": R(1e-5, 1e-14, 1e-2), "window": W(70, 40, 150), "back": BACK}, "river"),
 "Page-Hinkley": (rows(_d("PageHinkley", min_instances=lambda p: 15, delta=lambda p: p["delta"], threshold=lambda p: p["limit"], alpha=lambda p: .999)), {"delta": R(.3, .03, 1.5), "limit": R(15., 2., 80.), "back": BACK}, "river"),
 "HDDM (averages)": (errors(_b("HDDMA", drift_confidence=lambda p: p["conf"])), {"conf": R(1e-3, 1e-12, .1), "times": R(2., 1.1, 5.), "back": BACK}, "river"),
 "HDDM (weighted)": (errors(_b("HDDMW", drift_confidence=lambda p: p["conf"], lambda_val=lambda p: p["l"])), {"conf": R(1e-3, 1e-12, .1), "l": R(.05, .01, .3), "times": R(2., 1.1, 5.), "back": BACK}, "river"),
 "DDM": (errors(_b("DDM", warm_start=lambda p: 20, drift_threshold=lambda p: p["limit"])), {"limit": R(3., 1.5, 8.), "times": R(2., 1.1, 5.), "back": BACK}, "river"),
 "EDDM": (errors(_b("EDDM", warm_start=lambda p: int(p["warm"]), alpha=lambda p: max(.95, p["beta"] + .01), beta=lambda p: p["beta"])), {"beta": (.9, .5, .98, lin), "warm": W(12, 5, 30), "times": R(2., 1.1, 5.), "back": BACK}, "river"),
 "FHDDM": (errors(_b("FHDDM", sliding_window_size=lambda p: int(p["window"]), confidence_level=lambda p: p["conf"]), right=True), {"window": W(30, 12, 60), "conf": R(1e-4, 1e-12, .1), "times": R(2., 1.1, 5.), "back": BACK}, "river"),
 "RDDM": (errors(lambda p: Rddm(p["limit"])), {"limit": R(3., 1.5, 8.), "times": R(2., 1.1, 5.), "back": BACK}, OWN),
 "ECDD": (errors(lambda p: Ecdd(p["l"], p["limit"])), {"l": R(.1, .03, .3), "limit": R(3.5, 1.5, 9.), "times": R(2., 1.1, 5.), "back": BACK}, OWN),
 "STEPD": (errors(lambda p: Stepd(p["window"], p["limit"])), {"window": W(25, 10, 50), "limit": R(3.5, 1.5, 9.), "times": R(2., 1.1, 5.), "back": BACK}, OWN),
 "Half-space trees": (strange(_ra("HalfSpaceTrees", n_trees=lambda p: 10, height=lambda p: 5, window_size=lambda p: int(p["window"]), limits=lambda p: {i: (-6., 6.) for i in range(7)}, seed=lambda p: 1)), {**SV, "window": W(25, 12, 60)}, "river"),
 "One-class SVM": (strange(_ra("OneClassSVM", nu=lambda p: p["nu"])), {**SV, "nu": R(.2, .03, .6)}, "river"),
 "Online LODA": (strange(_ps("LODA", num_bins=lambda p, d: int(p["bins"]), num_random_cuts=lambda p, d: 40)), {**SV, "bins": W(10, 5, 30)}, "pysad"),
 "xStream": (strange(_ps("xStream", num_components=lambda p, d: 20, n_chains=lambda p, d: 15, depth=lambda p, d: 8, window_size=lambda p, d: int(p["window"]))), {**SV, "window": W(25, 12, 60)}, "pysad"),
 "RS-Hash": (strange(_ps("RSHash", feature_mins=lambda p, d: np.full(d, -6.), feature_maxes=lambda p, d: np.full(d, 6.), decay=lambda p, d: p["decay"], num_components=lambda p, d: 30, num_hash_fns=lambda p, d: 1)), {**SV, "decay": R(.015, .004, .08)}, "pysad"),
 "Robust random cut forest": (strange(_ps("RobustRandomCutForest", num_trees=lambda p, d: 4, shingle_size=lambda p, d: 1, tree_size=lambda p, d: int(p["size"]))), {**SV, "size": W(48, 24, 100)}, "pysad"),
 "Distance to neighbours": (strange(lambda p, d: NearestPast(p)), {**SV, "k": W(5, 1, 15)}, OWN),
 "Autoencoder": (strange(lambda p, d: Autoencoder(p, d)), {**SV, "rate": R(.03, .003, .2)}, OWN),
}
V = lambda c, *n: (lambda no, be, p: c(no, be, [p[a] for a in n]))
FINDERS.update({
 "Energy distance": (V(Energy, "limit", "frames"), {"limit": R(.6, .1, 3.), "frames": W(30, 12, 50)}, OWN),
 "Wasserstein distance": (V(Wasserstein, "limit", "frames"), {"limit": R(.6, .2, 2.5), "frames": W(30, 12, 50)}, OWN),
 "Density ratio (classifier)": (V(Kliep, "limit", "frames"), {"limit": R(2., .5, 6.), "frames": W(30, 12, 50)}, OWN),
 "Bhattacharyya distance": (V(Bhatta, "limit", "frames"), {"limit": R(.6, .1, 3.), "frames": W(30, 14, 50)}, OWN),
 "CUSUM of squares": (V(Spread, "votes", "slack"), {"votes": R(15., 4., 80.), "slack": R(.8, .3, 2.)}, OWN)})
CLUSTERERS = {
 "k-means (river)": (rcluster(_c("KMeans", n_clusters=lambda p: int(p["k"]), halflife=lambda p: p["half"], sigma=lambda p: p["sigma"], seed=lambda p: 1)), {"k": W(3, 2, 6), "half": R(.1, .01, .7), "sigma": R(.7, .2, 3.)}, "river"),
 "STREAMKMeans": (rcluster(_c("STREAMKMeans", chunk_size=lambda p: int(p["chunk"]), n_clusters=lambda p: int(p["k"]), halflife=lambda p: .5, sigma=lambda p: p["sigma"], seed=lambda p: 1)), {"k": W(3, 2, 6), "chunk": W(25, 10, 60), "sigma": R(.7, .2, 3.)}, "river"),
 "Mini-batch k-means": (MiniBatch, {"k": W(3, 2, 6)}, "scikit-learn"),
 "Frequency-sensitive learning": (Fscl, {"k": W(4, 2, 7), "spread": R(1., .3, 3.), "rate": R(.02, .003, .1)}, OWN),
 "Spherical k-means": (Sphere, {"cos": (.5, -.2, .95, lin), "rate": R(.03, .005, .2)}, OWN),
 "Two-threshold scheme": (Ttsas, {"near": R(1.2, .5, 3.5), "far": (1.6, 1.05, 2.5, lin)}, OWN),
 "Neural gas": (Gas, {"join": R(1., .3, 3.)}, OWN),
 "eClustering (density)": (Potential, {"radius": R(1.5, .5, 4.)}, OWN),
 "Dirichlet particle filter": (CrpFilter, {"alpha": R(.1, 1e-4, 3.), "evidence": R(1., .2, 5.), "stay": R(1.5, .2, 6.)}, OWN),
 "Online EM mixture": (MeanField, {"k": W(4, 2, 7), "forget": R(.005, .0005, .05)}, OWN)}

"""All candidates. A method: name -> dict(make, space, kind, source, taught, text). make(settings, session) -> (labels at the end, labels live)"""
from core import *
import methods as M, lab, streams as s, finders as f, online as o, more, sounds, taught, copy
from drive import Layers, follow, NoFinder, MOST, LEAST, MATCH, VA_DIRECTIONS, BayesianBorders
from border_finders import Cusum
from taught_list import TAUGHT
R = lambda d, a, b: (d, a, b, log); W = lambda d, a, b: (d, a, b, whole)
_ready = False
def load():
    global _ready
    if _ready: return
    M.load(); F, T = pickle.load(open(os.path.join(CACHE2, "sounds.pkl"), "rb"))
    for n in T: M.T[n] = T[n]; M.X[n] = [(q[n] - T[n]["mu"]) @ T[n]["to"] for q in F]
    _ready = True
def late(n): return lab.lates(n)
def sets(names, k): return lab.mixed(tuple(names), k)
# ------------------------------------------------ taught methods -----------------------------------------
TEACH = None                             # new recordings: a function session -> sessions to learn from
def teachers(k):
    if TEACH: return TEACH(k)
    tt = traces(); return [j for j, t in enumerate(tt[:57]) if t.kind == "real" and not set(t.recs) & set(tt[k].recs)]
SETS = [("va",), ("haralick",), ("hog",), ("rocket",), ("gabor",), ("va", "haralick"), ("va", "hog"), ("va", "haralick", "gabor", "rocket", "cepstrum", "hog")]
import numba as nb
@nb.njit(cache=True)
def _soft(x, w, visit, keep):
    n, d = x.shape; y = np.zeros((n, d)); s_ = np.zeros(d); v = 0.; o_ = 0
    for t in range(n):
        if visit[t] != o_: s_[:] = 0.; v = 0.; o_ = visit[t]
        if w[t] >= .05:
            for j in range(d): s_[j] = s_[j] * keep + w[t] * x[t, j]
            v = v * keep + w[t]
        if v > 0:
            for j in range(d): y[t, j] = s_[j] / v
    return y
def lesson(ks, names, smooth, N=1500):
    """what a taught method hears: examples of the marked recordings ks, every material equally often, in random order"""
    tt = traces(); mats = sorted({p[0] for k in ks for p in tt[k].parts}); A, B = [], []
    for k in ks:
        t = tt[k]; x, no, be, L = sets(names, k); y, nm = truth(t); q = _soft(np.ascontiguousarray(np.r_[x[L:], np.repeat(x[-1:], L, 0)] if L else x, dtype=float), t.w, t.visit, math.exp(-1 / smooth)) * np.sqrt(be / (1 + be)); ok = (y > 0) & (t.w > .05) & (t.visit > 0); A.append(q[ok]); B.append(np.array([mats.index(nm[i - 1]) for i in y[ok]], int))
    A, B = np.vstack(A), np.concatenate(B); m, sd = A.mean(0), A.std(0) + 1e-6; r = np.random.RandomState(0); at = [r.permutation(np.flatnonzero(B == c)) for c in range(len(mats))]; order = [at[c][i % len(at[c])] for i in range(N // len(mats)) for c in r.permutation(len(mats))]
    return (A[order] - m) / sd, B[order], mats, m, sd
import math
_model = {}
def teach(cls, q, k):
    """the trained model for this session (kept while the settings stay the same)"""
    ks = tuple(teachers(k)); key = (ks, id(cls), tuple(sorted((a, str(b)) for a, b in q.items())))
    if key not in _model:
        if len(_model) > 12: _model.clear()
        A, B, mats, m, sd = lesson(ks, q["sound"], q["smooth"]); z = cls(q, A.shape[1], len(mats)); [z.learn(a, int(b)) for a, b in zip(A, B)]; _model[key] = z, mats, m, sd
    return _model[key]
class Ask:
    def __init__(self, z, m, sd, every=3): self.z, self.m, self.sd, self.every = z, m, sd, every; self.n = 0; self.c = None
    def begin(self): self.n = 0
    def learn(self, y, w, pop):
        if self.n % self.every == 0: self.c = self.z.which((y - self.m) / self.sd)
        self.n += 1; return self.c
NAMES = {}
def taught_method(cls, space, adapt=False):
    def make(q, k):
        z, mats, m, sd = teach(cls, q, k); tr = traces()[k]; x, no, be, L = sets(q["sound"], k); a = Ask(z if not adapt else adapt(copy.deepcopy(z), q), m, sd); a.d = len(no)
        h = s.Frames(a, no, be, q["smooth"], q["hold"]); r = follow(tr, h, x, L); NAMES[k] = {v: mats[c] for c, v in h.names.items()}; return r
    return make, {"sound": (SETS, pick_one), "smooth": R(30., 10., 80.), "hold": W(8, 2, 25), **space}
class SelfTraining:
    """a taught model that goes on learning from its own sure answers"""
    def __init__(self, z, q): self.z, self.q = z, q; self.last = None; self.n = 0
    def which(self, x):
        c = self.z.which(x); self.n = self.n + 1 if c == self.last else 0; self.last = c
        if self.n > 8 and self.n % 3 == 0:
            for _ in range(int(self.q["own"])): self.z.learn(x, c)
        return c
class Seeded:
    """k-means whose centers begin at the taught averages and then follow the live sound"""
    def __init__(self, z, q): self.C = z.M.copy(); self.a = q["follow"]
    def which(self, x): i = int(((self.C - x) ** 2).sum(1).argmin()); self.C[i] += self.a * (x - self.C[i]); return i
class Chain:
    """hidden Markov model with taught Gauss curves: forward filter"""
    def __init__(self, z, q): z.value(np.zeros(z.d)); self.z, self.q = z, q; self.p = None
    def which(self, x):
        l = np.array(self.z.value(x), float) * self.q["evidence"]; l = np.where(self.z.seen > 0, l, -1e9); e = np.exp(l - l.max()); K = len(e); p = np.full(K, 1 / K) if self.p is None else (1 - self.q["change"]) * self.p + self.q["change"] / K; p = p * e + 1e-300; self.p = p / p.sum(); return int(self.p.argmax())
class NamedLayers(Layers):
    """borders like the others, but a taught judge names the average sound of the layer"""
    def _which(self, end):
        a, b = self._start - self._first, end - self._first; w = self._weight[b] - self._weight[a]
        if w <= 1e-9: return max(self._number, 1)
        x = (((self._sum[b] - self._sum[a]) / w)[self.cols] / self.unit * self.see - self.mu) / self.sd
        if (end + 1) % 3 and self._number and self._start == self.old: return self._number
        self.old = self._start; return int(self.judge.which(x)) + 1
def named_layers(cls, space, border="haralick", pops=True):
    def make(q, k):
        z, mats, m, sd = teach(cls, q, k); tr = traces()[k]; names = tuple(q["sound"]); both = names if border in names else names + (border,); x, no, be, L = sets(both, k); at = np.cumsum([0] + [len(M.T[n]["noise"]) for n in both]); col = [np.arange(at[i], at[i + 1]) for i, n in enumerate(both)]; bc = col[both.index(border)]; nc = np.concatenate([col[both.index(n)] for n in names]); g = q["scale"]
        class Part(Cusum):
            def step(self, t, x, w): return super().step(t, x[bc], w)
        z2 = NamedLayers(Part(no[bc] * g * g, q["limit"], q["votes"], q["smooth_b"]), no * g * g, be * g * g, 1., int(q["shortest"]), 0., q["pop"] if pops else 99., MOST, LEAST, MATCH); z2.judge, z2.mu, z2.sd, z2.cols, z2.see, z2.unit, z2.old = z, m, sd, nc, np.sqrt(be[nc] / (1 + be[nc])), g, -1
        r = follow(tr, z2, x * g, L); NAMES[k] = {i + 1: a for i, a in enumerate(mats)}; return r
    return make, {"sound": (SETS, pick_one), "smooth": R(30., 10., 80.), "limit": R(1.2, .3, 3.), "votes": R(25., 5., 80.), "smooth_b": W(35, 12, 70), "scale": R(.8, .4, 2.), "shortest": W(40, 20, 80), **({"pop": R(2.5, 1., 6.)} if pops else {}), **space}
# ------------------------------------------------ methods without labels ----------------------------------
FREE = {a: b for a, b in M.LAYER.items() if a != "pop"}
def border(cls, space, feat="va"):
    def make(q, k): return M.layers(traces()[k], lambda no, be: cls(no, be, q), feat, q, k)
    return make, {**space, **FREE}
def without_pops(name): return M._alone(name)
def with_pops(name): return M.ALL[name]
P = {}
def put(name, made, kind, source, text, taught=False):
    assert name not in P, name; P[name] = dict(make=made[0], space=made[1], kind=kind, source=source, text=text, taught=taught)
from meta import FAMILY, TEXT
FRAME = [n for n in M.ALL if M.ALL[n] and "hold" in M.ALL[n][1]]
MIX = ["VA", "VA + picture features", "HMM + pops", "HMM, many paths + pops"]
REPLACED = {"ADWIN", "KSWIN", "Page-Hinkley", "HDDM"}                           # now the published code of river
BASE = {"No borders at all"}
for n in M.ALL:
    if n in M.BATCH or n in BASE or n in REPLACED or M.ALL[n] is None or n == "Only the pops": continue
    if n in MIX: put(n, with_pops(n), "hybrid", "own" if n[:2] != "VA" else "the app VA", TEXT[n]); continue
    if n in FRAME: put(n, with_pops(n), "stream clustering" if "HMM" not in n and "HDP" not in n and "HSMM" not in n else "Markov model", "own", TEXT[n]); continue
    feature = "limit" in M.ALL[n][1] and "votes" in M.ALL[n][1] and n not in ("CUSUM", "AIC picker (earthquakes)")
    put(n if not feature else n, without_pops(n), "hybrid" if n == "CUSUM + picture features" else "sound description + CUSUM" if feature else "change detector", "own", TEXT[n])
P["Half-space trees (cluster)"] = P.pop("Half-space trees"); P["Half-space trees (cluster)"]["drop"] = True
del P["Half-space trees (cluster)"]
for n, (c, sp, src) in more.FINDERS.items(): put(n, border(c, sp), "change detector" if "strange" not in str(c) and "Strange" not in getattr(c, "__name__", "") else "anomaly detector", src, (c.__doc__ or "").split("\n")[0] if isinstance(c, type) else "")
for n, (c, sp, src) in more.CLUSTERERS.items(): put(n, M.frames((lambda c: lambda q, no, be: c(q))(c), sp), "stream clustering", src, (c.__doc__ or "").strip().split("\n")[0])
DESC = {"hjorth": "Hjorth parameters", "shape": "Spectral shape", "area": "Log area ratios (LPC)", "modulation": "Modulation spectrum", "rasta": "RASTA", "codebook": "Bag of sounds (codebook)", "nmf": "Sound parts (NMF)", "variogram": "Variogram", "crest": "Crest factor and entropy"}
for n, name in DESC.items():
    mk, sp = M.cusum(n); put(name, (mk, {a: b for a, b in sp.items() if a != "pop"}), "sound description + CUSUM", "own", (sounds.NEW[n].__doc__ or "").split("\n")[0])
for n, (c, sp, src, text) in TAUGHT.items():
    if n == "Stochastic gradient tree": continue                                  # failed the function test
    put(n, taught_method(c, sp), "taught classifier", src, text, True)
# --- hybrids ---------------------------------------------------------------------------------------------------
put("Only the pops", with_pops("Only the pops"), "change detector", "the app VA", "a border is where the needle breaks through")
for n in ("Haralick", "HOG", "LBP", "Gabor filters", "Recurrence (RQA)", "Cepstrum (MFCC)", "Tamura texture", "ROCKET", "MiniRocket", "Acoustic emission hits", "CUSUM", "Scattering transform", "Wavelet packets", "Bayesian change points", "Switching Kalman (IMM)", "Shiryaev-Roberts", "ChangeFinder", "Subspace tracking (Oja)", "Spectral flux", "Kernel Scan-B (MMD)"):
    put(n + " + pops", with_pops(n), "hybrid", "own", TEXT[n] + "; or a pop")
for n, name in (("modulation", "Modulation spectrum + pops"), ("variogram", "Variogram + pops"), ("codebook", "Bag of sounds + pops")): put(name, M.cusum(n), "hybrid", "own", DESC[n] + "; or a pop")
t_ = taught; SH = {"shrink": R(.1, .003, .95)}
put("HMM (taught)", taught_method(t_.Lda, {**SH, "evidence": R(.2, .01, 2.), "change": R(.01, 1e-5, .1)}, Chain), "hybrid", "own", "taught Gauss curves in a hidden Markov model", True)
put("k-means (taught start)", taught_method(t_.Ncm, {"follow": R(.02, .002, .2)}, Seeded), "hybrid", "own", "centers begin at the taught averages, then follow the live sound", True)
put("LDA (self-training)", taught_method(t_.Lda, {**SH, "own": W(5, 1, 30)}, SelfTraining), "hybrid", "own", "taught, then it goes on learning from its own sure answers", True)
put("GLVQ (self-training)", taught_method(t_.Glvq, {"rate": R(.05, .005, .3), "each": W(4, 1, 10), "own": W(2, 1, 10)}, SelfTraining), "hybrid", "own", "taught prototypes that go on learning live", True)
for n, c, sp in (("nearest mean", t_.Ncm, {}), ("LDA", t_.Lda, SH), ("QDA", t_.Qda, SH), ("naive Bayes", t_.Bayes, {}), ("kNN", t_.SamKnn, {"k": W(7, 1, 30)}), ("ridge", t_.Rls, {"ridge": R(1., .01, 100.)}), ("neural network", t_.Network, {"neurons": W(16, 6, 48), "rate": R(.01, .001, .05)}), ("random features", t_.Fourier, {"neurons": W(100, 40, 200), "ridge": R(.1, .001, 10.), "width": R(1., .3, 3.)})):
    put(f"Layers + {n} (taught)", named_layers(c, sp), "hybrid", "own", f"borders by texture and pops, then {n} names the whole layer", True)
def _vact(q, k):
    import fourth; from last import VACT
    if not getattr(_vact, "ready", False): fourth.prepare(); _vact.ready = True
    return VACT(q, k)
put("VACT without marks", (_vact, {'limit': (1.2, 0.3, 3.0, 'log'), 'votes': (25.0, 5.0, 80.0, 'log'), 'smooth': (35, 12, 70, 'whole'), 'scale': (0.8, 0.5, 2.5, 'log'), 'new': (1.0, 0.3, 3.0, 'log'), 'shortest': (40, 20, 80, 'whole'), 'again': (20.0, 5.0, 60.0, 'log'), 'pop': (2.5, 1.0, 6.0, 'log'), 'settle': (40, 30, 45, 'whole'), 'new2': (1.0, 0.1, 8.0, 'log'), 'order': (1.0, 0.05, 8.0, 'log'), 'limit2': (1.6, 0.4, 4.0, 'log'), 'votes2': (40.0, 10.0, 80.0, 'lin')}), "hybrid", "own", "VACT 1: texture, color and pops find borders, whole layers are compared, second look at every pause")
FAILED = ["Shiryaev-Roberts", "Shiryaev-Roberts + pops", "SOINN", "k-means (river)", "STREAMKMeans", "eClustering (density)", "Mini-batch k-means", "Neural gas", "Online EM mixture"]
for n in FAILED: del P[n]                 # below 80 points on the artificial sounds with every setting (check_all.py)
if __name__ == "__main__":
    import collections; print(len(P), collections.Counter(v["kind"] for v in P.values())); print([n for n, v in P.items() if not v["text"]])

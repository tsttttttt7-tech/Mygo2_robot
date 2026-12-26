"""Border finders: "has the needle entered another layer, and when?" Live: only the past is used.

x: numbers that describe the sound, in units of the usual change of one tissue; w: how much was
heard. noise: variance of one frame (already divided by TISSUE_EVIDENCE because neighbouring frames
overlap), between: variance of different tissues. Most of them look at the frames heard since the
last border (`Look`), every EVERY frames."""
import numpy as np, math, numba as nb
from border_finders import Cusum, BayesianBorders
J = nb.njit(cache=True)
HEARD = .05

class Look:
    """Collects what was heard since the last border and asks `ask(X, W, noise, between, p)` for the
    index of a border (or -1)."""
    memory = None
    def __init__(self, ask, noise, between, p, every=3, longest=350):
        self.ask, self.noise, self.between = ask, np.asarray(noise, float), np.asarray(between, float)
        self.p, self.every, self.longest = np.atleast_1d(np.asarray(p, float)), every, longest
        self.alt = None                         # other numbers to look at instead of x
        self.start()
    def start(self):
        self.X, self.W, self.T, self.n = None, np.zeros(1024), np.zeros(1024, int), 0
    def border(self, cut):
        """a border was accepted at this frame: forget what was before"""
        k = int(np.searchsorted(self.T[:self.n], cut))
        self._keep(k)
    def _keep(self, k):
        if k > 0 and self.X is not None:
            m = self.n - k
            self.X[:m] = self.X[k:self.n].copy(); self.W[:m] = self.W[k:self.n].copy(); self.T[:m] = self.T[k:self.n].copy(); self.n = m
    def step(self, t, x, w):
        if w < HEARD: return None
        if self.alt is not None: x = self.alt[t]
        if self.X is None: self.X = np.zeros((1024, len(x)))
        if self.n == 1024: self._keep(1024 - self.longest)
        self.X[self.n], self.W[self.n], self.T[self.n] = x, w, t; self.n += 1
        if self.n % self.every or self.n < 16: return None
        a = max(0, self.n - self.longest)
        k = self.ask(self.X[a:self.n], self.W[a:self.n], self.noise, self.between, self.p)
        return None if k <= 0 else int(self.T[a + k])

@J
def _sums(X, W):
    n, d = X.shape; S = np.zeros((n + 1, d)); C = np.zeros(n + 1)
    for i in range(n):
        C[i + 1] = C[i] + W[i]
        for j in range(d): S[i + 1, j] = S[i, j] + W[i] * X[i, j]
    return S, C

# ---- the old list ------------------------------------------------------------------------------
@J
def likelihood(X, W, noise, between, p):
    """Likelihood ratio, one step: two tissues or one? p = proof needed, change allowed inside"""
    S, C = _sums(X, W); n, d = X.shape; best, at = p[0], -1
    for k in range(8, n - 6):
        a, b = C[k], C[n] - C[k]; v = 0.0
        if a < 5 or b < 5: continue
        for j in range(d):
            same = noise[j] * (1 / a + 1 / b) + p[1]; other = same + 2 * between[j]
            s = S[k, j] / a - (S[n, j] - S[k, j]) / b; v += .5 * (s * s * (1 / same - 1 / other) - np.log(other / same))
        if v > best: best, at = v, k
    return at
@J
def foote(X, W, noise, between, p):
    """Self-similarity (Foote 2000): a checkerboard slides along the diagonal. p = size, novelty"""
    L = int(p[0]); n, d = X.shape
    if n < 2 * L + 8: return -1
    best, at = 0.0, -1
    for c in range(n - L - 8, n - L + 1):
        s = 0.; z = 0.
        for i in range(-L, L):
            for j in range(-L, i):
                q = 0.
                for m in range(d): q += (X[c + i, m] - X[c + j, m]) ** 2 / (1 + .19 * noise[m])
                g = np.exp(-(i * i + j * j) / (.5 * L * L)); z += g
                s += g * np.exp(-q / (2 * d)) * (1 if (i < 0) == (j < 0) else -1)
        s /= z
        if s > best: best, at = s, c
    return at if best > p[1] and at < n - L else -1          # it has begun to fall again
@J
def _segcost(X, W, noise, m):
    """cost of every stretch of blocks (m frames each) around its own average"""
    n, d = X.shape; b = n // m; o = n - b * m
    S = np.zeros((b + 1, d)); Q = np.zeros((b + 1, d)); C = np.zeros(b + 1)
    for i in range(b):
        for q in range(o + i * m, o + (i + 1) * m):
            C[i + 1] += W[q]
            for j in range(d): S[i + 1, j] += W[q] * X[q, j]; Q[i + 1, j] += W[q] * X[q, j] ** 2
    for i in range(b): C[i + 1] += C[i]; S[i + 1] += S[i]; Q[i + 1] += Q[i]
    return S, Q, C, b, o
@J
def mumford(X, W, noise, between, p):
    """Mumford-Shah: the picture consists of smooth pieces. The best cut into pieces, by dynamic
    programming. p = price of a border, change allowed inside a piece"""
    S, Q, C, b, o = _segcost(X, W, noise, 4)
    if b < 5: return -1
    F = np.full(b + 1, 1e300); F[0] = -p[0]; last = np.zeros(b + 1, nb.int64); d = X.shape[1]
    for e in range(1, b + 1):
        for s in range(0, e):
            if (e - s < 3) and s > 0: continue
            w = C[e] - C[s]; c = 0.
            for j in range(d):
                m = S[e, j] - S[s, j]; c += (Q[e, j] - Q[s, j] - m * m / w) / (noise[j] + p[1] * w * .19)
            if F[s] + c + p[0] < F[e]: F[e] = F[s] + c + p[0]; last[e] = s
    return o + 4 * last[b] if last[b] > 0 else -1
@J
def joining(X, W, noise, between, p):
    """Soil layers: neighbours are joined, the most alike first, until all are different enough"""
    S, Q, C, b, o = _segcost(X, W, noise, 5)
    if b < 4: return -1
    edge = [i for i in range(b + 1)]
    while len(edge) > 2:
        best, at = 1e300, -1
        for i in range(1, len(edge) - 1):
            a, m, e = edge[i - 1], edge[i], edge[i + 1]; w1, w2 = C[m] - C[a], C[e] - C[m]; v = 0.
            for j in range(X.shape[1]):
                g = (S[m, j] - S[a, j]) / w1 - (S[e, j] - S[m, j]) / w2; v += g * g / (noise[j] * (1 / w1 + 1 / w2) + 1)
            if v < best: best, at = v, i
        if best > p[0]: break
        edge.pop(at)
    if len(edge) > 2 and edge[-1] - edge[-2] >= 3: return o + 5 * edge[-2]
    return -1
@J
def wavemax(X, W, noise, between, p):
    """Wavelet maxima (soil probing): a border is a maximum of the change at the same place on
    several scales. p = strength"""
    n, d = X.shape; S, C = _sums(X, W); votes = np.zeros(n); scales = (8, 14, 24, 42)
    for a in scales:
        best, at = p[0], -1
        for k in range(max(8, n - 90), n - 7):
            l, r = max(0, k - a), min(n, k + a); w1, w2 = C[k] - C[l], C[r] - C[k]
            if w1 < 3 or w2 < 3 or (r - k) < min(a, 20): continue
            v = 0.
            for j in range(d):
                g = (S[k, j] - S[l, j]) / w1 - (S[r, j] - S[k, j]) / w2; v += g * g / (noise[j] * (1 / w1 + 1 / w2) + 1)
            v /= d
            if v > best: best, at = v, k
        if at > 0:
            for q in range(max(0, at - a // 2), min(n, at + a // 2 + 1)): votes[q] += 1. - abs(q - at) / (2. * a)
    k = int(np.argmax(votes))
    return k if votes[k] > 2.2 else -1
@J
def clasp(X, W, noise, between, p):
    """ClaSS: can a nearest-neighbour rule tell "before" from "after"? p = score needed, width"""
    m = int(p[1]); n = X.shape[0] - m + 1; d = X.shape[1]
    if n < 30: return -1
    Y = np.zeros((n, d))
    for i in range(n):
        for q in range(m): Y[i] += X[i + q] / m
    N = np.zeros((n, 3), nb.int64)
    for i in range(n):
        b = np.full(3, 1e300)
        for j in range(n):
            if abs(i - j) < m: continue
            q = 0.
            for z in range(d): q += (Y[i, z] - Y[j, z]) ** 2 / (1 + .19 * noise[z])
            if q < b[2]:
                k = 2
                while k > 0 and q < b[k - 1]: b[k] = b[k - 1]; N[i, k] = N[i, k - 1]; k -= 1
                b[k] = q; N[i, k] = j
    best, at = p[0], -1
    for k in range(12, n - 12, 2):
        t0 = t1 = f0 = f1 = 0
        for i in range(n):
            r = (N[i, 0] >= k) + (N[i, 1] >= k) + (N[i, 2] >= k) >= 2
            if i >= k: t1 += r; f0 += not r
            else: t0 += not r; f1 += r
        s = t0 / max(2. * t0 + f0 + f1, 1) + t1 / max(2. * t1 + f0 + f1, 1)
        if s > best: best, at = s, k
    return at + m // 2 if at > 0 else -1
class Blocks:
    """Speaker recognition: blocks of fixed length; each is compared with the layer so far"""
    memory = None
    def __init__(self, noise, between, p): self.n, self.b, self.p = noise, between, p; self.start()
    def start(self): self.S, self.w, self.s, self.v, self.k, self.t0 = 0., 0., 0., 0., 0, None
    def border(self, cut): self.S, self.w = 0., 0.
    def step(self, t, x, w):
        if self.k == 0: self.t0 = t
        self.s, self.v, self.k = self.s + w * x, self.v + w, self.k + 1
        if self.k < self.p[1]: return None
        out = None
        if self.v > .5:
            if self.w > 1:
                same = self.n * (1 / self.w + 1 / self.v) + 1; other = same + 2 * self.b; g = self.S / self.w - self.s / self.v
                if .5 * (g * g * (1 / same - 1 / other) - np.log(other / same)).sum() > self.p[0]: out = self.t0
            if out is None: self.S, self.w = self.S + self.s, self.w + self.v
            else: self.next = (self.s, self.v)
        s, v = self.s, self.v; self.s, self.v, self.k = 0., 0., 0
        if out is not None: self.S, self.w = s, v
        return out
class Video:
    """Video background model (Stauffer & Grimson): every band has its usual levels (3 Gaussians). Too
    many bands off their usual level for too long = a new scene. p = share of the bands, frames"""
    memory = None
    def __init__(self, noise, between, p): self.p = p; self.alt = None; self.start()
    def start(self): self.m = None; self.off = 0
    def step(self, t, x, w):
        if w < HEARD: return None
        x = self.alt[t]
        if self.m is None:
            self.m = np.tile(x, (3, 1)) + np.array([[0.], [8], [-8]]); self.v = np.full((3, x.size), 30.); self.c = np.tile([[.8], [.1], [.1]], (1, x.size)); self.k = 0
        self.k += 1; z = (x - self.m) ** 2 / self.v; ok = z < 6.25; hit = np.where(ok, self.c, -1).argmax(0); any_ = ok.any(0)
        r = max(.02, 1. / self.k); j = np.arange(x.size)
        bg = any_ & (self.c[hit, j] > .25); self.c *= 1 - r
        a, b = hit[any_], j[any_]; self.c[a, b] += r
        q = np.minimum(1, r / np.maximum(self.c[a, b], .05)); dlt = x[b] - self.m[a, b]; self.m[a, b] += q * dlt; self.v[a, b] = np.maximum(self.v[a, b] + q * (dlt ** 2 - self.v[a, b]), 9)
        worst = self.c.argmin(0); new = j[~any_]; self.m[worst[new], new] = x[new]; self.v[worst[new], new] = 30; self.c[worst[new], new] = .05
        self.c /= self.c.sum(0)
        self.off = max(0, self.off + (1 if 1 - bg.mean() > self.p[0] else -1))
        if self.off == 1: self.t0 = t
        if self.off >= self.p[1]: self.start(); return self.t0
        return None
class Newma:
    """NEWMA (Keriven 2020): a fast and a slow average of random features drift apart. p = how many
    times the usual distance, fast forgetting (frames)"""
    memory = None
    def __init__(self, noise, between, p):
        r = np.random.RandomState(0); self.p = p; d = len(noise)
        self.O = r.randn(d, 80) / np.sqrt(1 + .19 * noise)[:, None] / math.sqrt(d); self.start()
    def start(self): self.a = self.b = None; self.k = 0; self.m, self.v = 0., 0.
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        z = x @ self.O; z = np.r_[np.cos(z), np.sin(z)] / math.sqrt(80)
        if self.a is None: self.a, self.b = z.copy(), z.copy()
        f = 1 / self.p[1]; self.a += f * (z - self.a); self.b += f / 4 * (z - self.b); self.k += 1
        s = float(((self.a - self.b) ** 2).sum()); out = None
        if self.k > 2 * self.p[1] and s > self.m + self.p[0] * math.sqrt(self.v) + 1e-3: out = max(0, int(t - self.p[1]))
        q = max(.02, 1 / self.k); self.v += q * ((s - self.m) ** 2 - self.v); self.m += q * (s - self.m)
        return out
class Regions:
    """An image method cuts the wavelet picture into regions; similar neighbours are joined. Where most
    bands change their region at the same time, there is a border. p = share of bands, dB, size"""
    memory = None
    def __init__(self, how, p): self.how, self.p, self.alt = how, p, None; self.start()
    def start(self): self.T = []
    def border(self, cut): self.T = [t for t in self.T if t >= cut]
    def step(self, t, x, w):
        if w < HEARD: return None
        self.T.append(t); n = len(self.T)
        if n % 10 or n < 48: return None
        at = np.array(self.T[-240:]); k = at.size // 4; at = at[at.size - 4 * k:]
        img = self.alt[at].reshape(k, 4, 26).mean(1); c = self.how(img / 60., self.p)
        lab = _merge(c, img, self.p[1]); f = (lab[:-3] != lab[3:]).mean(1)          # column i-1 against i+2
        f[:2] = 0; i = int(np.argmax(f)); return int(at[4 * (i + 2)]) if f[i] > self.p[0] and i < k - 5 else None
def _merge(lab, img, near):
    """join neighbouring regions whose average levels differ by less than `near` dB"""
    lab = np.unique(lab, return_inverse=True)[1].reshape(img.shape); n = lab.max() + 1
    s, c = np.bincount(lab.ravel(), img.ravel(), n), np.bincount(lab.ravel(), minlength=n).astype(float); up = np.arange(n)
    e = {(min(a, b), max(a, b)) for A, B in ((lab[1:], lab[:-1]), (lab[:, 1:], lab[:, :-1])) for a, b in zip(A.ravel().tolist(), B.ravel().tolist()) if a != b}
    def root(i):
        while up[i] != i: i = up[i]
        return i
    while e:
        q = {(a, b): abs(s[a] / c[a] - s[b] / c[b]) for a, b in e}; (a, b), v = min(q.items(), key=lambda z: z[1])
        if v > near: break
        s[a] += s[b]; c[a] += c[b]; up[b] = a
        e = {(min(x, y), max(x, y)) for x, y in ((a if x == b else x, a if y == b else y) for x, y in e) if x != y}
    return np.array([root(i) for i in range(n)])[lab]
def felzenszwalb(img, p):
    from skimage.segmentation import felzenszwalb as f
    return f(img, scale=p[2] / 10., sigma=.6, min_size=12, channel_axis=None)

# ---- the new list ------------------------------------------------------------------------------
@J
def hinkley(X, W, noise, between, p):
    """Page-Hinkley (1971): sum of what is above the running mean + delta, against its minimum; both
    ways, in every direction. p = lambda, delta"""
    n, d = X.shape; best, at = p[0], -1
    for j in range(d):
        s = 1 / np.sqrt(1 + .19 * noise[j]); m = 0.; c = 0.
        for sign in (-1., 1.):
            m = c = u = 0.; low = 0.; k = 0
            for i in range(n):
                z = X[i, j] * s * sign; c += W[i]; m += W[i] / c * (z - m); u += W[i] * (z - m - p[1])
                if u < low: low, k = u, i + 1
            if u - low > best and k > 5: best, at = u - low, k
    return at if at < n else -1
@J
def shiryaev(X, W, noise, between, p):
    """Shiryaev-Roberts: the odds of all possible beginnings are ADDED up. p = log odds, evidence"""
    n, d = X.shape; m = np.zeros(d); c = 0.; r = -30.; k = 0
    for i in range(n):
        if c > 5:
            l = 0.
            for j in range(d):
                a = noise[j] / p[1] + 1; b = a + between[j]; g = X[i, j] - m[j]; l += .5 * W[i] * (g * g * (1 / a - 1 / b) - np.log(b / a))
            r = np.log1p(np.exp(min(r, 50.))) + l
            if r <= 0: k = i
            if r > p[0]: return max(k, 1)
        if r <= .3 * p[0]:
            c += W[i]
            for j in range(d): m[j] += W[i] / c * (X[i, j] - m[j])
    return -1
@J
def ewma(X, W, noise, between, p):
    """EWMA chart (Roberts 1959): alarm when the moving average leaves its limits. p = limit, frames"""
    n, d = X.shape; m = np.zeros(d); c = 0.; z = np.zeros(d); lam = 1 / p[1]; k = 0
    for i in range(n):
        if i == 0: z[:] = X[0]
        s = 0.
        for j in range(d):
            z[j] += lam * W[i] * (X[i, j] - z[j]); v = noise[j] * lam / (2 - lam) + .5
            s += (z[j] - m[j]) ** 2 / v
        s /= d
        if c < 8 or s < .5 * p[0]: k = i
        if c < 8 or s < .7 * p[0]:
            c += W[i]
            for j in range(d): m[j] += W[i] / c * (X[i, j] - m[j])
        elif s > p[0]: return max(1, k - int(p[1] / 2))
    return -1
@J
def adwin(X, W, noise, between, p):
    """ADWIN (Bifet & Gavalda 2007): cut the window where two parts differ more than chance allows
    (bound with variance). p = -log10(delta)"""
    n, d = X.shape; S, C = _sums(X, W); best, at = 1., -1; dl = 10. ** -p[0] / (np.log(n + 1.) * d)
    for j in range(d):
        v = 0.; mu = S[n, j] / C[n]
        for i in range(n): v += W[i] * (X[i, j] - mu) ** 2
        v /= C[n]
        for k in range(8, n - 7):
            a, b = C[k] / 4, (C[n] - C[k]) / 4                       # 4 neighbouring frames = 1 look
            if a < 1.5 or b < 1.5: continue
            m = 1 / (1 / a + 1 / b); L = np.log(2 / dl)
            e = np.sqrt(2 / m * v * L) + 2 / (3 * m) * L + p[1]
            g = abs(S[k, j] / C[k] - (S[n, j] - S[k, j]) / (C[n] - C[k])) / e
            if g > best: best, at = g, k
    return at
@J
def kswin(X, W, noise, between, p):
    """KSWIN (Raab 2020): Kolmogorov-Smirnov test, newest frames against earlier ones. p = -log10(alpha),
    frames"""
    r = int(p[1]); n, d = X.shape
    if n < 2 * r + 5: return -1
    m = n - r; ne = (r / 3.) * (m / 3.) / (r / 3. + m / 3.); lim = np.sqrt(-.5 * np.log(10. ** -p[0] / 2 / d) / ne)
    for j in range(d):
        a, b = np.sort(X[:m, j]), np.sort(X[m:, j]); i = k = 0; D = 0.
        while i < m and k < r:
            if a[i] <= b[k]: i += 1
            else: k += 1
            D = max(D, abs(i / m - k / r))
        if D > lim: return m
    return -1
@J
def focus(X, W, noise, between, p):
    """FOCuS (Romano 2021): CUSUM for every possible size of change at once, for each direction. The original
    prunes the candidates to be fast; here all are looked at, which gives the same maximum. p = limit"""
    n, d = X.shape; S, C = _sums(X, W); best, at = p[0], -1
    for k in range(6, n - 5):
        a, b = C[k], C[n] - C[k]
        if a < 4 or b < 4: continue
        for j in range(d):
            g = S[k, j] / a - (S[n, j] - S[k, j]) / b; v = g * g / (noise[j] * (1 / a + 1 / b) + p[1]) / 2
            if v > best: best, at = v, k
    return at
class ModelSelection:
    """BOCPDMS (Knoblauch & Damoulas 2018): "since when?" AND "which kind of layer?" - steady, usual, crackling
    (three sizes of wobble). p = chance, evidence, memory"""
    memory = None
    def __init__(self, noise, between, p):
        self.wob = np.array([.4, 1., 3.])[:, None, None] * np.asarray(noise)[None, None] / p[1]; self.wide = 1 + np.asarray(between); self.h = math.log(p[0]); self.s = math.log(1 - p[0]); self.M = int(p[2])
        self.usual, self.heard = np.zeros(len(noise)), 0.; self.start()
    def reset(self): self.usual, self.heard = self.usual * 0, 0.; self.start()
    def start(self): self.lp = None; self.old = 0
    def step(self, t, x, w):
        if self.lp is None:
            self.mean, self.var, self.lp = np.tile(self.usual, (3, 1, 1)), np.tile(self.wide, (3, 1, 1)), np.full((3, 1), -math.log(3))
        wob = self.wob / w; v = self.var + wob; g = x - self.mean; fit = self.lp - .5 * (np.log(v) + g * g / v).sum(2)
        top = self.lp.max(); total = top + math.log(np.exp(self.lp - top).sum()); v0 = self.wide + wob[:, 0]; g0 = x - self.usual
        new = total + self.h - math.log(3) - .5 * (np.log(v0) + g0 * g0 / v0).sum(1)
        l, l0 = self.var / v, self.wide / v0
        self.mean = np.concatenate([(self.usual + l0 * g0)[:, None], self.mean + l * g], 1); self.var = np.concatenate([(self.wide * (1 - l0))[:, None], self.var * (1 - l)], 1)
        lp = np.concatenate([new[:, None], fit + self.s], 1)
        if lp.shape[1] > self.M:
            keep = lp[:, -1] > lp[:, -2]
            for q in (self.mean, self.var, lp): q[keep, -2] = q[keep, -1]
            self.mean, self.var, lp = self.mean[:, :-1], self.var[:, :-1], lp[:, :-1]
        self.lp = lp - lp.max(); best = int(self.lp.max(0).argmax()); self.heard += w; self.usual = self.usual + g0 * min(1, w / max(self.heard, 1))
        out = t - best if best < self.old - 3 else None; self.old = best; return out
@J
def _k(X, i, j, s):
    q = 0.
    for m in range(X.shape[1]): q += (X[i, m] - X[j, m]) ** 2 * s[m]
    return np.exp(-q)
@J
def scanb(X, W, noise, between, p):
    """Kernel Scan-B (Li 2015): distance (MMD) between the newest block and several blocks before. p = limit, B"""
    B = int(p[1]); n = X.shape[0]; N = min((n - B) // B, 5)
    if N < 1: return -1
    s = 1 / (2. * X.shape[1] * (1 + .19 * noise)); yy = 0.; a = n - B
    for i in range(a, n):
        for j in range(a, i): yy += _k(X, i, j, s)
    yy /= B * (B - 1) / 2; tot = 0.
    for b in range(N):
        o = a - (b + 1) * B; xx = xy = 0.
        for i in range(B):
            for j in range(B):
                if j < i: xx += _k(X, o + i, o + j, s)
                xy += _k(X, o + i, a + j, s)
        tot += xx / (B * (B - 1) / 2) + yy - 2 * xy / B / B
    return a if tot / N > p[0] else -1
@J
def _pe(A, B, s, al):
    """relative Pearson divergence, both densities seen through kernels at the points of A"""
    n, m = A.shape[0], B.shape[0]; Z = np.concatenate((A, B)); K = np.zeros((n + m, n))
    for i in range(n + m):
        for j in range(n): K[i, j] = _k(Z, i, j, s)
    P, Q = K[:n], K[n:]; H = al / n * (P.T @ P) + (1 - al) / m * (Q.T @ Q); h = np.zeros(n)
    for j in range(n): h[j] = P[:, j].mean(); H[j, j] += .1
    th = np.linalg.solve(H, h); gp, gq = P @ th, Q @ th
    return -al / 2 * (gp ** 2).mean() - (1 - al) / 2 * (gq ** 2).mean() + gp.mean() - .5
@J
def rulsif(X, W, noise, between, p):
    """RuLSIF (Liu 2013): ratio of the densities of two neighbouring windows, both ways. p = limit, frames"""
    m = int(p[1]); n = X.shape[0]
    if n < 2 * m: return -1
    A, B = np.ascontiguousarray(X[n - 2 * m:n - m]), np.ascontiguousarray(X[n - m:]); s = 1 / (X.shape[1] * (1 + .19 * noise))
    return n - m if _pe(A, B, s, .1) + _pe(B, A, s, .1) > p[0] else -1
@J
def sst(X, W, noise, between, p):
    """Singular spectrum transformation (Ide & Inoue 2005): does the main pattern of the future lie in the
    patterns of the past? p = limit, length"""
    L = int(p[1]); n = X.shape[0]; K = L
    if n < 4 * L: return -1
    c = n - 2 * L + 1; tot = 0.; we = 0.
    for j in range(4):
        P, F = np.zeros((L, K)), np.zeros((L, K)); q = X[c - 2 * L:, j]; mu = q[:2 * L].mean(); sd = np.sqrt(1 + .19 * noise[j])
        for a in range(L):
            for b in range(K): P[a, b] = 1 + (q[a + b] - mu) / sd / 2; F[a, b] = 1 + (q[2 * L + a + b - 1] - mu) / sd / 2
        U = np.linalg.svd(P)[0]; V = np.linalg.svd(F)[0][:, 0]; a = U[:, 0] @ V; b = U[:, 1] @ V
        g = abs(F.mean() - P.mean()); tot += (1 - a * a - b * b + .05) * g; 
    return c if tot > p[0] else -1
@J
def floss(X, W, noise, between, p):
    """FLOSS (Gharghabi 2017): arcs from every short pattern to its most similar one; few arcs cross a border.
    p = limit, length"""
    m = int(p[1]); n = X.shape[0] - m + 1; d = X.shape[1]
    if n < 5 * m: return -1
    D = np.zeros((X.shape[0], X.shape[0])); s = 1 / (1 + .19 * noise)
    for i in range(X.shape[0]):
        for j in range(i):
            q = 0.
            for z in range(d): q += (X[i, z] - X[j, z]) ** 2 * s[z]
            D[i, j] = D[j, i] = q
    arc = np.zeros(n + 1); near = np.full(n, 1e300); to = np.zeros(n, nb.int64)
    for off in range(m, n):
        q = 0.
        for k in range(m): q += D[k + off, k]
        for i in range(n - off):
            if i > 0: q += D[i + off + m - 1, i + m - 1] - D[i + off - 1, i - 1]
            if q < near[i]: near[i] = q; to[i] = i + off
            if q < near[i + off]: near[i + off] = q; to[i + off] = i
    for i in range(n): a, b = min(i, to[i]), max(i, to[i]); arc[a] += 1; arc[b] -= 1
    best, at, c = p[0], -1, 0.
    for i in range(n):
        c += arc[i]
        if i < 1.5 * m or i > n - 1.5 * m: continue
        v = c / (2. * i * (n - i) / n)
        if v < best: best, at = v, i
    return at + m // 2 if at > 0 else -1
@J
def cpm(X, W, noise, between, p):
    """Change point model without a distribution (Ross & Adams 2012): Mann-Whitney at every possible border.
    p = limit"""
    n, d = X.shape; T = np.zeros(n)
    for j in range(d):
        r = np.zeros(n); r[np.argsort(X[:, j])] = np.arange(1., n + 1); s = 0.
        for k in range(1, n):
            s += r[k - 1]
            if k >= 8 and k <= n - 6: T[k] += (s - k * (n + 1) / 2) ** 2 / (k * (n - k) * (n + 1) / 12.) / 4
    k = int(np.argmax(T)); return k if T[k] / d > p[0] else -1
@J
def _ar(r, o):
    a = np.zeros(o + 1); a[0] = 1; e = r[0] * 1.001 + 1e-14
    for i in range(1, o + 1):
        k = r[i]
        for j in range(1, i): k += a[j] * r[i - j]
        k = -k / e; b = a.copy()
        for j in range(1, i): b[j] = a[j] + k * a[i - j]
        b[i] = k; a = b; e *= max(1 - k * k, 1e-6)
    return a
@J
def divergence(X, W, noise, between, p):
    """Two AR models of the sound itself, one of the whole layer, one of the last moments (Basseville & Benveniste
    1983), Hinkley test on their divergence. X = autocorrelation of every frame. p = limit, bias, frames"""
    n = X.shape[0]; o = X.shape[1] - 1; m = int(p[2]); long = np.zeros(o + 1); short = np.zeros(o + 1); V = 0.; top = 0.; k = 0
    for i in range(n):
        long += X[i]; short += X[i]
        if i >= m: short -= X[i - m]
        if i < 2 * m: continue
        a, b = _ar(long / (i + 1), o), _ar(short / m, o); s0 = s1 = e0 = e1 = 0.; L, S, Y = long / (i + 1), short / m, X[i]
        for u in range(o + 1):
            for v in range(o + 1):
                q = abs(u - v); s0 += a[u] * a[v] * L[q]; s1 += b[u] * b[v] * S[q]; e0 += a[u] * a[v] * Y[q]; e1 += a[u] * b[v] * Y[q]
        s0, s1 = s0 + 1e-13, s1 + 1e-13; q = s0 / s1
        g = .5 * (2 * e1 / s1 - (1 + q) * e0 / s0 + 1 - q)
        V += max(min(g, 5.), -5.) + p[1]
        if V > top: top, k = V, i
        if top - V > p[0]: return max(1, k - m // 2)
    return -1
@J
def distbic(X, W, noise, between, p):
    """BIC (Chen & Gopalakrishnan 1998): one Gaussian with full covariance, or two? p = weight of the price"""
    n, d = X.shape
    if n < 40: return -1
    S = np.zeros((n + 1, d)); Q = np.zeros((n + 1, d, d))
    for i in range(n):
        S[i + 1] = S[i] + X[i]
        for a in range(d):
            for b in range(d): Q[i + 1, a, b] = Q[i, a, b] + X[i, a] * X[i, b]
    def_ = np.eye(d) * .5
    def ld(a, b):
        m = b - a; u = (S[b] - S[a]) / m; C = (Q[b] - Q[a]) / m - np.outer(u, u) + def_
        return m * np.linalg.slogdet(C)[1]
    whole = ld(0, n); price = p[0] * .5 * (d + d * (d + 1) / 2) * np.log(n) * 4; best, at = 0., -1       # 4 frames = 1 look
    for k in range(15, n - 14, 2):
        v = .5 * (whole - ld(0, k) - ld(k, n)) - price
        if v > best: best, at = v, k
    return at
class Switching:
    """Interacting multiple models (Blom & Bar-Shalom 1988): a Kalman filter for "calm" and one for "jump" run at the
    same time. p = probability of "jump", its size, chance"""
    memory = None
    def __init__(self, noise, between, p):
        self.R = np.asarray(noise); self.Q = np.array([np.full(len(noise), .003), p[1] * np.asarray(between)]); self.p = p; self.start()
    def start(self): self.x = None; self.on = None
    def step(self, t, x, w):
        d = self.R.size
        if self.x is None: self.x, self.P, self.m = np.tile(x, (2, 1)), np.tile(self.R, (2, 1)), np.array([.95, .05]); return None
        h = self.p[2]; T = np.array([[1 - h, h], [.15, .85]]); c = self.m @ T; mix = T * self.m[:, None] / c
        x0 = mix.T @ self.x; P0 = np.array([sum(mix[i, j] * (self.P[i] + (self.x[i] - x0[j]) ** 2) for i in (0, 1)) for j in (0, 1)]) + self.Q
        S = P0 + self.R / w; g = x - x0; ll = -.5 * (np.log(S) + g * g / S).sum(1); K = P0 / S
        self.x, self.P = x0 + K * g, P0 * (1 - K); m = c * np.exp(ll - ll.max()); self.m = m / m.sum()
        if self.m[1] > self.p[0]:
            if self.on is None: self.on = t; return max(0, t - 2)
        elif self.m[1] < .5 * self.p[0]: self.on = None
        return None
class Innovation:
    """Kalman innovation test (Mehra & Peschon 1971): are the prediction errors of the last frames larger than they
    should be? p = limit, frames, drift"""
    memory = None
    def __init__(self, noise, between, p): self.R, self.p = np.asarray(noise), p; self.start()
    def start(self): self.x = None; self.e = []
    def border(self, cut): self.start()
    def step(self, t, x, w):
        if w < HEARD: return None
        if self.x is None: self.x, self.P = x.copy(), self.R / w; return None
        P = self.P + self.p[2]; S = P + self.R / w; g = x - self.x; K = P / S; self.e.append((t, g / np.sqrt(S))); self.x, self.P = self.x + K * g, P * (1 - K)
        e = self.e[-int(self.p[1]):]
        if len(e) < self.p[1]: return None
        s = np.sum([a[1] for a in e], 0); z = float((s * s / len(e)).mean())       # errors that point the same way add up
        return e[0][0] if z > self.p[0] else None
def slic(img, p):
    from skimage.segmentation import slic as f
    return f(img, n_segments=int(p[2]), compactness=.05, channel_axis=None, start_label=0, max_num_iter=5)
def watershed(img, p):
    from skimage.segmentation import watershed as f
    from scipy.ndimage import gaussian_filter, sobel, label, minimum_filter
    s = gaussian_filter(img, (p[2] / 25, 1.)); g = np.hypot(sobel(s, 0), sobel(s, 1)); q = label(g <= minimum_filter(g, 3) + 1e-9)[0]
    return f(g, q)
class StaLta:
    """STA/LTA (Allen 1978, earthquakes): short-term against long-term energy. alt = loudness (dB). p = ratio (dB), short,
    long (frames)"""
    memory = None
    def __init__(self, noise, between, p): self.p = p; self.alt = None; self.start()
    def start(self): self.t0 = None; self.on = False
    def step(self, t, x, w):
        if self.t0 is None: self.t0 = t
        s, l = int(self.p[1]), int(self.p[2])
        if t - self.t0 < s + 15: return None
        e = 10 ** (self.alt[max(self.t0, t + 1 - s - l):t + 1] / 10); r = 10 * math.log10(e[-s:].mean() / e[:-s].mean())
        if r > self.p[0] and not self.on: self.on = True; return t + 1 - s
        if r < .3 * self.p[0]: self.on = False
        return None
class AicPicker(Cusum):
    """AIC picker (Maeda 1985, earthquakes): CUSUM notices the border, the picker says exactly where: the loudness before
    and after should each be as even as possible"""
    alt = None
    def step(self, t, x, w):
        cut = super().step(t, x, w)
        if cut is None: return None
        a, b = max(0, cut - 40), t + 1; e = self.alt[a:b]; n = e.size
        if n < 20: return cut
        k = np.arange(6, n - 6); v = [i * math.log(e[:i].var() + .5) + (n - i) * math.log(e[i:].var() + .5) for i in k]
        return a + int(k[int(np.argmin(v))])

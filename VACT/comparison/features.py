"""What the sound is described by. Every function: session -> array (frames x numbers), causal: a
row uses only what has been heard up to the end of its frame (picture filters: a few frames later,
see LATE_OF). Levels are the gated band levels of VA's front end, so all of them get the same input."""
import os, pickle, warnings
from bench import *
from scipy.signal import butter, sosfilt, lfilter
from scipy.fft import dct
import numba as nb
warnings.filterwarnings("ignore")
LATE_OF = dict(rocket=8, lbp=1)
PIC = 40                                        # the picture of the last 0.4 s

def moving(a, n, w=None):
    """weighted average over the last n frames"""
    w = np.ones(len(a)) if w is None else np.maximum(w, .02)
    c = np.cumsum(np.r_[np.zeros((1, a.shape[1])), a * w[:, None]], 0); k = np.cumsum(np.r_[0., w])
    lo = np.maximum(np.arange(len(a)) + 1 - n, 0); hi = np.arange(len(a)) + 1
    return (c[hi] - c[lo]) / np.maximum(k[hi] - k[lo], 1e-9)[:, None]

def picture(tr):
    """band levels above the quiet, 0 where nobody touches"""
    q = tr.quiet
    g = np.where(tr.w[:, None] > 0, tr.G, q - 10) - q + 10
    return np.clip(g, 0, 60)

# ---------------- from the levels -------------------------------------------------------------
def bands(tr, a): return picture(tr)
def cepstrum(tr, a):
    c = dct(picture(tr), norm="ortho", axis=1)[:, :13]
    d = np.zeros_like(c); d[4:] = c[4:] - c[:-4]
    return np.c_[c, .5 * d]
def lbp(tr, a):
    p = picture(tr); n = len(p); out = np.zeros((n, 20))
    q = np.pad(p, 1, mode="edge"); c = q[1:-1, 1:-1]
    off = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    bits = np.array([q[1 + i:n + 1 + i, 1 + j:27 + j] >= c + 1.0 for i, j in off])
    turns = (bits != np.roll(bits, 1, 0)).sum(0); ones = bits.sum(0)
    code = np.where(turns <= 2, ones, 9)
    for k in range(10):
        out[:, k] = (code[:, :13] == k).mean(1); out[:, 10 + k] = (code[:, 13:] == k).mean(1)
    out = np.r_[out[:1] * 0, out[:-1]]                     # needs the next column
    return moving(out, PIC, tr.w)
def hog(tr, a):
    p = picture(tr); gt, gf = np.zeros_like(p), np.gradient(p, axis=1)
    gt[1:] = p[1:] - p[:-1]
    mag, ang = np.hypot(gt, gf), np.mod(np.arctan2(gf, gt), np.pi)
    out = []
    for z in (slice(0, 9), slice(9, 18), slice(18, 26)):
        for k in range(8): out.append((mag * ((ang * 8 / np.pi).astype(int) % 8 == k))[:, z].mean(1))
    return np.log1p(moving(np.array(out).T, PIC, tr.w))
def haralick(tr, a):
    q = np.clip(picture(tr) / 5, 0, 7).astype(int); n = len(q); out = []
    i, j = np.meshgrid(range(8), range(8), indexing="ij")
    for dt, df in ((1, 0), (0, 1), (1, 1), (4, 0)):
        x = q[:, :26 - df]; y = np.r_[np.repeat(q[:1], dt, 0), q[:-dt]][:, df:] if dt else q[:, df:]
        h = np.zeros((n, 64)); code = (x * 8 + y)
        for k in range(64): h[:, k] = (code == k).mean(1)
        h = moving(h, PIC, tr.w); I, J = i.ravel(), j.ravel()
        mi, mj = h @ I, h @ J; si, sj = np.sqrt(h @ I ** 2 - mi ** 2 + 1e-3), np.sqrt(h @ J ** 2 - mj ** 2 + 1e-3)
        out += [h @ (I - J) ** 2, h @ (1 / (1 + (I - J) ** 2)), (h ** 2).sum(1), -(h * np.log(h + 1e-6)).sum(1),
                (h @ (I * J) - mi * mj) / (si * sj), mi, si]
    return np.array(out).T
def _filter2(p, k):                              # causal in time: the result belongs to the last column
    from scipy.signal import fftconvolve
    q = np.pad(p, ((k.shape[0] - 1, 0), (k.shape[1] // 2, k.shape[1] // 2)), mode="edge")
    return fftconvolve(q, k[::-1, ::-1], mode="valid")
def gabor(tr, a):
    p = picture(tr); out = []
    t, f = np.meshgrid(np.arange(-6, 7), np.arange(-5, 6), indexing="ij")
    for wave in (4., 8.):
        for th in np.arange(4) * np.pi / 4:
            u = t * np.cos(th) + f * np.sin(th)
            g = np.exp(-(t ** 2 + f ** 2) / (2 * (wave / 2) ** 2)) * np.exp(2j * np.pi * u / wave)
            g -= g.mean()
            r = np.hypot(_filter2(p, g.real), _filter2(p, g.imag))
            for z in (slice(0, 9), slice(9, 18), slice(18, 26)): out.append(r[:, z].mean(1))
    return np.log1p(moving(np.array(out).T, PIC, tr.w))
def tamura(tr, a):
    p = picture(tr); out = []
    e = np.array([np.abs(m - np.r_[np.repeat(m[:1], 2 ** k, 0), m[:-2 ** k]])
                  for k in (0, 1, 2, 3) for m in [moving(p, 2 ** k)]])
    size = 2.0 ** e.argmax(0)
    gt = np.r_[np.zeros((1, 26)), np.diff(p, axis=0)]; gf = np.gradient(p, axis=1)
    mag = np.hypot(gt, gf); ang = np.mod(np.arctan2(gf, gt), np.pi)
    for z in (slice(0, 9), slice(9, 18), slice(18, 26)):
        m1 = moving(p[:, z].mean(1)[:, None], PIC, tr.w)
        s2 = moving(((p[:, z] - m1) ** 2).mean(1)[:, None], PIC, tr.w); s4 = moving(((p[:, z] - m1) ** 4).mean(1)[:, None], PIC, tr.w)
        out.append(np.log(moving(size[:, z].mean(1)[:, None], PIC, tr.w)))                 # coarseness
        out.append(np.sqrt(s2) / np.maximum(s4 / (s2 ** 2 + 1e-3), .3) ** .25)             # contrast
        h = np.array([(mag * ((ang * 8 / np.pi).astype(int) % 8 == k))[:, z].sum(1) for k in range(8)]).T
        h = moving(h, PIC, tr.w); h /= h.sum(1, keepdims=True) + 1e-3
        out.append((h ** 2).sum(1)[:, None])                                               # directionality
    return np.hstack(out)
def events(tr, a):
    """needle events: how many pops per second, how strong, how silent in between"""
    l = np.where(tr.w > 0, tr.loud, 0); d = np.r_[0, 0, l[2:] - l[:-2]]
    pop = (d > 5) & (np.r_[0, d[:-1]] <= 5)
    f = np.c_[pop, pop * d, l, l < 3, l ** 2, np.abs(np.r_[0, np.diff(l)])].astype(float)
    m = moving(f, 80)
    return np.c_[np.log(.02 + m[:, 0]), m[:, 1] / (m[:, 0] + .01), m[:, 2], m[:, 3], np.sqrt(np.maximum(m[:, 4] - m[:, 2] ** 2, 0)), m[:, 5]]
def electrode(tr, a):
    """brain electrode: loudness against the base line, and shares of low and high power"""
    p = 10 ** (picture(tr) / 10); tot = p.sum(1)
    lr = 10 * np.log10(tot); m = moving(lr[:, None], 20)[:, 0]
    s = p / tot[:, None]; ent = -(s * np.log(s + 1e-9)).sum(1)
    return moving(np.c_[lr, 10 * np.log10(s[:, :8].sum(1) + 1e-3), 10 * np.log10(s[:, 8:16].sum(1) + 1e-3),
                        10 * np.log10(s[:, 16:].sum(1) + 1e-3), 5 * ent, np.abs(lr - m)], 10)
def rocket(tr, a):
    from picture_features import PictureFeatures
    s = {k: getattr(cfg, k) for k in dir(cfg)}
    f = PictureFeatures(s, .01, 26); out = np.zeros((tr.n, 7))
    for t in range(tr.n):
        out[t] = f.step(tr.G[t], tr.w[t]) if tr.w[t] > 0 and tr.visit[t] > 0 else f.step()
    return out
def minirocket(tr, a):
    """MiniRocket: the 84 fixed kernels of length 9 with weights -1 and 2 (three 2s), two dilations;
    share of the time a response is above a fixed bias"""
    import itertools
    p = picture(tr); rel = (p - moving(p, 150, tr.w)) / 8; n = len(p); out = []
    zones = [rel[:, z].mean(1) for z in (slice(0, 7), slice(7, 13), slice(13, 19), slice(19, 26))]
    for d in (1, 2):
        lag = [[np.r_[np.repeat(z[:1], k * d), z[:n - k * d]] for k in range(9)] for z in zones]
        for q, idx in enumerate(itertools.combinations(range(9), 3)):
            L = lag[q % 4]; r = 3 * sum(L[k] for k in idx) - sum(L)
            for b in (.3, 1.2): out.append(r > b)
    return moving(np.array(out).T.astype(float), PIC, tr.w)
@nb.njit(cache=True)
def _rqa(X, vis, m, eps):
    n = X.shape[0]; out = np.zeros((n, 5))
    for t in range(n):
        if vis[t] == 0: continue
        a = t
        while a > 0 and vis[a - 1] == vis[t] and t - a < m - 1: a -= 1
        k = t - a + 1
        if k < 8:  continue
        R = np.zeros((k, k), nb.boolean); tot = 0
        for i in range(k):
            for j in range(i):
                d = 0.
                for q in range(X.shape[1]): d += (X[a + i, q] - X[a + j, q]) ** 2
                if d < eps: R[i, j] = True; tot += 1
        dt = 0; ln = 0; ent_n = 0; vt = 0; longest = 0
        for off in range(1, k):                       # diagonals
            run = 0
            for i in range(off, k + 1):
                if i < k and R[i, i - off]: run += 1
                else:
                    if run >= 2: dt += run; ln += 1; longest = max(longest, run)
                    run = 0
        for j in range(k):                            # vertical lines
            run = 0
            for i in range(j + 1, k + 1):
                if i < k and R[i, j]: run += 1
                else:
                    if run >= 2: vt += run
                    run = 0
        out[t, 0] = tot / (k * (k - 1) / 2); out[t, 1] = dt / max(tot, 1); out[t, 2] = vt / max(tot, 1)
        out[t, 3] = dt / max(ln, 1) / 10; out[t, 4] = longest / k
    return out
def rqa(tr, a):
    c = dct(picture(tr), norm="ortho", axis=1)[:, :6]
    return np.hstack([_rqa(c, tr.visit, 60, e) for e in (15. ** 2, 30. ** 2)])

# ---------------- from the sound itself ---------------------------------------------------------
def framed(e, n, hop, win):
    """average of e over the last `win` samples at the end of every frame"""
    c = np.r_[0, np.cumsum(e, dtype=float)]; hi = np.minimum((np.arange(n) + 1) * hop, e.size)
    return (c[hi] - c[np.maximum(hi - win, 0)]) / win
def _db(x, floor=1e-8): return 10 * np.log10(x + floor)
def scattering(tr, x):
    """wavelet scattering: band envelopes (first order), then how strongly each envelope is
    modulated in 5 octaves (second order), relative to the first"""
    out, env = [], []
    for lo in np.geomspace(100, 6000, 8):
        s = butter(2, [lo, lo * 1.68], "bp", fs=RATE, output="sos")
        e = np.abs(sosfilt(s, x)); e = framed(e, len(x) // 40, 40, 80); env.append(e)     # 1 kHz
    for e in env:
        s1 = framed(e, tr.n, 10, 40); out.append(2 * _db(s1, 1e-4))
        for f in (5, 10, 20, 40, 80, 160):
            m = np.abs(sosfilt(butter(1, [f, 2 * f], "bp", fs=1000, output="sos"), e))
            out.append(2 * _db(framed(m, tr.n, 10, 200) / (framed(e, tr.n, 10, 200) + 2e-4), 1e-2))
    return np.array(out).T
def _gt(x):
    if not hasattr(_gt, "erb"):
        lo, hi = 21.4 * np.log10(1 + .00437 * np.array([90, 11000])); _gt.erb = (10 ** (np.linspace(lo, hi, 24) / 21.4) - 1) / .00437
    out = []
    for f in _gt.erb:                            # four complex one-pole filters in a row
        b = 2 * np.pi * 1.019 * 24.7 * (4.37 * f / 1000 + 1) / RATE
        y = x * np.exp(-2j * np.pi * f / RATE * np.arange(x.size))
        for _ in range(4): y = lfilter([1 - np.exp(-b)], [1, -np.exp(-b)], y)
        out.append(np.abs(y) * np.sqrt(2))
    return out
def gfcc(tr, x):
    e = np.array([_db(framed(y * y, tr.n, HOP, 1280), 3e-8) for y in _gt(x)]).T
    return dct(e, norm="ortho", axis=1)[:, :14]
def _spec(tr, x, win=1280):
    x = np.r_[np.zeros(win - HOP), x]
    f = np.lib.stride_tricks.sliding_window_view(x, win)[::HOP][:tr.n]
    return np.abs(np.fft.rfft(f * np.hanning(win), axis=1)) ** 2 / (win * .375)
def plp(tr, x):
    """perceptual linear prediction: Bark bands, equal loudness, cube root, all-pole model"""
    P = _spec(tr, x); f = np.arange(P.shape[1]) * RATE / 1280
    bark = 6 * np.arcsinh(f / 600); edges = np.linspace(1, bark[f <= 12000].max(), 22); w2 = (2 * np.pi * f) ** 2
    eq = ((w2 + 56.8e6) * w2 ** 2) / ((w2 + 6.3e6) ** 2 * (w2 + .38e9) + 1e-9)
    B = np.array([np.clip(1 - np.abs(bark - c), 0, 1) for c in edges]) * eq
    A = np.cbrt(P @ B.T + 1e-9 * eq.max())
    R = np.fft.irfft(np.c_[A, ], axis=1)[:, :11]
    return np.array([_lpcc(r) for r in R])
@nb.njit(cache=True)
def _lpcc(r):
    p = r.size - 1; a = np.zeros(p + 1); a[0] = 1; e = r[0] * 1.0001 + 1e-12
    for i in range(1, p + 1):
        k = r[i]
        for j in range(1, i): k += a[j] * r[i - j]
        k = -k / e; b = a.copy()
        for j in range(1, i): b[j] = a[j] + k * a[i - j]
        b[i] = k; a = b; e *= max(1 - k * k, 1e-6)
    c = np.zeros(p + 1); c[0] = np.log(e) * 4
    for n in range(1, p + 1):
        s = -a[n]
        for k in range(1, n): s -= k / n * c[k] * a[n - k]
        c[n] = s
    c[1:] *= 10
    return c
def contrast(tr, x):
    P = _db(_spec(tr, x), 1e-8); f = np.arange(P.shape[1]) * RATE / 1280; out = []
    for lo in 100 * 2. ** np.arange(7):
        b = np.sort(P[:, (f >= lo) & (f < 2 * lo)], 1); k = max(1, int(.2 * b.shape[1]))
        v, p = b[:, :k].mean(1), b[:, -k:].mean(1); out += [p - v, v]
    return np.array(out).T
def teager(tr, x):
    out = []
    for lo, hi in ((100, 400), (400, 1500), (1500, 5000), (5000, 12000)):
        y = sosfilt(butter(2, [lo, hi], "bp", fs=RATE, output="sos"), x)
        t = np.r_[0, 0, np.abs(y[1:-1] ** 2 - y[2:] * y[:-2])]
        mean = framed(t, tr.n, HOP, 1280); top = t[:tr.n * HOP].reshape(tr.n, HOP).max(1)
        top = np.max([np.r_[np.zeros(k), top[:tr.n - k]] for k in range(8)], 0)
        out += [_db(mean, 1e-10), _db(top / (mean + 1e-10), 1.)]
    return np.array(out).T
def kurtosis(tr, x):
    """spectral kurtosis: how impulsive every band is (over 0.3 s)"""
    out = []
    for lo in np.geomspace(100, 7000, 9):
        y = sosfilt(butter(2, [lo, lo * 1.7], "bp", fs=RATE, output="sos"), x)
        e2 = framed(y ** 2, tr.n, HOP, 80); m2 = moving(e2[:, None], 30)[:, 0]
        e4 = framed(framed(y ** 2, len(y) // 80, 80, 80) ** 2, tr.n, 5, 150)
        out += [2 * np.log(np.clip(e4 / (framed(y ** 2, tr.n, HOP, 12000) ** 2 + 1e-14), 1, 1e3)), _db(m2, 1e-8)]
    return np.array(out).T
def packet(tr, x):
    """wavelet packets: energy in 32 bands of a Daubechies-4 tree"""
    import pywt
    n = len(x) // 32 * 32; out = []; x = np.r_[np.zeros(8192), x]; n += 8192        # the tree is circular: silence in front
    leaf = pywt.WaveletPacket(x[:n], "db4", mode="periodization", maxlevel=5).get_level(5, "freq")
    for q in leaf[:24]: out.append(_db(_frac(q.data[256:] ** 2, tr.n), 3e-7))
    return np.array(out).T
def _frac(e, n):
    c = np.r_[0, np.cumsum(e)]; hi = np.clip(((np.arange(n) + 1) * HOP / 32 - 8).astype(int), 0, e.size)
    return (c[hi] - c[np.maximum(hi - 40, 0)]) / 40
@nb.njit(cache=True)
def _perm(x, n, hop, win, lag):
    out = np.zeros(n)
    for t in range(n):
        b = min((t + 1) * hop, x.size); a = b - win
        if a < 0: continue
        h = np.zeros(24); m = 0
        for i in range(a, b - 3 * lag, 1 + lag // 2):
            v = (x[i], x[i + lag], x[i + 2 * lag], x[i + 3 * lag])
            c = (v[0] > v[1]) + (v[0] > v[2]) + (v[0] > v[3]); d = (v[1] > v[2]) + (v[1] > v[3]); e = v[2] > v[3]
            h[int(c) * 6 + int(d) * 2 + int(e)] += 1; m += 1
        for q in h:
            if q > 0: out[t] -= q / m * np.log(q / m)
    return out / np.log(24)
def permutation(tr, x):
    return 10 * np.array([_perm(x, tr.n, HOP, 4000, l) for l in (1, 2, 4, 8, 16, 32, 64)]).T
@nb.njit(cache=True)
def _sampen(x, n, hop, win):
    out = np.zeros(n)
    for t in range(n):
        b = min((t + 1) * hop, x.size); a = b - win
        if a < 0: continue
        s = x[a:b]; r = .2 * s.std() + 1e-12; A = B = 0
        for i in range(win - 2):
            for j in range(i + 1, win - 2):
                if abs(s[i] - s[j]) < r and abs(s[i + 1] - s[j + 1]) < r:
                    B += 1
                    if abs(s[i + 2] - s[j + 2]) < r: A += 1
        out[t] = -np.log((A + .5) / (B + 1.))
    return out
def sampen(tr, x):
    out = []
    for lo, hi, dec in ((80, 400, 40), (300, 1500, 10), (1500, 9000, 2)):
        y = sosfilt(butter(2, [lo, hi], "bp", fs=RATE, output="sos"), x)[::dec]
        out.append(_sampen(np.ascontiguousarray(y), tr.n, HOP // dec, 200))
        e = framed(np.abs(y), len(y) * dec // 80, 80 // dec if dec <= 80 else 1, max(1, 80 // dec))
        out.append(_sampen(e, tr.n, 5, 120))
    return 3 * np.array(out).T
@nb.njit(cache=True)
def _higuchi(x, n, hop, win, ks):
    out = np.zeros(n); lk = np.log(1. / ks); lm = lk - lk.mean()
    for t in range(n):
        b = min((t + 1) * hop, x.size); a = b - win
        if a < 0: continue
        y = np.zeros(ks.size)
        for q in range(ks.size):
            k = int(ks[q]); s = 0.
            for i in range(a, b - k): s += abs(x[i + k] - x[i])
            y[q] = np.log(s / (win - k) / k + 1e-12)
        out[t] = (lm * y).sum() / (lm * lm).sum()
    return out
def higuchi(tr, x):
    return 5 * np.array([_higuchi(x, tr.n, HOP, 4000, np.array(k, float)) for k in ((1, 2, 3, 4), (4, 6, 8, 12), (12, 18, 26, 36), (36, 50, 72, 100))]).T
def emission(tr, x):
    """acoustic emission: bursts above a threshold - how many, how long, how fast they rise, RA value"""
    e = np.sqrt(framed(sosfilt(butter(2, 300, "hp", fs=RATE, output="sos"), x) ** 2, len(x) // 40, 40, 80))   # 1 kHz
    base = max(np.median(e[100:900]), 1e-5); th = 4 * base; hits = []; on = None
    for i, v in enumerate(e):
        if on is None:
            if v > th: on, top, at, area = i, v, i, 0.; low = 0
        if on is not None:
            area += v
            if v > top: top, at = v, i
            low = low + 1 if v < th else 0
            if low > 5 or i - on > 400:
                hits.append((i, i - on - low + 1, at - on + 1, 20 * np.log10(top / base), area)); on = None
    f = np.zeros((tr.n, 6))
    for i, d, r, amp, area in hits:
        t = min(i // 10, tr.n - 1); f[t] += (1, np.log(d), np.log(r), amp, np.log(r / amp + .01), np.log(area / d / base + 1))
    m = moving(f, 80); k = m[:, :1] + .01
    return np.c_[3 * np.log(k), m[:, 1:] / k * np.array([2, 2, .3, 2, 3])]
def forcemodel(tr, x):
    """Hunt-Crossley contact, fitted live with recursive least squares. The depth is not measured,
    so the needle is taken to move evenly: force = k t^n + damping -> stiffness, damping, tremor"""
    F = tr.force; n = tr.n; out = np.zeros((n, 6)); P = None
    for t in range(n):
        if tr.visit[t] == 0: P = None; continue
        if P is None: P, th = np.eye(3) * 100, np.zeros(3); t0 = t; old = F[t]; tr2 = 0.
        ph = np.array([1., (t - t0) / 100., old])
        lam = .97; g = P @ ph / (lam + ph @ P @ ph); err = F[t] - ph @ th; th = th + g * err
        P = (P - np.outer(g, ph @ P)) / lam; P = np.clip(P, -1e4, 1e4)
        tr2 += .05 * (err * err - tr2)
        a = max(t - 20, t0); slope = (F[t] - F[a]) / max(t - a, 1) * 100
        out[t] = (np.log(abs(F[t]) + .05), slope, np.log(np.sqrt(tr2) + 1e-3), slope / (abs(F[t]) + .3), F[a:t + 1].std() * 5, th[2]); old = F[t]
    return moving(out, 10)

ALL = dict(bands=bands, cepstrum=cepstrum, lbp=lbp, hog=hog, haralick=haralick, gabor=gabor, tamura=tamura,
           events=events, electrode=electrode, rocket=rocket, minirocket=minirocket, rqa=rqa, scattering=scattering,
           gfcc=gfcc, plp=plp, contrast=contrast, teager=teager, kurtosis=kurtosis, packet=packet,
           permutation=permutation, sampen=sampen, higuchi=higuchi, emission=emission, force=forcemodel)

def compute(job):
    k, tr, x = job
    x = np.r_[x.astype(float), np.zeros(max(0, tr.n * HOP - x.size))]
    return k, {n: np.nan_to_num(np.asarray(f(tr, x), float)).astype(np.float32) for n, f in ALL.items()}

if __name__ == "__main__":
    import time
    from concurrent.futures import ProcessPoolExecutor
    import features
    tt = traces(); ss = pickle.load(open(os.path.join(CACHE, "sessions.pkl"), "rb"))
    if len(sys.argv) > 1:                                    # timing on one session
        x = ss[0].piece.signal.astype(float)
        for n, f in ALL.items():
            f(tt[0], x); t = time.time(); r = f(tt[0], x); print(n, np.shape(r), round(time.time() - t, 2), "nan" if not np.isfinite(r).all() else "")
        sys.exit()
    with ProcessPoolExecutor(4) as pool:
        out = dict(pool.map(features.compute, [(k, t, s.piece.signal) for k, (t, s) in enumerate(zip(tt, ss))]))
    pickle.dump(out, open(os.path.join(CACHE, "features.pkl"), "wb"))
    print("ok", len(out), {n: out[0][n].shape[1] for n in ALL})

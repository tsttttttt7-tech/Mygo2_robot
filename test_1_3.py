"""
test_1_3.py  -  needle layer detector  (sajad v3) (vibroacoustic), ALL the Python code in ONE file.

Same code as the sajad_v3/host folder (wavelet.py, features.py, clustering.py, pipeline.py, announce.py,
reference.py, esp_source.py, run_online.py, live_mic.py, score.py, sajad_live.py), joined into one file.

NEW in test_1_3: works with the PIEZO board too  (ESP32-S3 SuperMini + amplifier on GPIO1 + needle_usb_v6.ino)
    * USBSource reads the 'NDL1' USB frames (80 000 samples/s, 12-bit ADC), removes the amplifier's DC rest level
      and converts to 16 kHz (anti-alias low-pass + keep every 5th sample) -> the detector itself is unchanged
    * the board is found by itself:  --port auto   (or give --port COM5; --board usb|i2s forces the type)
    * BOOT button on the SuperMini = MARK (needs needle_usb_v6.ino; with v5 firmware there are no marks)
    * noise-floor default, clipping and wiring hints follow the board (piezo: -58 dBFS, "lower the amp gain")
    * live writes <prefix>_info.json (board, floor) -> score uses the right sensor floor for each recording
The old INMP441 board (needle_daq.ino, 'A5 5A' frames) still works exactly as before.

Install once:
    pip install numpy scipy pyserial
Close the Arduino Serial Monitor first: only one program can use the port.

Commands (run in cmd, in the folder that has this file):
    py test_1_3.py check --port auto             5 s test of the link, the sensor, noise floor and mains hum
    py test_1_3.py live  --port auto             live detection (Ctrl+C to stop, saves recordings\\live_*.wav ...)
    py test_1_3.py replay recordings\\X.wav       play a saved recording through the same live logic
    py test_1_3.py score recordings              grade recordings (BOOT marks) and compare v2 / v3 settings
    py test_1_3.py materials --port auto --learn air --sec 10      named-material tracker (learn / live)
    py test_1_3.py basic recordings\\X.wav        the original v1-style offline replay
    py test_1_3.py help live                     every option of a command

Every option of the old programs still works, e.g.
    py test_1_3.py live --port COM9 --confirm-ms 150 --mains 50
"""
import argparse, csv, json, queue, socket, struct, sys, threading, time, wave
import numpy as np
from datetime import datetime
from numpy.lib.stride_tricks import sliding_window_view
from pathlib import Path
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import butter, firwin, iirnotch, lfilter, sosfilt, tf2sos, welch


# ==============================================================================================================
# WAVELET: Daubechies filters, DWT and wavelet packets (numpy only)      (was wavelet.py)
# ==============================================================================================================
_DOC_WAVELET = """
Minimal, dependency-light wavelet toolkit (NumPy only) -- NO FFT anywhere.

Why custom?  PyWavelets is not installed here and, more importantly, we want a
tiny, predictable-latency implementation:
  * Daubechies filters (db2/db4) + Haar
  * valid-mode (no padding) direct convolution -> no boundary artefacts, no FFT
  * full wavelet-packet tree in frequency order, vectorised per level
  * Morlet CWT via direct FIR (optional; used for the time-localisation plots)
"""

# --- orthogonal scaling (low-pass) filters ---------------------------------
_H = {
    "haar": np.array([1.0, 1.0]) / np.sqrt(2.0),
    "db2": np.array([0.4829629131445341, 0.8365163037378079,
                     0.2241438680420134, -0.1294095225512604]),
    "db4": np.array([0.23037781330885523, 0.7148465705525415,
                     0.6308807679295904, -0.02798376941698385,
                     -0.18703481171888114, 0.030841381835986965,
                     0.032883011666982945, -0.010597401784997278]),
}


def filters(name="db4"):
    """Return (lowpass, highpass) *analysis* filters (already time-reversed
    so that they can be used with correlation == sliding dot product)."""
    h = _H[name]
    n = len(h)
    g = np.array([(-1) ** k * h[n - 1 - k] for k in range(n)])  # QMF
    # analysis filters for y[k] = sum_n x[2k+n] * f[n]  (correlation form)
    return h[::-1].copy(), g[::-1].copy()


def check_orthogonality(name="db4", tol=1e-9):
    h = _H[name]
    ok = abs(np.sum(h ** 2) - 1) < tol and abs(np.sum(h) - np.sqrt(2)) < tol
    for m in range(1, len(h) // 2):
        ok &= abs(np.sum(h[2 * m:] * h[:len(h) - 2 * m])) < tol
    return bool(ok)


def _dwt_step(x, f):
    """x: (..., L) -> (..., (L-n)//2+1) valid-mode filter + decimate by 2."""
    n = len(f)
    win = sliding_window_view(x, n, axis=-1)[..., ::2, :]
    return win @ f


def dwt(x, level, name="db4"):
    """Octave DWT. Returns [d1, d2, ..., dL, aL]  (d1 = highest freq)."""
    lo, hi = filters(name)
    out, a = [], np.asarray(x, dtype=np.float64)
    for _ in range(level):
        out.append(_dwt_step(a, hi))
        a = _dwt_step(a, lo)
    out.append(a)
    return out


def _gray2bin(n):
    r = 0
    while n:
        r ^= n
        n >>= 1
    return r


def _freq_order(level):
    # natural-order leaf index -> frequency-order position
    return np.array([_gray2bin(i) for i in range(2 ** level)])


def wp_leaves(x, level, name="db4"):
    """Full wavelet-packet tree; returns array (2**level, L_leaf) with leaves in
    increasing-frequency order."""
    lo, hi = filters(name)
    nodes = np.asarray(x, dtype=np.float64)[None, :]
    for _ in range(level):
        l = _dwt_step(nodes, lo)
        h = _dwt_step(nodes, hi)
        # interleave so that natural order is [LL, LH, HL, HH, ...]
        nodes = np.stack([l, h], axis=1).reshape(-1, l.shape[-1])
    order = _freq_order(level)
    out = np.empty_like(nodes)
    out[order] = nodes          # natural idx i -> freq position order[i]
    return out


# --- Morlet CWT (direct FIR, no FFT) ----------------------------------------
def morlet_bank(fs, freqs, w0=6.0, support=4.0):
    """Complex Morlet FIR bank, one kernel per centre frequency (Hz)."""
    bank = []
    for f in freqs:
        s = w0 / (2 * np.pi * f)               # time std in seconds
        half = int(np.ceil(support * s * fs))
        t = np.arange(-half, half + 1) / fs
        k = np.exp(1j * 2 * np.pi * f * t) * np.exp(-t ** 2 / (2 * s ** 2))
        k /= np.sqrt(np.sum(np.abs(k) ** 2))   # unit energy
        bank.append(k)
    return bank


def cwt_direct(x, bank):
    """|CWT| using np.convolve in 'same' mode (direct, never FFT)."""
    return np.stack([np.abs(np.convolve(x, k, mode="same")) for k in bank])

# ==============================================================================================================
# FEATURES: the 11 wavelet features per 80 ms window      (was features.py)
# ==============================================================================================================
_DOC_FEATURES = """
Streaming front-end:  raw samples -> causal HPF -> sliding window -> wavelet features.
Everything is wavelet / time-domain; no FFT is used anywhere.

Feature vector (11-D), designed from the observation that the useful energy of
vibro-acoustic tissue signals sits below ~1 kHz, so the 0-500 Hz branch is split
further (wavelet-packet, 125 Hz bands) while the upper octaves are kept coarse:

  [0:4]  ln-energy of octave details  D1(4-8k) D2(2-4k) D3(1-2k) D4(0.5-1k)
  [4:8]  ln-energy of 4 packet bands of the 0-500 Hz branch (125 Hz each)
  [8]    wavelet (Shannon) entropy of the relative band energies
  [9]    ln kurtosis of the D4 coefficients (impulsiveness / stick-slip)
  [10]   ln kurtosis of the lowest packet band coefficients
"""

N_FEAT = 11
_EPS = 1e-14


class StreamFeaturizer:
    def __init__(self, fs=16000, win_ms=80.0, hop_ms=20.0, hpf_hz=75.0, settle_ms=200.0,
                 wavelet_hi="db4", wavelet_lo="db2"):
        self.fs = fs
        self.settle = int(round(fs * settle_ms / 1000))   # skip sensor/ADC start-up transient + HPF settling
        self.win = int(round(fs * win_ms / 1000))
        self.hop = int(round(fs * hop_ms / 1000))
        self.sos = butter(4, hpf_hz, "hp", fs=fs, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2))
        self.buf = np.zeros(self.win)
        self.filled = 0               # samples received so far
        self.since = 0                # samples since last emitted window
        self.wh, self.wl = wavelet_hi, wavelet_lo
        self._lo_h, self._hi_h = filters(wavelet_hi)
        self._lo_l, self._hi_l = filters(wavelet_lo)

    # -- feature maths -------------------------------------------------------
    @staticmethod
    def _lnE(c):
        return 0.5 * np.log(np.mean(c * c) + _EPS)      # ln of RMS (amplitude log)

    @staticmethod
    def _lnkurt(c):
        c = c - c.mean()
        v = np.mean(c * c) + _EPS
        return np.log(np.mean(c ** 4) / (v * v) + _EPS)

    def features(self, x):
        d = []                         # octave details with db4
        a = x
        for _ in range(4):
            d.append(_dwt_step(a, self._hi_h))
            a = _dwt_step(a, self._lo_h)
        # a = 0-500 Hz approximation; split into 4x125 Hz via 2-level packet (db2)
        leaves = wp_leaves(a, 2, self.wl)             # freq-ordered, (4, L)
        e = np.array([self._lnE(c) for c in d] + [self._lnE(c) for c in leaves])
        p = np.exp(2 * e)
        p /= p.sum()
        ent = -np.sum(p * np.log(p + _EPS)) / np.log(len(p))
        return np.concatenate([e, [ent, self._lnkurt(d[3]), self._lnkurt(leaves[0])]])

    # -- streaming interface --------------------------------------------------
    def push(self, chunk):
        """Feed any number of new samples; yields (t_centre_s, feature_vec) for
        every completed hop.  O(chunk) work, constant memory."""
        out = []
        y, self.zi = sosfilt(self.sos, np.asarray(chunk, dtype=np.float64), zi=self.zi)
        i = 0
        n = len(y)
        while i < n:
            take = min(n - i, self.hop - self.since)
            self.buf = np.concatenate([self.buf[take:], y[i:i + take]])
            self.filled += take
            self.since += take
            i += take
            if self.since == self.hop:
                self.since = 0
                if self.filled - self.win >= self.settle:
                    t_c = (self.filled - self.win / 2) / self.fs
                    out.append((t_c, self.features(self.buf)))
        return out

# ==============================================================================================================
# CLUSTERING: online clustering, NoveltyKMeansV2 (+ revive)      (was clustering.py)
# ==============================================================================================================
_DOC_CLUSTERING = """
Online (single-pass, constant-memory) clustering back-ends.
Every class exposes   update(x) -> int label  (-1 while warming up)
and the attribute     k  (current number of clusters).
Cluster ids are arbitrary labels; they never need training data.
"""

def _kmeanspp(X, k, rng):
    c = [X[rng.integers(len(X))]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(c)[None]) ** 2).sum(-1), axis=1)
        p = d2 / (d2.sum() + 1e-12)
        c.append(X[rng.choice(len(X), p=p)])
    return np.array(c)


def kmeans(X, k, iters=15, seed=0):
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    C = _kmeanspp(X, k, rng)
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
    return C, lab


class _WarmStart:
    """Collect a few windows (default 20 hops = 0.4 s) before fixed-k methods start."""
    def __init__(self, n=20):
        self.n, self.buf = n, []
    def feed(self, x):
        self.buf.append(x)
        return len(self.buf) >= self.n
    def data(self):
        return np.array(self.buf)


# ---------------------------------------------------------------------------
# 1) Sequential (MacQueen) k-means, fixed k
# ---------------------------------------------------------------------------
class SeqKMeans:
    name = "SeqKMeans (MacQueen)"
    def __init__(self, k=2, warm=20, n_cap=400):
        self.k, self.warm, self.n_cap = k, _WarmStart(warm), n_cap
        self.C = None
    def update(self, x):
        if self.C is None:
            if not self.warm.feed(x):
                return -1
            C, lab = kmeans(self.warm.data(), self.k)
            self.C = C
            self.n = np.maximum(np.bincount(lab, minlength=len(C)), 1).astype(float)
        j = int(((self.C - x) ** 2).sum(1).argmin())
        self.n[j] = min(self.n[j] + 1, self.n_cap)
        self.C[j] += (x - self.C[j]) / self.n[j]
        return j


# ---------------------------------------------------------------------------
# 2) Mini-batch k-means (Sculley 2010) -- sklearn partial_fit
# ---------------------------------------------------------------------------
class MiniBatchKM:
    name = "MiniBatchKMeans"
    def __init__(self, k=2, warm=20, batch=5):
        from sklearn.cluster import MiniBatchKMeans
        self.mk = lambda: MiniBatchKMeans(k, n_init=3, random_state=0, batch_size=64)
        self.k, self.warm, self.batch = k, _WarmStart(warm), batch
        self.m, self.pend = None, []
    def update(self, x):
        if self.m is None:
            if not self.warm.feed(x):
                return -1
            self.m = self.mk().fit(self.warm.data())
        self.pend.append(x)
        if len(self.pend) >= self.batch:
            self.m.partial_fit(np.array(self.pend)); self.pend = []
        return int(((self.m.cluster_centers_ - x) ** 2).sum(1).argmin())


# ---------------------------------------------------------------------------
# 3) Online EM for a diagonal GMM (Cappe & Moulines 2009, stepwise EM)
# ---------------------------------------------------------------------------
class OnlineGMM:
    name = "OnlineEM-GMM"
    def __init__(self, k=2, warm=20, step=0.02):
        self.k, self.warm, self.g = k, _WarmStart(warm), step
        self.ready = False
    def _init(self):
        X = self.warm.data(); C, lab = kmeans(X, self.k)
        d = X.shape[1]
        w = np.maximum(np.bincount(lab, minlength=self.k), 1) / len(X)
        var = np.array([X[lab == j].var(0) + 1e-3 if np.sum(lab == j) > 2 else X.var(0) + 1e-3 for j in range(self.k)])
        self.s0 = w
        self.s1 = w[:, None] * C
        self.s2 = w[:, None] * (var + C ** 2)
        self.ready = True
    def _resp(self, x):
        w = self.s0 / self.s0.sum()
        mu = self.s1 / self.s0[:, None]
        var = np.maximum(self.s2 / self.s0[:, None] - mu ** 2, 1e-3)
        ll = np.log(w) - 0.5 * (np.log(var) + (x - mu) ** 2 / var).sum(1)
        ll -= ll.max(); r = np.exp(ll); return r / r.sum()
    def update(self, x):
        if not self.ready:
            if not self.warm.feed(x):
                return -1
            self._init()
        r = self._resp(x)
        g = self.g
        self.s0 = (1 - g) * self.s0 + g * r
        self.s1 = (1 - g) * self.s1 + g * r[:, None] * x
        self.s2 = (1 - g) * self.s2 + g * r[:, None] * x * x
        return int(r.argmax())


# ---------------------------------------------------------------------------
# 4) Leader / BIRCH-like threshold clustering (no k)
# ---------------------------------------------------------------------------
class Leader:
    name = "Leader (BIRCH-like, no k)"
    def __init__(self, warm=20, mult=1.5):
        self.warm, self.mult = _WarmStart(warm), mult
        self.C, self.n, self.r = [], [], None
    def update(self, x):
        if self.r is None:
            if not self.warm.feed(x):
                return -1
            X = self.warm.data(); m = X.mean(0)
            self.r = self.mult * np.percentile(np.linalg.norm(X - m, axis=1), 95)
            self.C, self.n = [m.copy()], [len(X)]
        D = np.linalg.norm(np.array(self.C) - x, axis=1)
        j = int(D.argmin())
        if D[j] > self.r:
            self.C.append(x.copy()); self.n.append(1); return len(self.C) - 1
        self.n[j] = min(self.n[j] + 1, 400); self.C[j] += (x - self.C[j]) / self.n[j]
        return j
    @property
    def k(self): return len(self.C)


# ---------------------------------------------------------------------------
# 5) DBSTREAM-lite (Hahsler & Bolanos 2016 idea): micro-clusters + shared density
# ---------------------------------------------------------------------------
class DBStreamLite:
    name = "DBSTREAM-lite (no k)"
    def __init__(self, warm=20, r_mult=1.0, lam=0.01, alpha=0.3, w_min=2.0):
        self.warm, self.r_mult, self.lam, self.alpha, self.w_min = _WarmStart(warm), r_mult, lam, alpha, w_min
        self.r = None; self.C, self.w = [], []; self.S = {}
    def _macro(self):
        k = len(self.C)
        if k == 0: return np.zeros(0, int)
        par = list(range(k))
        def f(a):
            while par[a] != a: par[a] = par[par[a]]; a = par[a]
            return a
        for (i, j), s in self.S.items():
            if i < k and j < k and self.w[i] >= self.w_min and self.w[j] >= self.w_min \
               and s / ((self.w[i] + self.w[j]) / 2) > self.alpha:
                par[f(i)] = f(j)
        roots = [f(i) for i in range(k)]
        _, lab = np.unique(roots, return_inverse=True); return lab
    def update(self, x):
        if self.r is None:
            if not self.warm.feed(x): return -1
            X = self.warm.data()
            self.r = self.r_mult * np.median(np.linalg.norm(X[1:] - X[:-1], axis=1)) * 1.5
        dec = np.exp(-self.lam)
        self.w = [w * dec for w in self.w]; self.S = {k: s * dec for k, s in self.S.items()}
        if self.C:
            D = np.linalg.norm(np.array(self.C) - x, axis=1); near = np.where(D <= self.r)[0]
        else:
            near = np.array([], int)
        if len(near) == 0:
            self.C.append(x.copy()); self.w.append(1.0)
        else:
            for j in near:
                self.w[j] += 1.0; self.C[j] += (x - self.C[j]) * 0.1
            for a in range(len(near)):
                for b in range(a + 1, len(near)):
                    key = (min(near[a], near[b]), max(near[a], near[b])); self.S[key] = self.S.get(key, 0) + 1.0
        if len(self.C) == 0: return -1
        j = int(np.linalg.norm(np.array(self.C) - x, axis=1).argmin())
        return int(self._macro()[j])
    @property
    def k(self): return int(len(set(self._macro()))) if self.C else 0


# ---------------------------------------------------------------------------
# 6) BURST (Giannoulidis, Gounaris, Paparrizos, PVLDB 2025) -- k-means variant
#    real-time nearest-centre assignment + batch update with AutoKC + merging
# ---------------------------------------------------------------------------
class BURSTKMeans:
    name = "BURST-kmeans (VLDB'25)"
    def __init__(self, batch=40, big_k=20, alpha=0.5, w_del=0.02):
        self.Bs, self.big_k, self.alpha, self.w_del = batch, big_k, alpha, w_del
        self.buf = []; self.C = None; self.n = None; self.tau = None; self.last = None; self.nb = 0
        self.w = None; self.step_ms = []
    def _autokc(self, B):
        k = min(self.big_k, max(2, len(B) // 2))
        C, lab = kmeans(B, k, iters=10)
        cnt = np.bincount(lab, minlength=len(C)); keep = cnt > 0; C, cnt = C[keep], cnt[keep]
        lab = ((B[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        if len(C) < 3:
            groups = np.arange(len(C))
        else:
            Z = linkage(C, "complete"); hd = Z[:, 2]; th = hd.mean() + 2 * hd.std()
            while True:
                sub = hd[hd < th]
                if len(sub) == 0: break
                th2 = sub.mean() + 2 * sub.std()
                if abs(th2 - th) < 1e-12 or th2 == th: break
                th = th2
            sub = hd[hd < th]
            groups = fcluster(Z, t=sub[-1] if len(sub) else 0.0, criterion="distance") - 1
        out_C, out_n, out_tau = [], [], []
        for g in np.unique(groups):
            idx = np.where(np.isin(lab, np.where(groups == g)[0]))[0]
            if len(idx) == 0: continue
            c = B[idx].mean(0); out_C.append(c); out_n.append(len(idx))
            out_tau.append(np.linalg.norm(B[idx] - c, axis=1).mean() + 1e-6)
        return np.array(out_C), np.array(out_n, float), np.array(out_tau)
    def _batch_update(self, B):
        Cn, nn, tn = self._autokc(B)
        self.nb += 1
        if self.C is None:
            self.C, self.n, self.tau = Cn, nn, tn; self.last = np.full(len(Cn), self.nb); self.w = np.ones(len(Cn)); return
        for c, n_, t_ in zip(Cn, nn, tn):
            d = np.linalg.norm(self.C - c, axis=1); j = int(d.argmin())
            if d[j] < self.tau[j]:                                    # match -> merge (weighted)
                tot = self.n[j] + n_
                self.C[j] = (self.n[j] * self.C[j] + n_ * c) / tot
                self.tau[j] = (self.n[j] * self.tau[j] + n_ * t_) / tot
                self.n[j] = min(tot, 600); self.last[j] = self.nb
            else:                                                     # unmatched -> new cluster
                self.C = np.vstack([self.C, c]); self.n = np.append(self.n, n_)
                self.tau = np.append(self.tau, t_); self.last = np.append(self.last, self.nb)
        # weights + deletion of obsolete clusters
        k = len(self.C)
        if k > 1:
            D = np.linalg.norm(self.C[:, None] - self.C[None], axis=-1).sum(1)
            dec = 1 + np.maximum(0, self.nb - 1 - self.last)
            wn = self.n ** 2 / (dec * D + 1e-9); wn = wn / wn.max()
            self.w = (1 - self.alpha) * (self.w if len(self.w) == k else np.ones(k)) + self.alpha * wn if len(self.w) == k else wn
            keep = self.w >= self.w_del
            if keep.sum() >= 1 and not keep.all():
                self.C, self.n, self.tau, self.last, self.w = self.C[keep], self.n[keep], self.tau[keep], self.last[keep], self.w[keep]
    def update(self, x):
        self.buf.append(x)
        lab = -1
        if self.C is not None:
            lab = int(np.linalg.norm(self.C - x, axis=1).argmin())
        if len(self.buf) >= self.Bs:
            import time; t0 = time.perf_counter()
            self._batch_update(np.array(self.buf)); self.buf = []
            self.step_ms.append((time.perf_counter() - t0) * 1e3)
        return lab
    @property
    def k(self): return 0 if self.C is None else len(self.C)


# ---------------------------------------------------------------------------
# 7) PROPOSED: novelty-driven streaming k-means  (cold start, k discovered online)
#    - starts with ONE cluster, no warm-up training
#    - per-cluster scale tau_j (running mean member distance), like BURST's metadata
#    - a new cluster is born only after m consecutive, mutually-compact windows that are
#      far (> gamma*tau) from every existing cluster -> immune to 1-window glitches
#    - close clusters are merged; tiny/short-lived ones are pruned
# ---------------------------------------------------------------------------
class NoveltyKMeans:
    """Cold-start streaming k-means whose k is discovered online.
    * starts with ONE cluster learnt from the first `init_n` windows (no pre-training)
    * per-cluster scale tau_j = running mean member distance (BURST-style metadata)
    * a one-sided CUSUM on z_t = dist(x_t, nearest centre)/tau_j accumulates evidence of a
      persistent shift; when it crosses h a NEW cluster is born from the windows of the shift
      (and those windows are re-labelled -> accurate onset time)
    * known clusters keep adapting (running mean, cap n_cap => slow forgetting)
    """
    name = "NoveltyKMeans (proposed)"
    def __init__(self, k_ref=1.5, h=3.0, init_n=15, n_cap=300, k_max=8, tau_rate=0.03,
                 sep=1.0, merge_ratio=0.8, tail=0.67, probation=20, cooldown=10, tau_floor=1.0, birth_min=0):
        self.k_ref, self.h, self.init_n, self.n_cap, self.k_max = k_ref, h, init_n, n_cap, k_max
        self.tau_rate, self.sep, self.merge_ratio, self.tail = tau_rate, sep, merge_ratio, tail
        self.probation, self.cooldown, self.tau_floor, self.last_birth = probation, cooldown, tau_floor, -10**9
        self.birth_min = birth_min   # a new cluster needs a run of >= birth_min novel windows (skips boundary-mixture windows)
        self.C, self.n, self.tau, self.ids = [], [], [], []
        self.S, self.run, self.t, self._next = 0.0, [], 0, 0
        self.init_pts, self.relabel = [], None
    def _new(self, c, tau, n=1.0):
        self.C.append(np.array(c, float)); self.n.append(float(n)); self.tau.append(float(tau))
        self.ids.append(self._next); self._next += 1; return self.ids[-1]
    def _merge_close(self):
        i = 0
        while i < len(self.C):
            j = i + 1
            while j < len(self.C):
                if np.linalg.norm(self.C[i] - self.C[j]) < self.merge_ratio * 0.5 * (self.tau[i] + self.tau[j]):
                    tot = self.n[i] + self.n[j]
                    self.C[i] = (self.n[i] * self.C[i] + self.n[j] * self.C[j]) / tot
                    self.tau[i] = (self.n[i] * self.tau[i] + self.n[j] * self.tau[j]) / tot
                    self.n[i] = min(tot, self.n_cap)
                    for L in (self.C, self.n, self.tau, self.ids): L.pop(j)
                else:
                    j += 1
            i += 1
    def update(self, x):
        self.t += 1; self.relabel = None
        if self.t <= self.init_n:                                   # learn cluster 0 from the first windows
            self.init_pts.append(x); m = np.mean(self.init_pts, 0)
            if not self.C: self._new(m, 1e-6)
            self.C[0] = m; self.n[0] = len(self.init_pts)
            if self.t == self.init_n:
                P = np.array(self.init_pts)
                self.tau[0] = float(np.linalg.norm(P - m, axis=1).mean() * np.sqrt(self.init_n / (self.init_n - 1)))
            return self.ids[0]
        Cm = np.array(self.C); D = np.linalg.norm(Cm - x, axis=1); j = int(D.argmin()); z = D[j] / self.tau[j]
        if self.n[j] < self.probation and z <= 3.5:                 # young cluster: still locating its centre
            self.n[j] += 1
            self.C[j] += (x - self.C[j]) / max(self.n[j], 5)
            self.tau[j] += 0.1 * (D[j] - self.tau[j])
            self.S, self.run = 0.0, []
            return self.ids[j]
        self.S = max(0.0, self.S + z - self.k_ref)
        if self.S > 0:
            self.run.append(x)
        else:
            self.run = []
        if self.S == 0.0:                                           # normal member -> adapt cluster
            self.n[j] = min(self.n[j] + 1, self.n_cap)
            self.C[j] += (x - self.C[j]) / self.n[j]
            self.tau[j] += self.tau_rate * (D[j] - self.tau[j])
            return self.ids[j]
        if self.S > self.h and len(self.run) >= self.birth_min and self.t - self.last_birth >= self.cooldown:
            L = len(self.run); R = np.array(self.run[-max(3, int(np.ceil(self.tail * L))):])
            c = R.mean(0); spread = float(np.linalg.norm(R - c, axis=1).mean()) * 1.1
            tau_new = max(spread, self.tau_floor * float(np.median(self.tau)))
            far = all(np.linalg.norm(c - Cc) > self.sep * max(tau_new, tj) for Cc, tj in zip(self.C, self.tau))
            if far and len(self.C) < self.k_max:
                nid = self._new(c, tau_new, n=len(R)); self.relabel = (L, nid)
                self.S, self.run = 0.0, []; self.last_birth = self.t
                self._merge_close()
                return nid
            self.S, self.run = 0.0, []                              # excursion inside known territory
        return self.ids[j]
    @property
    def k(self): return len(self.C)


# ---------------------------------------------------------------------------
# 8) NoveltyKMeansV2 = NoveltyKMeans + (a) energy gate  (b) pruning of junk clusters
#    update(x, active=True): pass active=False when the frame RMS is below the gate
#    (needle stopped / air).  Gated frames are ignored completely and return -2 ("idle").
#    Old call  update(x)  still works (gate always open).
# ---------------------------------------------------------------------------
class NoveltyKMeansV2(NoveltyKMeans):
    """NoveltyKMeans + energy gate + pruning + boundary-safe births.
    birth_min : a new cluster is born only after >= birth_min consecutive novel windows.  Set it to the number
                of hops in one analysis window (win_ms/hop_ms): windows straddling a tissue boundary are a
                mixture of two tissues, look "novel", and otherwise birth a junk cluster that is announced
                before the real one (live flicker + junk cluster eating a k_max slot).
    n_min/stale : clusters with support < n_min that nobody used for `stale` hops are deleted.
    resume : frames skipped after silence (the first window after a pause is half-mixed).
    update(x, active=True): active=False (frame RMS below gate) -> frame ignored, returns -2 ("idle")."""
    name = "NoveltyKMeans V2 (gate + prune + birth_min)"
    def __init__(self, n_min=10, stale=15, resume=2, birth_min=4, revive=False, **kw):
        super().__init__(birth_min=birth_min, **kw)
        self.n_min, self.stale, self.resume = n_min, stale, resume
        self.last_hit, self._act = {}, 0
        # revive=True (v3): a pruned cluster is ARCHIVED, not forgotten.  When a new cluster is about to be born
        # close to an archived one, the archived one comes back with its OLD id -> returning to a tissue that was
        # seen before gives the same tissue number instead of 5, 6, 7, 8 ...
        self.revive, self.archive = revive, []
    def _prune(self, cur):
        if len(self.C) <= 1:
            return
        for p, i in enumerate(self.ids):
            if i != cur and self.n[p] < self.n_min and self.t - self.last_hit.get(i, self.t) > self.stale:
                if self.revive:
                    self.archive.append((self.C[p].copy(), self.tau[p], i))
                for L in (self.C, self.n, self.tau, self.ids): L.pop(p)
                self.last_hit.pop(i, None)
                return
    def _new(self, c, tau, n=1):
        if self.revive and self.archive:
            d = [np.linalg.norm(c - a[0]) / max(tau, a[1]) for a in self.archive]
            j = int(np.argmin(d))
            if d[j] < self.sep:                                   # same tissue as an archived cluster -> old id
                C0, t0, i0 = self.archive.pop(j)
                self.C.append(np.array(c, float)); self.n.append(n); self.tau.append(max(tau, t0)); self.ids.append(i0)
                return i0
        return super()._new(c, tau, n=n)
    def update(self, x, active=True):
        self.relabel = None
        if not active:
            self._act = 0; return -2
        self._act += 1
        if self._act < self.resume:
            return -2
        l = super().update(x)
        self.last_hit[l] = self.t
        if self.t > self.init_n:
            self._prune(l)
        return l


# ---------------------------------------------------------------------------
# 9) TissueNamer -- gives a cluster a NAME (e.g. "TARGET") by matching its centre to
#    prototypes learnt once from a labelled calibration recording.  O(k) per query.
# ---------------------------------------------------------------------------
class TissueNamer:
    def __init__(self, z_max=3.0):
        self.protos, self.z_max = {}, z_max
    def fit(self, X, y):
        """X: (n,d) feature vectors, y: tissue name per row."""
        X, y = np.asarray(X), np.asarray(y)
        for nm in np.unique(y):
            P = X[y == nm]; c = P.mean(0)
            self.protos[nm] = (c, float(np.linalg.norm(P - c, axis=1).mean()) + 1e-9)
        return self
    def name(self, centre):
        best, bz = "unknown", np.inf
        for nm, (c, s) in self.protos.items():
            z = np.linalg.norm(np.asarray(centre) - c) / s
            if z < bz: best, bz = nm, z
        return best if bz <= self.z_max else "unknown"

# ==============================================================================================================
# PIPELINE: filters, gate, events, no-signal, vote smoothing, OnlineTissueClassifier      (was pipeline.py)
# ==============================================================================================================
_DOC_PIPELINE = """
End-to-end ONLINE tissue classifier.

    samples --> causal HPF --> sliding window --> wavelet features
            --> online clustering --> causal vote smoother --> tissue segments (start/end/duration)

Usage (live):
    clf = OnlineTissueClassifier()                  # cold start, nothing pre-trained
    for chunk in audio_chunks:                      # ANY chunk size: input is re-blocked to exactly one hop internally,
                                                    # so results are identical for chunks of 7, 320 or 4410 samples
        for ev in clf.process(chunk):               # one event per hop
            print(ev["t"], ev["tissue"], ev["since"])   # current tissue + time it started
    print(clf.segments())                           # [(tissue, start_s, end_s, dur_s), ...]
"""

class NoiseScaler:
    """Label-free, causal per-feature scaling: divides each feature by its local noise level,
    estimated from |x_t - x_{t-1}| (adjacent windows overlap, so this is within-tissue jitter,
    not between-tissue difference).  Frozen-ish after `n_init` hops (slow EMA) so the feature
    space does not drift.  No data from any file is baked in."""
    def __init__(self, n_init=15, rate=0.004, floor=1e-3):
        self.n_init, self.rate, self.floor = n_init, rate, floor
        self.prev, self.sc, self.n = None, None, 0
    def __call__(self, x):
        if self.prev is not None:
            d = np.abs(x - self.prev)
            if self.sc is None:
                self.sc = d.copy(); self.n = 1
            elif self.n < self.n_init:
                self.n += 1; self.sc += (d - self.sc) / self.n
            else:
                self.sc += self.rate * (d - self.sc)
        self.prev = x
        return x / np.maximum(self.sc if self.sc is not None else np.ones_like(x), self.floor)


class VoteSmoother:
    """Causal label debouncing: a new label is accepted once it holds >= frac of the
    last M raw labels; the onset is back-dated to the start of the run that triggered it."""
    def __init__(self, M=6, frac=0.67):
        self.M, self.need = M, int(np.ceil(frac * M))
        self.raw, self.cur, self.cur_start = [], None, 0
        self.events = []                         # (switch_idx, onset_idx, label)
    def relabel(self, n, new):
        for i in range(1, min(n, len(self.raw)) + 1):
            self.raw[-i] = new
    def step(self, lab):
        self.raw.append(lab)
        if lab < 0:                              # warm-up (-1) or idle (-2): no vote, keep current tissue
            return self.cur, self.cur_start, False
        win = [v for v in self.raw[-self.M:] if v >= 0]
        cand, cnt = max(((c, win.count(c)) for c in set(win)), key=lambda p: p[1])
        switched = False
        if self.cur is None:
            self.cur, self.cur_start, switched = cand, self._first(cand, len(self.raw) - 1), True
            self.events.append((len(self.raw) - 1, self.cur_start, cand))
        elif cand != self.cur and cnt >= self.need and lab == cand:
            self.cur, switched = cand, True
            self.cur_start = self._first(cand, len(self.raw) - 1)
            self.events.append((len(self.raw) - 1, self.cur_start, cand))
        return self.cur, self.cur_start, switched
    def _first(self, lab, i):
        while i - 1 >= 0 and self.raw[i - 1] == lab:
            i -= 1
        return i


class StreamFilter:
    """Causal, streaming pre-filter applied to every hop-block BEFORE the gate and the features.

    chain:  despike (electrical pulses) -> high-pass (hand motion / DC) -> mains notch -> low-pass
      despike : Hampel filter.  A sample that differs from the median of its `spike_win` neighbours by more than
                `spike_k` x robust sigma (1.4826*MAD) is replaced by that median.  Removes 1-3 sample pulses; real
                tissue sounds (pops last milliseconds) are untouched.  Delay: spike_win//2 samples (~0.2 ms).
      hp_hz   : Butterworth high-pass (order hp_order): hand tremor / voluntary motion / cable handling / DC drift.
      mains_hz: notch at 50 (or 60) Hz and its first `mains_harm` harmonics (Q = notch_q).
      lp_hz   : Butterworth low-pass (order lp_order): everything above the band you care about.
    Filter state starts from the first sample, so a DC offset at the start does not ring.
    Anything left as None is skipped.  Block by block: identical output for any split of the stream."""
    def __init__(self, fs, hp_hz=None, lp_hz=None, mains_hz=None, mains_harm=3, notch_q=30.0,
                 despike=False, spike_win=9, spike_k=6.0, hp_order=2, lp_order=4):
        from scipy.signal import butter, iirnotch, tf2sos
        nyq = fs / 2.0
        if hp_hz is not None and not 0 < hp_hz < nyq: raise ValueError("hp_hz must be between 0 and fs/2")
        if lp_hz is not None and not 0 < lp_hz < nyq: raise ValueError("lp_hz must be between 0 and fs/2")
        if hp_hz is not None and lp_hz is not None and hp_hz >= lp_hz: raise ValueError("hp_hz must be below lp_hz")
        sec = []
        if hp_hz is not None:
            sec.append(butter(hp_order, hp_hz, "highpass", fs=fs, output="sos"))
        if mains_hz is not None:
            for h in range(1, mains_harm + 1):
                f0 = mains_hz * h
                if f0 < 0.95 * nyq and (lp_hz is None or f0 < lp_hz):
                    sec.append(tf2sos(*iirnotch(f0, notch_q, fs)))
        if lp_hz is not None:
            sec.append(butter(lp_order, lp_hz, "lowpass", fs=fs, output="sos"))
        self.sos = np.vstack(sec) if sec else None
        self.despike, self.w, self.k = bool(despike), int(spike_win) | 1, float(spike_k)   # odd window
        self._ctx, self._zi, self.n_spikes = None, None, 0
        self.active = self.sos is not None or self.despike

    def _hampel(self, blk):
        from numpy.lib.stride_tricks import sliding_window_view
        w, half = self.w, self.w // 2
        if self._ctx is None:
            self._ctx = np.full(w - 1, blk[0])                    # edge padding at the very start
        buf = np.concatenate([self._ctx, blk])
        self._ctx = buf[-(w - 1):]
        win = sliding_window_view(buf, w)                         # one window per output sample
        med = np.median(win, axis=1)
        mad = 1.4826 * np.median(np.abs(win - med[:, None]), axis=1)
        centre = buf[half:half + len(blk)]                        # output is delayed by `half` samples
        bad = np.abs(centre - med) > self.k * np.maximum(mad, 1e-6)
        self.n_spikes += int(bad.sum())
        return np.where(bad, med, centre)

    def __call__(self, blk):
        y = np.asarray(blk, float)
        if not self.active or len(y) == 0:
            return y
        if self.despike:
            y = self._hampel(y)
        if self.sos is not None:
            from scipy.signal import sosfilt, sosfilt_zi
            if self._zi is None:
                self._zi = sosfilt_zi(self.sos) * y[0]
            y, self._zi = sosfilt(self.sos, y, zi=self._zi)
        return y


class OnlineTissueClassifier:
    def __init__(self, method="novelty", fs=16000, win_ms=80.0, hop_ms=20.0, smoother=(6, 0.67),
                 ema=0.5, scale=False, settle_ms=200.0, gate_rms=None,
                 gate_hi_ratio=1.5, gate_hang_ms=100.0,
                 hp_hz=None, lp_hz=None, mains_hz=None, mains_harm=3, despike=False, spike_k=6.0,
                 feat_idx=None, feat_mode="raw", level_weight=0.0,
                 impulse_db=None, impulse_max_ms=200.0, impulse_hang_ms=100.0, nosignal_rms=1e-5, **kw):
        self.fe = StreamFeaturizer(fs=fs, win_ms=win_ms, hop_ms=hop_ms, settle_ms=settle_ms)
        # ---- v3 -------------------------------------------------------------------------------------------
        # feat_mode="shape": the 8 band log-energies are replaced by (band - mean of bands) = the SHAPE of the
        #   spectrum.  Pushing harder / faster makes every band louder by the same amount -> shape unchanged,
        #   so a change of hand force or speed can no longer create a "new tissue".  Entropy and the two
        #   kurtosis values are already level-free.  level_weight > 0 adds the overall level back, scaled down.
        # impulse_db: a 20 ms block that is > impulse_db above the median level of the last second is a
        #   TRANSIENT (tap, knock, puncture pop).  Those windows (+ impulse_hang_ms) are kept OUT of the
        #   clustering and reported as an event instead; if the loud part lasts > impulse_max_ms it is a real
        #   level step and is accepted.
        # nosignal_rms: a block that is (almost) all exact zeros = the mic stopped sending (wiring) -> never
        #   classified, reported as "nosignal".
        self.feat_mode, self.level_weight = feat_mode, float(level_weight)
        self.impulse_db = impulse_db
        self._imp_max = max(1, int(round(impulse_max_ms / hop_ms)))
        self._imp_hang_n = max(0, int(round(impulse_hang_ms / hop_ms)))
        self._lvl_hist, self._imp_run, self._imp_hang, self._imp_peak = [], 0, 0, None
        self.nosignal_rms, self.n_impulse, self.n_nosignal = nosignal_rms, 0, 0
        from scipy.signal import butter
        self._ghp = butter(2, 75.0, "highpass", fs=fs, output="sos"); self._ghp_zi = None
        self.method = method
        if method == "novelty2":                       # birth_min = hops per window (boundary-mixture windows can't birth a cluster)
            kw.setdefault("birth_min", int(np.ceil(win_ms / hop_ms)))
        self.cl = {
            "novelty": NoveltyKMeans, "seqkm": SeqKMeans, "minibatch": MiniBatchKM,
            "gmm": OnlineGMM, "leader": Leader, "dbstream": DBStreamLite,
            "burst": BURSTKMeans, "novelty2": NoveltyKMeansV2,
        }[method](**kw)
        self.sm = VoteSmoother(*smoother)
        self.scaler = NoiseScaler() if scale else (lambda v: v)
        self.ema, self._ema_state = ema, None
        self.T, self.X, self.raw, self.live, self.onset_idx = [], [], [], [], []
        self.hop_s = hop_ms / 1000.0
        # ---- energy gate (needs method="novelty2"); OFF by default -------------------------------
        # window RMS (DC removed) is compared with gate_rms ONCE PER HOP (never per chunk):
        #   active : frame with RMS < gate_rms is skipped (no cluster / EMA update, state kept, so a brief dip of
        #            a quiet tissue costs one frame, not a restart).  After `gate_hang_ms` of CONSECUTIVE low
        #            frames the gate declares IDLE (needle stopped / still in air).
        #   idle   : stays idle until RMS >= gate_rms * gate_hi_ratio  (hysteresis -> no flicker around the
        #            threshold); EMA restarts on resume.
        # gate_rms must come from the sensor NOISE FLOOR (calibrate_gate), not a guess.
        self.gate_rms, self._win = gate_rms, int(fs * win_ms / 1000.0)
        self.gate_hi_ratio, self._hang = gate_hi_ratio, max(1, int(round(gate_hang_ms / hop_ms)))
        self._sbuf, self._was_active = np.zeros(0), True
        self._gstate, self._low, self.n_idle, self.n_skip = "active", 0, 0, 0
        self._pend = np.zeros(0)
        # ---- pre-filter (all optional, OFF by default): hand motion / mains / pulses / high frequencies ----
        self.fs = fs
        self._fkw = dict(hp_hz=hp_hz, lp_hz=lp_hz, mains_hz=mains_hz, mains_harm=mains_harm,
                         despike=despike, spike_k=spike_k)
        self.pre = StreamFilter(fs, **self._fkw)
        # feat_idx: keep only these feature indices (e.g. drop wavelet bands above lp_hz: they hold only noise)
        self.feat_idx = None if feat_idx is None else np.asarray(feat_idx, int)
        if gate_rms is not None and method != "novelty2":
            raise ValueError('gate_rms needs method="novelty2"')
        self.compute_ms = []              # per-hop wall time of the whole chain

    def process(self, chunk):
        """Feed ANY number of samples.  Input is cut into blocks of exactly one hop so every decision
        (gate, features, clustering) happens once per hop, independent of the chunk size."""
        t0 = time.perf_counter()
        self._pend = np.concatenate([self._pend, np.asarray(chunk, float)])
        h, evs = self.fe.hop, []
        while len(self._pend) >= h:
            blk, self._pend = self._pend[:h], self._pend[h:]
            evs += self._step(blk)
        dt = (time.perf_counter() - t0) * 1e3
        if evs:
            self.compute_ms.append(dt)
        return evs

    def _hp_level(self, blk):
        """dBFS of one hop block after a 75 Hz high-pass (same idea as the gate: hand motion / DC not counted)"""
        from scipy.signal import sosfilt, sosfilt_zi
        if self._ghp_zi is None:
            self._ghp_zi = sosfilt_zi(self._ghp) * blk[0]
        y, self._ghp_zi = sosfilt(self._ghp, blk, zi=self._ghp_zi)
        return y, 20 * np.log10(float(np.sqrt(np.mean(y * y))) + 1e-9)

    def _impulse(self, lvl):
        """True while this hop is part of a short transient (see impulse_db)."""
        if self.impulse_db is None:
            return False
        h = self._lvl_hist
        med = float(np.median(h)) if len(h) >= 10 else None
        if med is not None and lvl > med + self.impulse_db and self._imp_run < self._imp_max:
            if self._imp_run == 0:
                self.n_impulse += 1; self._imp_peak = lvl - med
            else:
                self._imp_peak = max(self._imp_peak, lvl - med)
            self._imp_run += 1; self._imp_hang = self._imp_hang_n
            return True
        if self._imp_run >= self._imp_max and med is not None and lvl > med + self.impulse_db:
            h.append(lvl); del h[:-50]                            # sustained: a real level step -> accept, adapt
            return False
        self._imp_run = 0
        if self._imp_hang > 0:                                    # the 80 ms window still holds the transient
            self._imp_hang -= 1
            return True
        h.append(lvl); del h[:-50]                                # ~1 s of normal (non-transient) levels
        return False

    def _step(self, blk):
        raw_blk = np.asarray(blk, float)
        blk = self.pre(blk)                                       # despike / high-pass / notch / low-pass (streaming)
        nosig = float(np.sqrt(np.mean(raw_blk * raw_blk))) < self.nosignal_rms
        verdict = self._gate(blk)                                 # "run" | "skip" | "idle"
        _, lvl = self._hp_level(blk)
        ext = getattr(self, "ext_level", None)                    # reference mic: dB ABOVE what the room explains
        if ext is not None:
            lvl = ext                                             # transients are judged on the needle-only part
            if verdict == "run" and getattr(self, "force_idle", False):
                verdict = "idle"                                  # nothing beyond the room sound -> needle quiet
        self._imp_peak_out = None
        if nosig:
            verdict = "nosignal"; self.n_nosignal += 1
        elif verdict == "run" and self._impulse(lvl):
            verdict = "impulse"; self._imp_peak_out = self._imp_peak
        if getattr(self, "force_skip", False) and verdict == "run":
            verdict = "skip"                                      # reference mic says: external sound -> ignore window
        evs = []
        for t_c, f in self.fe.push(blk):                          # features always run: HPF / window stay continuous
            if self.feat_idx is not None:
                f = np.asarray(f)[self.feat_idx]
            if verdict != "run":
                if verdict in ("idle", "nosignal"):               # declared idle: tell the clusterer, restart EMA later
                    self._was_active = False
                    lab = self.cl.update(self._fmap(f), active=False) if self.method == "novelty2" else -2
                    self.n_idle += 1
                else:                                             # skip / impulse: frame ignored, nothing touched
                    lab = -2; self.n_skip += 1
                self.raw.append(lab); cur, start_i, sw = self.sm.step(lab)
                self.T.append(t_c); self.X.append(f); self.live.append(-1 if cur is None else cur)
                evs.append({"t": t_c, "tissue": cur, "raw": lab, "switched": False, "idle": True, "gate": verdict,
                            "level_db": lvl, "impulse_db": self._imp_peak_out,
                            "since": None if start_i is None or start_i >= len(self.T) else self.T[start_i] - self.hop_s / 2})
                continue
            if not self._was_active:                              # first frame after silence: restart EMA from scratch
                self._ema_state, self._was_active = None, True
            z = self.scaler(self._fmap(f))
            if self.ema and self.ema < 1.0:                       # causal feature smoothing
                self._ema_state = z if self._ema_state is None else self._ema_state + self.ema * (z - self._ema_state)
                z = self._ema_state
            lab = self.cl.update(z, active=True) if self.gate_rms is not None else self.cl.update(z)
            rl = getattr(self.cl, "relabel", None)
            if rl:
                n, new = rl
                for i in range(1, min(n, len(self.raw)) + 1):
                    self.raw[-i] = new
                self.sm.relabel(n - 1, new)
                lab = new
            self.raw.append(lab)
            cur, start_i, sw = self.sm.step(lab)
            self.T.append(t_c); self.X.append(f); self.live.append(-1 if cur is None else cur)
            evs.append({"t": t_c, "tissue": cur, "raw": lab, "switched": sw, "idle": False, "gate": "run",
                        "level_db": lvl, "impulse_db": None,
                        "since": None if start_i is None else self.T[start_i] - self.hop_s / 2 if start_i < len(self.T) else t_c})
        return evs

    def _fmap(self, f):
        """raw 11 features -> what the clustering sees (v3: spectral SHAPE instead of absolute band levels)"""
        f = np.asarray(f, float)
        if self.feat_mode != "shape":
            return f
        e = f[:8]; lv = e.mean()
        g = np.concatenate([e - lv, f[8:]])
        return np.append(g, self.level_weight * lv) if self.level_weight else g

    def calibrate_floor(self, quiet, sensor_floor_db=-68.0, margin_db=4.0, max_above_db=12.0):
        """v3 gate: floor = median level (75 Hz high-pass, dBFS) of a quiet clip (needle still, touching nothing).
        If that clip was NOT quiet (> sensor floor + max_above_db) the sensor floor is used instead, so a noisy
        start can never set the gate so high that real tissue is cut.  gate = floor + margin_db.
        Returns (floor_db, gate_db, used_sensor_floor)."""
        from scipy.signal import butter, sosfilt
        y = sosfilt(butter(2, 75.0, "highpass", fs=self.fs, output="sos"), np.asarray(quiet, float))
        y = y[int(0.3 * self.fs):]                                # start-up transient is not noise
        w = self._win; h = self.fe.hop
        r = np.array([y[i:i + w].std() for i in range(0, len(y) - w + 1, h)])
        r = r[r > self.nosignal_rms]
        if len(r) < 5:
            raise ValueError("quiet clip too short or no signal")
        floor = float(np.median(20 * np.log10(r)))
        self.measured_floor_db = floor
        used_sensor = floor > sensor_floor_db + max_above_db
        if used_sensor:
            floor = sensor_floor_db
        gate_db = floor + margin_db
        self.gate_rms = 10 ** (gate_db / 20)
        self._gate_hp = True
        return floor, gate_db, used_sensor

    def set_floor(self, floor_db, margin_db=4.0):
        """set the v3 gate directly from a known noise floor (dBFS)"""
        self.gate_rms = 10 ** ((floor_db + margin_db) / 20); self._gate_hp = True
        return floor_db + margin_db

    # -- energy gate -----------------------------------------------------------
    def _gate(self, blk):
        if self.gate_rms is None:
            return "run"
        if getattr(self, "_gate_hp", False):                     # v3: compare the 75 Hz high-passed window
            from scipy.signal import sosfilt, sosfilt_zi
            if getattr(self, "_gzi", None) is None:
                self._gzi = sosfilt_zi(self._ghp) * blk[0]
            blk, self._gzi = sosfilt(self._ghp, blk, zi=self._gzi)
        self._sbuf = np.concatenate([self._sbuf, blk])[-self._win:]
        if len(self._sbuf) < self._win:
            return "run"                                          # window not full yet
        r = float(self._sbuf.std())                               # RMS with DC removed
        if self._gstate == "active":
            if r >= self.gate_rms:
                self._low = 0; return "run"
            self._low += 1
            if self._low >= self._hang:
                self._gstate = "idle"; return "idle"
            return "skip"
        if r >= self.gate_rms * self.gate_hi_ratio:               # idle -> active (hysteresis)
            self._gstate, self._low = "active", 0; return "run"
        return "idle"

    def window_rms(self, x):
        """RMS of every analysis window of a recording (same win/hop as the pipeline) -- use it to choose/check a gate."""
        h, w = self.fe.hop, self._win
        x = StreamFilter(self.fs, **self._fkw)(np.asarray(x, float))   # same pre-filter the stream sees
        return np.array([x[i:i + w].std() for i in range(0, len(x) - w + 1, h)])

    def calibrate_gate(self, noise, factor=3.0):
        """gate_rms = factor x 95th-percentile window-RMS of a recording of SENSOR NOISE ONLY (needle outside the body,
        0.5-1 s).  Rule: gate must stay well below your quietest tissue (check with window_rms on a real recording)."""
        if self.method != "novelty2":
            raise ValueError('gate needs method="novelty2"')
        r = self.window_rms(noise)
        r = r[int(np.ceil(self.fe.settle / self.fe.hop)):]          # skip the start-up transient (it is not noise)
        if len(r) < 5:
            raise ValueError("noise clip too short (need >= ~0.5 s)")
        self.gate_rms = float(factor * np.percentile(r, 95))
        return self.gate_rms

    # -- results ---------------------------------------------------------------
    def frame_labels(self, final=True):
        """Per-hop label. final=False: exactly what was emitted live (causal).
        final=True: onsets back-dated to the first window that supported the new tissue."""
        if not final:
            return np.array(self.live)
        lab = np.full(len(self.T), -1)
        ev = self.sm.events
        for i, (sw, onset, l) in enumerate(ev):
            onset = max(onset, ev[i - 1][1] + 1 if i else 0)
            end = ev[i + 1][1] if i + 1 < len(ev) else len(lab)
            end = max(end, onset)
            lab[onset:end] = l
        return lab

    def _runs(self):
        lab = self.frame_labels(True); runs, i, n = [], 0, len(lab)
        while i < n:
            if lab[i] < 0: i += 1; continue
            j = i
            while j + 1 < n and lab[j + 1] == lab[i]: j += 1
            runs.append((i, j, int(lab[i]))); i = j + 1
        return runs

    def segments(self, min_dur_s=0.0):
        h = self.hop_s / 2
        out = []
        for s, e, l in self._runs():
            a, b = self.T[s] - h, self.T[e] + h
            if b - a >= min_dur_s:
                out.append((l, round(a, 4), round(b, 4), round(b - a, 4)))
        return out


def clean_segments(segs, min_dur_s=0.2):
    """Absorb runs shorter than min_dur into a neighbour (post-filter for reporting).
    segs: [(label,start,end,dur)] -> same format. A tissue is 'confirmed' once it lasted
    >= min_dur, so this costs min_dur of reporting delay, nothing else."""
    segs = [list(x) for x in segs]
    while len(segs) > 1:
        i = min(range(len(segs)), key=lambda k: segs[k][3])
        if segs[i][3] >= min_dur_s:
            break
        if i == 0: j = 1
        elif i == len(segs) - 1: j = i - 1
        else: j = i - 1 if segs[i - 1][3] >= segs[i + 1][3] else i + 1
        a, b = sorted((i, j))
        segs[a] = [segs[j][0] if j == a else segs[i][0] if i == a else 0, segs[a][1], segs[b][2], segs[b][2] - segs[a][1]]
        segs[a][0] = segs[j][0]
        del segs[b]
        # merge equal neighbours
        k = 0
        while k + 1 < len(segs):
            if segs[k][0] == segs[k + 1][0]:
                segs[k][2] = segs[k + 1][2]; segs[k][3] = segs[k][2] - segs[k][1]; del segs[k + 1]
            else: k += 1
    return [tuple(x) for x in segs]

# ==============================================================================================================
# ANNOUNCE: what is printed (honest confirm, events, idle/active)      (was announce.py)
# ==============================================================================================================
_DOC_ANNOUNCE = """
announce.py  -  turns the per-hop pipeline events into what you see on the screen (v3).

Message types (dicts, "type" key):
    switch    tissue change: tissue, since (start, back-dated), t (when decided), avail (window end),
              punct (True when a transient / puncture pop happened just before -> stronger evidence)
    impulse   a short transient (tap, knock, or a puncture pop); never creates a tissue by itself
    idle      needle vibration stopped (below the gate) / active: it started again
    nosignal  the mic sends exact zeros (wiring!) / signal: it came back

Honest confirm (v3 fix): the waiting time is counted from the moment the change was DETECTED, not from
the back-dated start.  In v2, "--confirm-ms 300" counted from the back-dated start, so changes that
really lasted only 0.2-0.26 s were still announced.
"""

class Announcer:
    def __init__(self, confirm_ms=0.0, win_ms=80.0, punct_before_s=0.6, backdated=False):
        self.confirm, self.half = confirm_ms / 1000.0, win_ms / 2000.0
        self.backdated = backdated                                # True = old v2 way (count from back-dated start)
        self.punct_before = punct_before_s
        self.ann, self.pend, self.last_imp = None, None, None
        self.state, self.n_transients, self.n_impulses, self._in_imp = "run", 0, 0, False

    def step(self, e):
        out, g, t = [], e.get("gate", "run"), e["t"]
        # ---- signal / activity state changes -------------------------------------------------
        prev = self.state
        if g == "nosignal" and prev != "nosignal":
            out.append(dict(type="nosignal", t=t))
        elif g != "nosignal" and prev == "nosignal":
            out.append(dict(type="signal", t=t))
        if g == "idle" and prev == "run":
            out.append(dict(type="idle", t=t))
        elif g == "run" and prev == "idle":
            out.append(dict(type="active", t=t))
        if g == "impulse" and not self._in_imp:
            self.n_impulses += 1; self.last_imp = t
            out.append(dict(type="impulse", t=t, db=e.get("impulse_db")))
        self._in_imp = g == "impulse"
        if g in ("nosignal", "idle", "run"):                      # impulses do not change idle / active
            self.state = g
        # ---- tissue decision (only from frames that were really classified) -----------------
        if g != "run" or e.get("tissue") is None:
            return out
        cur = e["tissue"] + 1
        if cur == self.ann:
            if self.pend is not None:
                self.n_transients += 1                            # short excursion swallowed
            self.pend = None
            return out
        if self.pend is None or self.pend[0] != cur:
            since = e["since"] if e.get("since") is not None else t
            self.pend = (cur, since, t)                           # (tissue, back-dated start, detection time)
        cur, since, t_det = self.pend
        if t - (since if self.backdated else t_det) >= self.confirm:
            first = self.ann is None
            punct = self.last_imp is not None and -0.2 <= since - self.last_imp <= self.punct_before
            self.ann, self.pend = cur, None
            out.append(dict(type="switch", tissue=cur, since=since, t=t, avail=t + self.half, first=first, punct=punct))
        return out

# ==============================================================================================================
# REFERENCE MIC: room-sound rejection and needle-only activity      (was reference.py)
# ==============================================================================================================
_DOC_REFERENCE = """
reference.py  -  second INMP441 = REFERENCE mic (hears the room, NOT the needle).

Idea
----
  * sound from OUTSIDE (voice, table knock, cable, door) reaches BOTH mics at about the same time
  * needle vibration reaches mainly the MAIN mic (inside the stethoscope, on the needle)
So for every 80 ms window we look at the two levels:
    ref loud  AND  main is NOT much louder than usual compared with ref   ->  EXTERNAL sound  ->  window skipped
Skipped windows do not vote, do not move any cluster and can never create a new tissue.

Calibration: the first `noise_sec` seconds (needle touching nothing, room quiet) give
    ref_floor  = normal ref level              (95th percentile of window RMS)
    base_ratio = normal main/ref level ratio   (median)
Rule (per window):
    external = ref_rms > ref_factor * ref_floor   and   main_rms / ref_rms < ratio_k * base_ratio
plus a short hang (hang_ms) after the last external window, because the 80 ms feature window still
contains the end of the sound.
"""

class RefRejector:
    def __init__(self, fs=16000, win_ms=80.0, hp_hz=75.0, mains_hz=50.0, ref_factor=3.0, ratio_k=2.0,
                 hang_ms=60.0, settle_ms=300.0):
        self.fs = fs
        self.win = int(round(fs * win_ms / 1000))
        self.ref_factor, self.ratio_k = ref_factor, ratio_k
        self.hang = int(round(fs * hang_ms / 1000))
        self.settle = int(round(fs * settle_ms / 1000))
        sos = butter(4, hp_hz, "hp", fs=fs, output="sos")
        if mains_hz:
            for k in (1, 2, 3):
                b, a = iirnotch(mains_hz * k, 30.0, fs=fs)
                sos = np.vstack([sos, tf2sos(b, a)])
        self.sos = sos
        self.zm = np.zeros((sos.shape[0], 2)); self.zr = np.zeros((sos.shape[0], 2))
        self.bm = np.zeros(self.win); self.br = np.zeros(self.win)
        self.ref_floor = self.base_ratio = None
        self.left = 0                      # samples of hang left
        self.n_ext = self.n_all = 0        # counters (windows)
        self.last = dict(main=0.0, ref=0.0, ratio=0.0)

    # ------------------------------------------------------------------ calibration
    def _levels(self, main, ref):
        """window RMS of both channels along a clip (hop = win/4), after the same filters"""
        m = sosfilt(self.sos, np.asarray(main, float)); r = sosfilt(self.sos, np.asarray(ref, float))
        h = max(1, self.win // 4)
        idx = range(self.settle, len(m) - self.win + 1, h)
        M = np.array([m[i:i + self.win].std() for i in idx]); R = np.array([r[i:i + self.win].std() for i in idx])
        return M, R

    def calibrate(self, main, ref):
        M, R = self._levels(main, ref)
        if len(M) < 5:
            raise ValueError("calibration clip too short (need >= ~0.8 s)")
        self.ref_floor = float(np.percentile(R, 95)) + 1e-9
        self.base_ratio = float(np.median(M / (R + 1e-9)))
        return self.ref_floor, self.base_ratio

    def needle_active(self, on_db=6.0, off_db=3.0):
        """True while the main mic hears clearly MORE than the room explains (= the needle).
        Hysteresis: becomes active above on_db, stays active until it drops below off_db."""
        ex = self.excess_db()
        if ex is None:
            return True
        st = getattr(self, "_act", False)
        st = ex >= on_db if not st else ex >= off_db
        self._act = st
        return st

    def excess_db(self):
        """how many dB the MAIN mic is above what the room sound (REF mic) explains, for the current window.
        0 dB = main mic hears only the room; +10 dB = something only the needle mic hears (the needle)."""
        return 20 * np.log10(max(self.last["ratio"], 1e-6)) if self.ref_floor is not None else None

    # ------------------------------------------------------------------ streaming
    def step(self, main_blk, ref_blk):
        """feed one block of both channels -> True if the current window is EXTERNAL sound (skip it)"""
        m, self.zm = sosfilt(self.sos, np.asarray(main_blk, float), zi=self.zm)
        r, self.zr = sosfilt(self.sos, np.asarray(ref_blk, float), zi=self.zr)
        n = len(m)
        self.bm = np.concatenate([self.bm, m])[-self.win:]; self.br = np.concatenate([self.br, r])[-self.win:]
        if self.ref_floor is None:
            return False
        mr, rr = float(self.bm.std()), float(self.br.std())
        ratio = mr / (rr + 1e-9)
        self.last = dict(main=mr, ref=rr, ratio=ratio / self.base_ratio)
        ext = rr > self.ref_factor * self.ref_floor and ratio < self.ratio_k * self.base_ratio
        self.n_all += 1
        if ext:
            self.n_ext += 1; self.left = self.hang
            return True
        if self.left > 0:
            self.left -= n
            return True
        return False

# ==============================================================================================================
# ESP32: serial reader for the needle_daq firmware (+ --check)      (was esp_source.py)
# ==============================================================================================================
_DOC_ESP_SOURCE = """
ESP32 (INMP441 over I2S) -> USB serial -> live_mic.py

The ESP32 runs firmware/needle_daq/needle_daq.ino and sends 100 frames/s:
    A5 5A | seq u32 | t_us u32 | depth_raw u16 | flags u8 | n u16 | n x int16 | sum8
    flags bit0 = BOOT button pressed (used here as a MARK), bit1 = right slot, bit2 = slot decided
    flags bit3 = STEREO frame (needle_daq_ref.ino): n x [main int16, ref int16] -> blocks of shape (n, 2)
Audio: 16 kHz, 160 samples per frame.

ESPSource has the same interface as MicSource / FileSource in live_mic.py:
it puts float blocks in [-1, 1] into the queue; start() / stop(); counters dropped / overflows.
"""

SYNC = b"\xA5\x5A"
HDR = struct.Struct("<IIHBH")
ESP_FS = 16000


class ESPSource:
    def __init__(self, q, port, baud=921600):
        try:
            import serial
        except ImportError:
            raise ImportError("pyserial is not installed:  pip install pyserial")
        self.s = serial.Serial(port, baud, timeout=0.2)
        self.s.reset_input_buffer()
        self.q, self.buf = q, bytearray()
        self.dropped, self.overflows = 0, 0          # overflows = frames lost on the link
        self.bad, self.last_seq, self.n_samp = 0, None, 0
        self.marks, self._mark_prev = [], False      # BOOT presses (seconds from start)
        self.peak = 0.0
        self.stereo, self.peak_ref = False, 0.0
        self._stop, self._t = False, None

    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start()

    def stop(self):
        self._stop = True
        if self._t: self._t.join(timeout=1.0)
        try: self.s.close()
        except Exception: pass

    def _run(self):
        while not self._stop:
            chunk = self.s.read(self.s.in_waiting or 1)
            if chunk:
                self.buf += chunk
            while True:
                i = self.buf.find(SYNC)
                if i < 0:
                    del self.buf[:-1]; break
                if i > 0:
                    del self.buf[:i]
                if len(self.buf) < 2 + HDR.size:
                    break
                seq, t_us, draw, flags, n = HDR.unpack_from(self.buf, 2)
                if n == 0 or n > 2048:
                    del self.buf[:2]; self.bad += 1; continue
                stereo = bool(flags & 8)
                total = 2 + HDR.size + (4 if stereo else 2) * n + 1
                if len(self.buf) < total:
                    break
                body = bytes(self.buf[2:total - 1])
                if (sum(body) & 0xFF) != self.buf[total - 1]:
                    del self.buf[:2]; self.bad += 1; continue
                del self.buf[:total]
                if self.last_seq is not None and seq != (self.last_seq + 1) & 0xFFFFFFFF:
                    self.overflows += (seq - self.last_seq - 1) & 0xFFFFFFFF
                self.last_seq = seq
                x = np.frombuffer(body[HDR.size:], dtype="<i2").astype(np.float64) / 32768.0
                if stereo:
                    x = x.reshape(-1, 2)                         # column 0 = main (needle), column 1 = reference (room)
                    self.stereo = True
                m = bool(flags & 1)
                if m and not self._mark_prev:
                    t = self.n_samp / ESP_FS
                    self.marks.append(t)
                    print(f"[{t:7.2f}s] MARK (BOOT pressed)", flush=True)
                self._mark_prev = m
                self.n_samp += len(x)
                if x.ndim == 2:
                    self.peak = max(self.peak, float(np.abs(x[:, 0]).max()))
                    self.peak_ref = max(self.peak_ref, float(np.abs(x[:, 1]).max()))
                else:
                    self.peak = max(self.peak, float(np.abs(x).max()))
                try:
                    self.q.put_nowait(x)
                except queue.Full:
                    self.dropped += 1


# ==============================================================================================================
# USB SOURCE: ESP32-S3 SuperMini + piezo amplifier on GPIO1  (needle_usb_v5 / v6 .ino)      (new in test_1_3)
# ==============================================================================================================
_DOC_USB_SOURCE = """
ESP32-S3 SuperMini + piezo amplifier (GPIO1)  ->  native USB cable  ->  USBSource

The board samples GPIO1 at 80 000 samples/s (12-bit ADC, DMA) and sends 200 frames/s once the PC writes "hello":
    uint16 len | 'NDL1' | seq u32 | fs u32 | fmt u8 = 1 | nch u8 = 1 | trig u8 | adc-overflow u8 | 400 x uint16 codes
    trig bit0 = BOOT button held   (needle_usb_v6.ino; v5 always sends 0 -> no marks, everything else works)
Text lines between frames ("needle_usb v6 ready: ... cal=...") are skipped; new ones are printed once.

Everything after the source (wavelet bands, 80 ms windows, gate, thresholds) is built for 16 kHz, so USBSource:
  1. removes the amplifier's DC rest level (slow running mean, ~5 s, like needle_usb_v5.py)
  2. scales to [-1, 1]:  1.0 = 2048 ADC codes = half of the ADC range  (so dBFS = dB re. half range)
  3. low-pass 7 kHz (FIR, ~0.6 ms delay) and keeps every 5th sample -> 16 kHz, exactly 80 samples per frame
Lost USB frames are filled with zeros so the timing stays right (counted in `overflows`).
A sample at the ADC limits (code <= 5 or >= 4090) sets peak = 1.0 -> the usual "clipping" warnings appear.
The port is opened WITHOUT toggling DTR/RTS: on the S3's native USB that would reset the chip.
Same interface as ESPSource / MicSource / FileSource:  q, start(), stop(), dropped, overflows, marks, peak.
"""

USB_VID = 0x303A                       # Espressif native USB (ESP32-S3 SuperMini)
USB_HDR = struct.Struct("<4sIIBBBB")   # 'NDL1', seq, fs, fmt, nch, trig, adc-overflow counter
USB_OUT_FS = 16000                     # what the detector expects (= ESP_FS)
PIEZO_SENSOR_FLOOR = -58.0             # dBFS: typical 16 kHz noise of the S3 ADC + amp.  `check` measures YOURS
I2S_SENSOR_FLOOR = -68.0               # INMP441, GAIN_SHIFT 14


def find_board(port=None, board="auto"):
    """-> (port, kind)   kind 'usb' = SuperMini piezo (NDL1 frames),  'i2s' = INMP441 firmware (A5 5A frames).
    port None / 'auto': the first Espressif native-USB device.  board 'auto': decided by the port's USB id."""
    try:
        from serial.tools import list_ports
    except ImportError:
        sys.exit("pyserial is not installed:  pip install pyserial")
    ports = list(list_ports.comports())
    if port in (None, "", "auto"):
        for p in ports:
            if p.vid == USB_VID:
                return p.device, (board if board != "auto" else "usb")
        names = ", ".join(f"{p.device} ({p.description})" for p in ports) or "none"
        sys.exit(f"SuperMini not found (ports: {names}).\n  -> plug it in, or give --port COM5 (and --board i2s for the old INMP441 board)")
    if board != "auto":
        return port, board
    for p in ports:
        if p.device.lower() == str(port).lower():
            return p.device, ("usb" if p.vid == USB_VID else "i2s")
    return port, "i2s"


def open_board(q, port=None, board="auto"):
    """-> (source, kind).  Both sources deliver 16 kHz float blocks into q."""
    port, kind = find_board(port, board)
    try:
        src = USBSource(q, port) if kind == "usb" else ESPSource(q, port)
    except ImportError as e:
        sys.exit(str(e))
    except Exception as e:
        sys.exit(f"cannot open {port}: {e}\n  -> check the port, close the Arduino Serial Monitor")
    print(f"board: {'SuperMini piezo (USB, 80 kHz -> 16 kHz)' if kind == 'usb' else 'ESP32 INMP441 (I2S, 16 kHz)'} on {port}")
    return src, kind


def sensor_floor_for(kind):
    return PIEZO_SENSOR_FLOOR if kind == "usb" else I2S_SENSOR_FLOOR


def clip_hint(kind):
    return "lower the amplifier gain" if kind == "usb" else "raise GAIN_SHIFT in the firmware by 1"


def estimate_hum(x, fs, nominal=50.0):
    """Real mains frequency near `nominal` (grids drift, e.g. 49.8 / 50.3 Hz). None if there is no clear hum.
    (from needle_usb_v5.py)"""
    if len(x) < 8192:
        return None
    nper = int(min(1 << 17, 1 << int(np.log2(len(x) // 2))))
    f, p = welch(x - np.mean(x), fs, nperseg=nper, window="hann", scaling="spectrum")
    zone = (f >= nominal - 3) & (f <= nominal + 3)
    ref = ((f >= nominal - 15) & (f < nominal - 5)) | ((f > nominal + 5) & (f <= nominal + 15))
    if not zone.any() or not ref.any():
        return None
    i = int(np.argmax(np.where(zone, p, 0)))
    if p[i] < 4 * np.median(p[ref]):
        return None
    if 0 < i < len(p) - 1:
        a, b, c = np.log(p[i - 1:i + 2] + 1e-30)
        den = a - 2 * b + c
        return float(f[i] + (0.5 * (a - c) / den if den else 0.0) * (f[1] - f[0]))
    return float(f[i])


class USBSource:
    def __init__(self, q, port):
        try:
            import serial
        except ImportError:
            raise ImportError("pyserial is not installed:  pip install pyserial")
        self._serial = serial
        self.port, self.s = port, None
        self._open(retry=False)
        self.q, self.buf, self.text = q, bytearray(), bytearray()
        self.fs_in, self.decim = None, None
        self.dropped, self.overflows, self.bad, self.adc_ovf, self._ovf0 = 0, 0, 0, 0, None
        self.last_seq, self.n_samp, self.frames = None, 0, 0     # n_samp = samples delivered at 16 kHz
        self.marks, self._mark_prev = [], False                  # BOOT presses (seconds from start)
        self.peak, self.clip = 0.0, 0                            # clip = samples at the ADC limits
        self.stereo, self.peak_ref = False, 0.0                  # (interface of ESPSource; piezo is mono)
        self.cal, self.seen_text, self.last_line = None, "", ""
        self.rest = None                                         # DC rest level, ADC codes
        self._h = self._zi = None
        self._ph = 0
        self._stop, self._t, self._th = False, None, None

    # -- port ------------------------------------------------------------------------------------------
    def _open(self, retry=True):
        while True:
            try:
                s = self._serial.Serial()
                s.port, s.baudrate, s.timeout = self.port, 115200, 0.05   # native USB: baud is ignored
                s.dtr, s.rts = False, False                               # never reset the S3
                s.open()
                self.s = s
                return
            except (self._serial.SerialException, OSError) as e:
                if not retry:
                    raise
                if self._stop:
                    return
                print(f"\n   can't open {self.port} ({e}) - retrying ...", flush=True)
                time.sleep(1.0)

    def _reopen(self):
        print("\n   USB link lost (board reset or unplugged) - reconnecting ...", flush=True)
        try: self.s.close()
        except Exception: pass
        time.sleep(1.0)
        self.buf.clear()
        self._open()
        if not self._stop:
            print(f"   reconnected to {self.port}", flush=True)

    def _hello(self):                                            # the board streams only while it hears this
        while not self._stop:
            try: self.s.write(b"hello\n")
            except Exception: pass
            for _ in range(10):
                if self._stop: return
                time.sleep(0.1)

    def start(self):
        self._th = threading.Thread(target=self._hello, daemon=True); self._th.start()
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start()

    def stop(self):
        self._stop = True
        if self._t: self._t.join(timeout=1.0)
        try: self.s.close()
        except Exception: pass

    # -- text lines between the frames -------------------------------------------------------------------
    def _feed_text(self, data):
        for b in data:
            if b in (10, 13):
                line = self.text.decode("ascii", "ignore").strip()
                self.text.clear()
                if len(line) < 4:
                    continue
                if "cal=" in line and self.cal is None:
                    try:
                        vals = [int(v) for v in line.split("cal=")[1].split()[0].split(",")]
                        if len(vals) == 17 and all(0 <= v < 4000 for v in vals):
                            self.cal = np.array(vals, float)
                    except ValueError:
                        pass
                self.seen_text = (self.seen_text + " " + line)[-3000:]
                if line != self.last_line:
                    print(f"   board says: {line}", flush=True)
                    self.last_line = line
            elif 32 <= b < 127:
                self.text.append(b)
                if len(self.text) > 300:
                    self.text.clear()
            else:
                self.text.clear()

    def code_to_mv(self, code):
        if self.cal is None:
            return float(code) * 3100.0 / 4095.0                 # rough, until the calibration line arrives
        return float(np.interp(code, np.minimum(np.arange(17) * 256, 4095), self.cal))

    # -- frames ---------------------------------------------------------------------------------------
    def _run(self):
        while not self._stop:
            try:
                data = self.s.read(max(1, self.s.in_waiting))
            except (self._serial.SerialException, OSError, AttributeError, TypeError):
                if self._stop: break
                self._reopen(); continue
            if data:
                self.buf += data
            while True:
                i = self.buf.find(b"NDL1")
                if i < 0:
                    if len(self.buf) > 5:                        # keep 2 length bytes + a possible 'NDL'
                        self._feed_text(self.buf[:-5]); del self.buf[:-5]
                    break
                if i < 2:                                        # no room for the length bytes
                    self._feed_text(self.buf[:i + 1]); del self.buf[:i + 1]; continue
                n = struct.unpack_from("<H", self.buf, i - 2)[0]
                if not USB_HDR.size <= n <= 8192:                # not a real frame start
                    self._feed_text(self.buf[:i + 1]); del self.buf[:i + 1]; self.bad += 1; continue
                if i > 2:
                    self._feed_text(self.buf[:i - 2]); del self.buf[:i - 2]
                if len(self.buf) < 2 + n:
                    break
                pkt = bytes(self.buf[2:2 + n]); del self.buf[:2 + n]
                self._frame(pkt)

    def _setup(self, fs_in):
        if fs_in % USB_OUT_FS:
            raise ValueError(f"board sends {fs_in} samples/s, must be a multiple of {USB_OUT_FS}")
        self.fs_in, self.decim = fs_in, fs_in // USB_OUT_FS
        self._h = firwin(20 * self.decim + 1, 7000.0, fs=fs_in)     # anti-alias low-pass below 8 kHz (new Nyquist)
        self._zi = np.zeros(len(self._h) - 1)
        print(f"   streaming {fs_in} samples/s -> {USB_OUT_FS} for the detector", flush=True)

    def _frame(self, pkt):
        _, seq, fs_in, fmt, nch, trig, ovf = USB_HDR.unpack_from(pkt)
        if fmt != 1 or nch != 1:
            self.bad += 1; return
        codes = np.frombuffer(pkt[USB_HDR.size:], "<u2")
        if not len(codes):
            return
        if self.fs_in is None:
            self._setup(fs_in)
        if self._ovf0 is None:
            self._ovf0 = ovf
        self.adc_ovf = (ovf - self._ovf0) % 256
        if self.last_seq is not None:
            gap = (seq - self.last_seq - 1) & 0xFFFFFFFF
            if 0 < gap < 2000:                                   # lost frames: fill with silence, keep timing
                self.overflows += gap
                self._emit(np.full(gap * len(codes), self.rest if self.rest is not None else float(codes.mean())))
            # gap >= 2000: the board was reset (seq restarted) -> nothing to fill
        self.last_seq = seq
        self.frames += 1
        m = bool(trig & 1)                                       # BOOT button (needle_usb_v6.ino)
        if m and not self._mark_prev:
            t = self.n_samp / USB_OUT_FS
            self.marks.append(t)
            print(f"[{t:7.2f}s] MARK (BOOT pressed)", flush=True)
        self._mark_prev = m
        at_rail = int(np.sum((codes >= 4090) | (codes <= 5)))
        if at_rail:
            self.clip += at_rail; self.peak = 1.0
        self._emit(codes)

    def _emit(self, codes):
        c = np.asarray(codes, np.float64)
        if self.rest is None:
            self.rest = float(np.median(c))
        else:
            self.rest += (float(c.mean()) - self.rest) * min(1.0, len(c) / (5.0 * self.fs_in))
        x = (c - self.rest) / 2048.0
        y, self._zi = lfilter(self._h, 1.0, x, zi=self._zi)
        y = y[self._ph::self.decim]
        self._ph = (self._ph - len(x)) % self.decim
        if not len(y):
            return
        self.n_samp += len(y)
        self.peak = max(self.peak, float(np.abs(y).max()))
        try:
            self.q.put_nowait(y)
        except queue.Full:
            self.dropped += 1


def check(port, sec=5.0, board="auto"):
    """Quick link + sensor test: frames/s, lost frames, level, noise floor, mains hum."""
    q = queue.Queue(maxsize=10000)
    src, kind = open_board(q, port, board)
    port = src.port if kind == "usb" else port
    print(f"listening for {sec:g} s on {port} - keep the needle STILL for the first 2 s, then tap the setup ...")
    src.start(); t0 = time.time(); blocks = []
    while time.time() - t0 < sec:
        try: blocks.append(q.get(timeout=0.5))
        except queue.Empty: pass
    src.stop()
    if not blocks:
        seen = getattr(src, "seen_text", "")
        if "ADC ERROR" in seen:
            print("the board says its ADC failed (see the 'board says' line above)")
        elif "needle_usb" in seen:
            print("the board is running but sends no samples -> press RST on the board")
        elif "ESP-ROM" in seen:
            print("the board restarts but the sketch prints nothing -> Arduino IDE: Tools > USB CDC On Boot > Enabled,"
                  " board ESP32S3 Dev Module, upload needle_usb_v6.ino again")
        else:
            print("no frames at all -> wrong port, firmware not uploaded, or Serial Monitor still open (press RST)")
        print("RESULT: NOT OK"); return
    x = np.concatenate(blocks)
    if x.ndim == 2:                                          # reference firmware
        r = x[:, 1]; x = x[:, 0]
        print(f"REFERENCE mic: peak = {np.abs(r).max():.4f} | RMS = {np.sqrt(np.mean(r ** 2)):.5f}"
              + ("   <- zero! check ref mic wiring (L/R must go to 3V3)" if np.abs(r).max() < 1e-4 else ""))
        print("MAIN mic (needle):")
    rms = np.sqrt(np.mean(x ** 2))
    if kind == "usb":
        print(f"frames/s = {src.frames/sec:.1f} (expect 200) | lost = {src.overflows} | bad = {src.bad}"
              f" | ADC overflows on the board = {src.adc_ovf}")
        if src.rest is not None:
            mv = src.code_to_mv(src.rest)
            print(f"rest level at GPIO1 = {mv:.0f} mV (code {src.rest:.0f})  -> best near ~1500 mV, the middle of the range"
                  + ("" if 600 < mv < 2400 else "   <- far from the middle: big swings will clip"))
        print("ADC calibration: " + ("received" if src.cal is not None else "not received (mV are a rough estimate)"))
        print("BOOT marks: " + (f"{len(src.marks)} presses seen" if src.marks else
                                "none (press BOOT during the test; needs needle_usb_v6.ino)"))
    else:
        print(f"frames/s = {len(blocks)/sec:.1f} (expect 100) | lost = {src.overflows} | bad = {src.bad}")
    print(f"audio peak = {np.abs(x).max():.4f} | RMS = {rms:.5f}  (1.0 = full scale)")
    fs = ESP_FS
    y = sosfilt(butter(2, 75.0, "highpass", fs=fs, output="sos"), x)[int(0.3 * fs):int(2.0 * fs)]
    w, h = int(0.08 * fs), int(0.02 * fs)
    r = np.array([y[i:i + w].std() for i in range(0, len(y) - w + 1, h)])
    r = r[r > 1e-7]
    if len(r) >= 5:
        fl = float(np.median(20 * np.log10(r)))
        print(f"noise floor (needle still, first 2 s) = {fl:.1f} dBFS   (built-in default for this board: "
              f"{sensor_floor_for(kind):g})  ->  live ... --sensor-floor {fl:.0f}")
    hum = estimate_hum(x, fs)
    print(f"mains hum: {hum:.2f} Hz -> live ... --mains 50 notches it" if hum else "mains hum: none found")
    ok = np.abs(x).max() > 1e-4 and src.overflows == 0
    print("RESULT:", "OK - sensor and link work" if ok else "NOT OK - signal is zero or frames are lost (check wiring)")
    if np.abs(x).max() >= 0.999:
        print(f"[warn] clipping: {clip_hint(kind)}")

# ==============================================================================================================
# BASIC REPLAY: read_wav + the original offline replay (v1 style)      (was run_online.py)
# ==============================================================================================================
_DOC_RUN_ONLINE = """
Stream a WAV in chunks (as a sound-card callback would) and print every tissue change the moment it is confirmed.

    python run_online.py file.wav [--realtime] [--noise-sec 1.0 | --gate 0.002] [--win 80 --hop 20]
                      [--hp 20] [--lp 6000] [--mains 50] [--despike] [--bands 0,1,2,3]

Energy gate (needle stopped / still in air) is OFF unless you give one of:
    --noise-sec S : the first S seconds of the file are sensor noise only (needle outside the body);
                    gate = 3 x noise level (same idea as Rabiner & Sambur's endpoint detector, which also
                    takes its noise estimate from the start of the recording).
    --gate X      : explicit RMS threshold.  Do NOT guess it: the window-RMS report printed at the end shows
                    where it sits relative to your recording.
Writes <name>_segments.csv (tissue,start_s,end_s,duration_s) in the current folder.
"""

sys.path.insert(0, '.')


def read_wav(path):
    """Return (mono float signal in [-1,1], fs). Handles 8/16/24/32-bit and any channel count."""
    with wave.open(str(path), "rb") as w:
        nch, sw, fs, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 2:
        a = np.frombuffer(raw, dtype="<i2") / 32768.0
    elif sw == 3:                                   # 24-bit little-endian, no native numpy dtype
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        a = np.where(v & 0x800000, v - (1 << 24), v) / 8388608.0
    elif sw == 4:
        a = np.frombuffer(raw, dtype="<i4") / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {sw} bytes")
    a = a[: len(a) // nch * nch].reshape(-1, nch)
    if nch > 1:                                     # keep the loudest channel (do NOT average: it can cancel/attenuate)
        ch = int(np.argmax((a ** 2).mean(0)))
        print(f"[warn] {nch}-channel file: using channel {ch} (loudest)")
        a = a[:, [ch]]
    return a[:, 0], fs


def basic_main(path, realtime=False, min_dur=0.2, gate=None, noise_sec=None, chunk=None, win_ms=80.0, hop_ms=20.0,
         filt=None):
    x, fs = read_wav(path)
    # cold start: nothing pre-trained.  novelty2 = NoveltyKMeans + gate + pruning + boundary-safe births
    clf = OnlineTissueClassifier(fs=fs, method="novelty2", win_ms=win_ms, hop_ms=hop_ms, **(filt or {}))
    if filt:
        print("pre-filter:", {k: v for k, v in filt.items() if v not in (None, False)})
    hop = clf.fe.hop
    if noise_sec:
        gate = clf.calibrate_gate(x[:int(noise_sec * fs)])
        print(f"gate calibrated from first {noise_sec:g}s of noise: gate_rms = {gate:.5f}")
    elif gate is not None:
        clf.gate_rms = gate
    wr = clf.window_rms(x[int((noise_sec or 0) * fs):])
    p5, p50, p95 = np.percentile(wr, [5, 50, 95])
    print(f"window RMS of the recording: p5={p5:.5f} p50={p50:.5f} p95={p95:.5f}")
    if clf.gate_rms is not None:
        frac = float((wr < clf.gate_rms).mean())
        print(f"gate_rms={clf.gate_rms:.5f}  -> {100*frac:.1f}% of windows are below it")
        if clf.gate_rms > 0.5 * p5:
            print("[warn] gate is above half of the quietest 5% of windows: quiet tissue may be treated as idle. "
                  "Use a lower gate (measure noise with the needle outside the body).")
    chunk = chunk or hop                               # any chunk size gives the same result (pipeline re-blocks to one hop)
    worst = 0.0
    for i in range(0, len(x), chunk):
        t0 = time.perf_counter()
        evs = clf.process(x[i:i + chunk])
        worst = max(worst, (time.perf_counter() - t0) * 1e3)
        for ev in evs:
            if ev["switched"]:   # ev['t'] = CENTRE of the analysis window; the decision exists win_ms/2 later (wall-clock)
                print(f"[t={ev['t']:6.3f}s] (available at {ev['t']+win_ms/2000:6.3f}s) tissue {ev['tissue']+1}  started at {ev['since']:.3f}s  (confirmed live)")
        if realtime: time.sleep(max(0, chunk / fs - (time.perf_counter() - t0)))
    segs = clean_segments(clf.segments(), min_dur)
    out = Path(f"{Path(path).stem}_segments.csv")  # works with / and \ on Windows, always saved in cwd
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["segment", "tissue", "start_s", "end_s", "duration_s"])
        for n, (l, a, b, d) in enumerate(segs, 1): w.writerow([n, l + 1, f"{a:.3f}", f"{b:.3f}", f"{d:.3f}"])
    print(f"\nclusters discovered: {clf.cl.k} | worst per-hop processing time: {worst:.2f} ms (budget 100 ms)")
    if clf.gate_rms is not None:
        n = len(clf.T); bad = clf.n_idle + clf.n_skip
        print(f"gate: {bad}/{n} hops ignored ({100*bad/max(n,1):.1f}%): idle={clf.n_idle}, single-skip={clf.n_skip}")
        if bad > 0.15 * n:
            print("[warn] more than 15% of the recording was ignored by the gate - check the gate value.")
    for n, (l, a, b, d) in enumerate(segs, 1): print(f"  seg {n}: tissue {l+1}  {a:.3f}s -> {b:.3f}s  ({d:.3f}s)")
    print(f"saved: {out}")


def _opt(argv, name, cast):
    if name in argv:
        k = argv.index(name); v = cast(argv[k + 1]); del argv[k:k + 2]; return v
    return None


def _cli_run_online():
    argv = sys.argv[1:]
    gate, noise_sec, chunk = _opt(argv, "--gate", float), _opt(argv, "--noise-sec", float), _opt(argv, "--chunk", int)
    win_ms, hop_ms = _opt(argv, "--win", float) or 80.0, _opt(argv, "--hop", float) or 20.0
    # optional pre-filters (all OFF unless given):
    #   --hp 20      high-pass, Hz   : hand motion / DC drift         --lp 6000   low-pass, Hz : everything above your band
    #   --mains 50   notch 50 Hz + harmonics (use 60 in 60-Hz countries)
    #   --despike    remove electrical pulses (Hampel)  [--spike-k 6: lower = more aggressive]
    #   --bands 0,1,2,3  keep only these feature indices (e.g. drop wavelet bands above --lp)
    bands = _opt(argv, "--bands", str)
    filt = dict(hp_hz=_opt(argv, "--hp", float), lp_hz=_opt(argv, "--lp", float), mains_hz=_opt(argv, "--mains", float),
                spike_k=_opt(argv, "--spike-k", float) or 6.0, despike="--despike" in argv,
                feat_idx=[int(b) for b in bands.split(",")] if bands else None)
    rt = "--realtime" in argv
    args = [a for a in argv if not a.startswith("--")]
    basic_main(args[0], rt, gate=gate, noise_sec=noise_sec, chunk=chunk, win_ms=win_ms, hop_ms=hop_ms, filt=filt)


# ==============================================================================================================
# LIVE: the live program (microphone / ESP32 / simulate a wav)      (was live_mic.py)
# ==============================================================================================================
_DOC_LIVE_MIC = """
LIVE tissue classification from a microphone.

    pip install sounddevice numpy scipy
    python live_mic.py --list                 # show audio devices (note the number of your mic)
    python live_mic.py --device 1             # start; Ctrl+C to stop
    python live_mic.py --device 1 --noise-sec 1.5     # first 1.5 s = needle OUTSIDE the body -> turns the energy gate on

ESP32 + INMP441 (our setup, firmware/needle_daq):
    python live_mic.py --port COM9 --check    # 5 s link/mic test
    python live_mic.py --port COM9            # live; BOOT button = MARK (printed + saved in _marks.csv)

Test WITHOUT a microphone (plays a WAV through exactly the same live path):
    python live_mic.py --simulate biopsy_sim.wav

What you get
  * console: one line when the tissue changes, plus a status line every second (level meter helps checking the mic)
  * PREFIX.wav            raw audio of the session (replay later offline:  python run_online.py PREFIX.wav)
  * PREFIX_events.csv     every tissue change, written live
  * PREFIX_segments.csv   final cleaned segments, written when you press Ctrl+C
  * --udp IP:PORT         ALSO sends every event as one JSON line over UDP (to another program / PC)

FILTERS are all OFF.  Turn them ON in ONE of two ways:
  (1) edit the FILTERS block just below, e.g.   FILTERS = dict(hp_hz=20, mains_hz=50, despike=True, ...)
  (2) command line flags:  --hp 20  --mains 50  --lp 6000  --despike  --bands 0,1,2,3
      (a flag given on the command line overrides the FILTERS block)
"""

# =====================  FILTERS  (all OFF)  =====================================================
FILTERS = dict(
    hp_hz=None,        # high-pass in Hz  (hand motion / DC drift).        try 20
    lp_hz=None,        # low-pass in Hz   (everything above your band).    try 6000 (and set feat_idx)
    mains_hz=50,       # notch 50 Hz + harmonics (mains hum).  v3: ON by default (None = off)
    despike=False,     # True = remove electrical pulses (Hampel)
    spike_k=6.0,       # despike strength: lower = more aggressive
    feat_idx=None,     # keep only these feature indices, e.g. [0, 1, 2, 3]
)
# ================================================================================================


# ---------------------------------------------------------------- audio sources (producer side)
class MicSource:
    """Real microphone via sounddevice.  The callback only copies the block into a queue (must stay fast)."""
    def __init__(self, q, fs, hop, device=None, channel=0):
        import sounddevice as sd
        self.q, self.channel, self.dropped, self.overflows = q, channel, 0, 0
        self.stream = sd.InputStream(device=device, samplerate=fs, channels=channel + 1, dtype="float32",
                                     blocksize=hop, latency="low", callback=self._cb)
    def _cb(self, indata, frames, time_info, status):
        if status:
            self.overflows += 1                       # input overflow reported by PortAudio
        try:
            self.q.put_nowait(np.array(indata[:, self.channel], dtype=np.float64))
        except queue.Full:
            self.dropped += 1                         # consumer too slow -> block lost
    def start(self): self.stream.start()
    def stop(self):
        self.stream.stop(); self.stream.close()


class FileSource:
    """Plays a WAV into the same queue (for testing without a mic).  speed 1 = real time, 0 = as fast as possible."""
    def __init__(self, q, path, hop, speed=1.0, ref_path=None):
        self.x, self.fs = read_wav(path)
        if ref_path:                                                        # 2 columns: [main, ref]
            r = read_wav(ref_path)[0]; n = min(len(self.x), len(r))
            self.x = np.stack([self.x[:n], r[:n]], axis=1)
        self.q, self.hop, self.speed, self.dropped, self.overflows = q, hop, speed, 0, 0
        self._stop, self._t = False, None
    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start()
    def _run(self):
        t0 = time.perf_counter()
        for n, i in enumerate(range(0, len(self.x) - self.hop + 1, self.hop)):
            if self._stop: return
            if self.speed > 0:
                wait = t0 + (n + 1) * self.hop / self.fs / self.speed - time.perf_counter()
                if wait > 0: time.sleep(wait)
            try:
                if self.speed == 0: self.q.put(self.x[i:i + self.hop])      # fast mode: wait for the consumer
                else: self.q.put_nowait(self.x[i:i + self.hop])
            except queue.Full:
                self.dropped += 1
        self.q.put(None)                                                    # end-of-file marker
    def stop(self): self._stop = True


# ---------------------------------------------------------------- output sinks
class Out:
    def __init__(self, prefix, udp, files=True):
        self.csv_f = self.csv = None
        if files:
            self.csv_f = open(f"{prefix}_events.csv", "w", newline="")
            self.csv = csv.writer(self.csv_f); self.csv.writerow(["wall_iso", "stream_t_s", "event", "tissue", "since_s", "decision_available_s"])
        self.sock, self.addr = None, None
        if udp:
            host, port = udp.rsplit(":", 1)
            self.sock, self.addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port))
    def send(self, msg, console=None):
        if console: print(console, flush=True)
        if self.sock:
            try: self.sock.sendto((json.dumps(msg) + "\n").encode(), self.addr)
            except OSError: pass
        if self.csv and msg["type"] != "status":
            self.csv.writerow([msg["wall"], f'{msg["t"]:.3f}', msg["type"], msg.get("tissue", ""),
                               "" if msg.get("since") is None else f'{msg["since"]:.3f}', f'{msg["avail"]:.3f}'])
            self.csv_f.flush()
    def close(self):
        if self.csv_f: self.csv_f.close()


def live_parse():
    p = argparse.ArgumentParser(description="Live tissue classification from a microphone")
    p.add_argument("--list", action="store_true", help="list audio devices and exit")
    p.add_argument("--port", default=None,
                   help="board port: auto (find the SuperMini), or e.g. COM9 / /dev/ttyACM0 (uses the board instead of a sound card)")
    p.add_argument("--board", default="auto", choices=["auto", "usb", "i2s"],
                   help="usb = SuperMini piezo (needle_usb_v6.ino), i2s = INMP441 (needle_daq.ino). auto = by USB id")
    p.add_argument("--check", action="store_true", help="with --port: 5 s link/mic test, then exit")
    p.add_argument("--device", type=int, default=None, help="input device number (see --list); default = system default")
    p.add_argument("--channel", type=int, default=0, help="which input channel to use (0 = first)")
    p.add_argument("--fs", type=int, default=16000, help="sample rate; if the device refuses, try 44100 or 48000")
    p.add_argument("--win", type=float, default=80.0, help="analysis window, ms")
    p.add_argument("--hop", type=float, default=20.0, help="hop, ms")
    # ---- v3 decision settings (defaults = what worked best on the 17 Dec recordings) ----
    p.add_argument("--quiet-sec", type=float, default=1.5,
                   help="first S seconds: needle STILL, touching nothing -> measures the noise floor for the gate")
    p.add_argument("--no-gate", action="store_true", help="turn the activity gate OFF (old behaviour: silence is classified too)")
    p.add_argument("--sensor-floor", type=float, default=None,
                   help="sensor self-noise in dBFS (default: -58 piezo board, -68 INMP441). `check` measures yours. "
                        "Used if the start was not quiet")
    p.add_argument("--gate-margin", type=float, default=4.0, help="gate = noise floor + this many dB")
    p.add_argument("--impulse-db", type=float, default=15.0,
                   help="a 20 ms block this many dB above the last second = transient (tap/pop): reported, never a tissue. 0 = off")
    p.add_argument("--confirm-ms", type=float, default=300.0,
                   help="a new tissue must hold this long AFTER it was detected before it is announced (0 = announce at once)")
    p.add_argument("--k-ref", type=float, default=2.0, help="novelty sensitivity: higher = needs a bigger change (v2 used 1.5)")
    p.add_argument("--cusum-h", type=float, default=4.0, help="novelty evidence needed for a new tissue (v2 used 3)")
    p.add_argument("--shape", action="store_true", help="use level-free spectral SHAPE features (experimental)")
    p.add_argument("--no-revive", action="store_true", help="do not reuse old tissue numbers (v2 behaviour)")
    p.add_argument("--v2", action="store_true",
                   help="behave like sajad v2 (no gate, no impulse filter, k_ref 1.5, h 3, no revive) for comparison")
    p.add_argument("--status", type=float, default=1.0, help="status line every S seconds (0 = off)")
    p.add_argument("--min-dur", type=float, default=0.2, help="shortest segment kept in the final cleaned list, s")
    p.add_argument("--duration", type=float, default=None, help="stop automatically after S seconds")
    p.add_argument("--out", default=None, help="file prefix (default live_YYYYmmdd_HHMMSS)")
    p.add_argument("--no-files", action="store_true", help="do not write wav/csv files")
    p.add_argument("--udp", default=None, help="send every event as a JSON line to IP:PORT, e.g. 127.0.0.1:9000")
    p.add_argument("--ref-sec", type=float, default=1.5,
                   help="reference mic: first S s = needle touching nothing, room quiet -> calibrates the external-sound filter")
    p.add_argument("--ref-factor", type=float, default=3.0, help="reference mic: ref louder than factor x its quiet level = sound in the room")
    p.add_argument("--ratio-k", type=float, default=2.0,
                   help="reference mic: ...and main/ref ratio below k x normal = that sound came from OUTSIDE -> window ignored")
    p.add_argument("--no-ref", action="store_true", help="ignore the reference mic even if the firmware sends it")
    p.add_argument("--ref-on-db", type=float, default=6.0,
                   help="reference mic: needle ACTIVE when the main mic is this many dB above what the room explains")
    p.add_argument("--ref-off-db", type=float, default=3.0, help="reference mic: needle IDLE again below this")
    p.add_argument("--no-ref-gate", action="store_true",
                   help="reference mic: only drop loud room sounds (v3.0), do not gate on the needle-only part")
    p.add_argument("--simulate-ref", default=None, help="with --simulate: WAV of the reference channel")
    p.add_argument("--show-transients", action="store_true", help="also print short excursions that were not confirmed")
    p.add_argument("--send-status", action="store_true", help="also send the status line over UDP")
    p.add_argument("--simulate", default=None, help="WAV file to play instead of the microphone (test mode)")
    p.add_argument("--speed", type=float, default=1.0, help="simulate: 1 = real time, 0 = as fast as possible")
    # filters (override the FILTERS block)
    p.add_argument("--hp", type=float, default=None); p.add_argument("--lp", type=float, default=None)
    p.add_argument("--mains", type=float, default=None); p.add_argument("--despike", action="store_true")
    p.add_argument("--spike-k", type=float, default=None); p.add_argument("--bands", default=None, help="e.g. 0,1,2,3")
    return p.parse_args()


def live_main():
    a = live_parse()
    if a.check:
        check(a.port, board=a.board); return
    if a.list:
        try:
            import sounddevice as sd
        except ImportError:
            sys.exit("sounddevice is not installed:  pip install sounddevice")
        print(sd.query_devices()); return

    filt = dict(FILTERS)
    if a.hp is not None: filt["hp_hz"] = a.hp
    if a.lp is not None: filt["lp_hz"] = a.lp
    if a.mains is not None: filt["mains_hz"] = a.mains or None          # --mains 0 turns the notch off
    if a.despike: filt["despike"] = True
    if a.spike_k is not None: filt["spike_k"] = a.spike_k
    if a.bands: filt["feat_idx"] = [int(b) for b in a.bands.split(",")]

    fs = a.fs
    kind = "mic"
    if a.port:
        fs = ESP_FS                                   # both boards deliver 16 kHz (the piezo board is converted)
    if a.simulate:
        fs = read_wav(a.simulate)[1]
    if a.v2:                                                                # old behaviour, for comparison
        a.no_gate, a.impulse_db, a.k_ref, a.cusum_h, a.no_revive, a.shape = True, 0.0, 1.5, 3.0, True, False
    v3 = dict(feat_mode="shape" if a.shape else "raw", impulse_db=a.impulse_db or None,
              revive=not a.no_revive, k_ref=a.k_ref, h=a.cusum_h)
    clf = OnlineTissueClassifier(fs=fs, method="novelty2", win_ms=a.win, hop_ms=a.hop, **v3, **filt)
    hop = clf.fe.hop
    on = {k: v for k, v in filt.items() if v not in (None, False) and k != "spike_k"}
    print(f"fs={fs} Hz  window={a.win:g} ms  hop={a.hop:g} ms  filters ON: {on if on else 'none'}")
    print(f"decision: gate {'OFF' if a.no_gate else 'ON'} | impulse filter {str(a.impulse_db) + ' dB' if a.impulse_db else 'OFF'}"
          f" | confirm {a.confirm_ms:g} ms | k_ref {a.k_ref:g}, h {a.cusum_h:g} | features {v3['feat_mode']}")
    an = Announcer(confirm_ms=a.confirm_ms, win_ms=a.win)

    q = queue.Queue(maxsize=max(50, int(10.0 / (a.hop / 1000.0))))            # ~10 s of buffering
    if a.port:
        src, kind = open_board(q, a.port, a.board)
    elif a.simulate:
        src = FileSource(q, a.simulate, hop, a.speed, a.simulate_ref)
    else:
        try:
            src = MicSource(q, fs, hop, a.device, a.channel)
        except ImportError:
            sys.exit("sounddevice is not installed:  pip install sounddevice")
        except Exception as e:
            sys.exit(f"cannot open the microphone: {e}\n  -> run --list, pick --device N, or try --fs 44100 / 48000")

    if a.out:
        prefix = a.out
    else:                                                                   # all sessions go into host/recordings/
        Path("recordings").mkdir(exist_ok=True)
        prefix = str(Path("recordings") / datetime.now().strftime("live_%Y%m%d_%H%M%S"))
    if a.sensor_floor is None:
        a.sensor_floor = sensor_floor_for(kind)
        if a.simulate:                                # replay: use the floor saved with the recording, if any
            a.sensor_floor = recording_info(Path(a.simulate)).get("sensor_floor_db", a.sensor_floor)
    out = Out(prefix, a.udp, files=not a.no_files)
    wav = None
    if not a.no_files:
        wav = wave.open(f"{prefix}.wav", "wb"); wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(fs)

    ref = dict(rej=RefRejector(fs=fs, win_ms=a.win, mains_hz=filt.get("mains_hz") or 50.0,
                               ref_factor=a.ref_factor, ratio_k=a.ratio_k),
               on=False, cal_m=[], cal_r=[], need=int(a.ref_sec * fs), wav=None, ext=False, n_ext_events=0)
    state = dict(cur=None, idle=False, n=0, worst=0.0, ann=None, pend=None, transients=0)
    wall0 = time.monotonic()
    lvl = np.zeros(max(1, int(0.5 / (a.hop / 1000.0))))                      # ~0.5 s of block RMS for the meter

    def handle(blk):
        if blk.ndim == 2:                                                     # main + reference mic
            rblk, blk = blk[:, 1], blk[:, 0]
            if not a.no_ref:
                if ref["wav"] is None and not a.no_files:
                    ref["wav"] = wave.open(f"{prefix}_ref.wav", "wb"); ref["wav"].setnchannels(1)
                    ref["wav"].setsampwidth(2); ref["wav"].setframerate(fs)
                if ref["wav"] is not None:
                    ref["wav"].writeframes((np.clip(rblk, -1, 1) * 32767).astype("<i2").tobytes())
                R = ref["rej"]
                if not ref["on"]:                                             # collect the quiet calibration part
                    ref["cal_m"].append(blk); ref["cal_r"].append(rblk)
                    if sum(len(b) for b in ref["cal_m"]) >= ref["need"]:
                        try:
                            fl, br = R.calibrate(np.concatenate(ref["cal_m"]), np.concatenate(ref["cal_r"]))
                            ref["on"] = True
                            clf._lvl_hist.clear()                              # from now on: needle-only levels
                            print(f"REFERENCE mic ON: quiet ref level {fl:.5f}, normal main/ref ratio {br:.2f} "
                                  f"-> room sounds louder than {a.ref_factor:g}x will be ignored", flush=True)
                        except ValueError as e:
                            print(f"[ref] {e}")
                ext = R.step(blk, rblk) if ref["on"] else False
                clf.force_skip = ext
                if ref["on"] and not a.no_ref_gate:                           # v3.1: needle-only activity
                    clf.ext_level = R.excess_db()
                    clf.force_idle = not R.needle_active(a.ref_on_db, a.ref_off_db)
                if ext and not ref["ext"]:
                    ref["n_ext_events"] += 1
                    print(f"[{state['n']/fs:7.2f}s] (external sound ignored: ref {R.last['ref']:.4f}, "
                          f"main/ref {R.last['ratio']:.2f}x normal)", flush=True)
                ref["ext"] = ext
        if wav is not None:
            wav.writeframes((np.clip(blk, -1, 1) * 32767).astype("<i2").tobytes())
        t0 = time.perf_counter()
        evs = clf.process(blk)
        state["worst"] = max(state["worst"], (time.perf_counter() - t0) * 1e3)
        state["n"] += len(blk)
        lvl[:-1] = lvl[1:]; lvl[-1] = float(np.sqrt(np.mean(blk ** 2)))
        for e in evs:
            iso = datetime.now().isoformat(timespec="milliseconds")
            for m in an.step(e):
                tt, typ = m["t"], m["type"]
                m["wall"] = iso
                m.setdefault("avail", tt)
                if typ == "switch":
                    state["cur"] = m["tissue"]
                    extra = "  [after a puncture/transient]" if m["punct"] else ""
                    word = "START: TISSUE" if m["first"] else "TISSUE"
                    out.send(m, f"[{tt:7.2f}s] {word} {m['tissue']}   (started {m['since']:.2f}s, decided at {m['avail']:.2f}s){extra}")
                elif typ == "impulse":
                    db = m.get("db")
                    out.send(m, f"[{tt:7.2f}s] ! EVENT {'+%.0f dB ' % db if db else ''}(puncture or tap) -> not a tissue by itself")
                elif typ == "idle":
                    state["idle"] = True
                    out.send(m, f"[{tt:7.2f}s] IDLE   (no needle vibration: needle still / in air)")
                elif typ == "active":
                    state["idle"] = False
                    out.send(m, f"[{tt:7.2f}s] ACTIVE (needle vibration again)")
                elif typ == "nosignal":
                    out.send(m, f"[{tt:7.2f}s] NO SIGNAL: " + ("the sensor is flat -> check the amp wires (3V3, GND, OUT -> GPIO1) "
                                 "and the piezo" if kind == "usb" else "the mic sends zeros -> check the wires (VDD, GND, L/R, SD)"))
                elif typ == "signal":
                    out.send(m, f"[{tt:7.2f}s] signal is back")
            if a.show_transients and an.n_transients != state["transients"]:
                print(f"[{e['t']:7.2f}s] (short change not confirmed, ignored)", flush=True)
            state["transients"] = an.n_transients

    def status():
        el = time.monotonic() - wall0
        lag = max(0.0, el - state["n"] / fs)                                # growing = not keeping up
        db = 20 * np.log10(max(float(np.sqrt(np.mean(lvl ** 2))), 1e-9))
        s = dict(type="status", t=state["n"] / fs, avail=state["n"] / fs, wall=datetime.now().isoformat(timespec="milliseconds"),
                 tissue=state["cur"], level_db=round(db, 1), lag_s=round(lag, 3), worst_ms=round(state["worst"], 2),
                 dropped=src.dropped)
        now = "IDLE" if state["idle"] else ("tissue " + str(state["cur"]) if state["cur"] else "warming up")
        line = (f"[{s['t']:7.2f}s] now: {now}"
                f" | level {db:6.1f} dBFS | lag {lag*1e3:5.0f} ms | worst hop {state['worst']:.2f} ms"
                f" | dropped {src.dropped} | events {an.n_impulses} | unconfirmed {an.n_transients}"
                + (f" | external sounds ignored {ref['n_ext_events']}" if ref["on"] else ""))
        if a.send_status: out.send(s, line)
        else: print(line, flush=True)
        state["worst"] = 0.0

    src.start()
    print("listening ... (Ctrl+C to stop). The first tissue appears after ~0.5 s of warm-up.")
    try:
        if a.no_gate:
            print("activity gate is OFF")
        else:
            print(f"measuring the noise floor: keep the needle STILL and touching nothing for {a.quiet_sec:g} s ...", flush=True)
            need, buf = int(a.quiet_sec * fs), []
            while sum(len(b) for b in buf) < need:
                b = q.get()
                if b is None: break
                buf.append(b)
            quiet = np.concatenate(buf)
            if quiet.ndim == 2: quiet = quiet[:, 0]
            try:
                fl, gdb, used = clf.calibrate_floor(quiet, sensor_floor_db=a.sensor_floor, margin_db=a.gate_margin)
                state["floor"] = clf.measured_floor_db
                if used:
                    above = clf.measured_floor_db - a.sensor_floor
                    print(f"[!] the start was NOT quiet ({clf.measured_floor_db:.0f} dBFS = {above:.0f} dB above the mic self-noise)"
                          f" -> using {a.sensor_floor:g} dBFS instead")
                    if above > 15:
                        print("[!] ROOM TOO NOISY: the mic hears the room, needle sounds can be hidden under it.\n"
                              "    Use a quiet room, seal the mic from the air, or connect the reference mic.", flush=True)
                print(f"gate ON: floor {fl:.1f} dBFS -> below {gdb:.1f} dBFS = IDLE (not classified)", flush=True)
            except ValueError:
                clf.set_floor(a.sensor_floor, a.gate_margin)
                print("[!] NO SIGNAL during calibration (all zeros) -> check the mic wires. Gate set from the sensor floor.")
            for b in buf: handle(b)                                           # these blocks are part of the session
        next_status = time.monotonic() + a.status
        while True:
            if a.duration and (time.monotonic() - wall0) > a.duration: break
            try:
                blk = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if blk is None: break
            handle(blk)
            if a.status and time.monotonic() >= next_status:
                status(); next_status += a.status
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        if wav is not None: wav.close()
        if ref["wav"] is not None: ref["wav"].close()
        segs = clean_segments(clf.segments(), a.min_dur)
        print(f"\nstopped. clusters discovered: {clf.cl.k}, dropped blocks: {src.dropped}, input overflows / lost frames: {src.overflows}")
        for n, (l, s0, s1, d) in enumerate(segs, 1):
            print(f"  seg {n}: tissue {l+1}  {s0:.3f}s -> {s1:.3f}s  ({d:.3f}s)")
        if not a.no_files:
            with open(f"{prefix}_segments.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["segment", "tissue", "start_s", "end_s", "duration_s"])
                for n, (l, s0, s1, d) in enumerate(segs, 1): w.writerow([n, l + 1, f"{s0:.3f}", f"{s1:.3f}", f"{d:.3f}"])
            if hasattr(src, "marks"):
                with open(f"{prefix}_marks.csv", "w", newline="") as fh:
                    w = csv.writer(fh); w.writerow(["mark", "t_s"])
                    for n, t in enumerate(src.marks, 1): w.writerow([n, f"{t:.3f}"])
                print(f"BOOT marks: {len(src.marks)}  | peak level {src.peak:.3f}"
                      + (f"  [clipping! {clip_hint(kind)}]" if src.peak >= 0.999 else ""))
            if kind == "usb":
                print(f"piezo board: {src.clip} samples at the ADC limits | ADC overflows {src.adc_ovf} | "
                      f"rest level {src.code_to_mv(src.rest or 0):.0f} mV")
            info = dict(board=kind, fs=fs, sensor_floor_db=a.sensor_floor, measured_floor_db=state.get("floor"),
                        port=getattr(src, "port", None), board_fs=getattr(src, "fs_in", None),
                        clip_samples=getattr(src, "clip", None), lost_frames=src.overflows, dropped=src.dropped,
                        marks=len(getattr(src, "marks", [])), start=datetime.fromtimestamp(time.time() - (time.monotonic() - wall0))
                        .isoformat(timespec="seconds"),
                        cal_mV=None if getattr(src, "cal", None) is None else src.cal.tolist())
            with open(f"{prefix}_info.json", "w") as fh:
                json.dump(info, fh, indent=1)
            print(f"saved: {prefix}.wav, {prefix}_events.csv, {prefix}_segments.csv, {prefix}_info.json")
        out.close()


def _cli_live_mic():
    live_main()


# ==============================================================================================================
# SCORE: grade recordings against BOOT marks, compare v2 / v3 settings      (was score.py)
# ==============================================================================================================
_DOC_SCORE = """
score.py  -  grade the code against YOUR BOOT presses (the real crossing times).   (sajad v3)

How to record a run that can be scored:
    py live_mic.py --port COM9
    * first 2 s: needle STILL, touching nothing (the noise floor is measured here)
    * press BOOT exactly when the needle crosses into a new layer (and when it goes back)
    * Ctrl+C at the end  ->  recordings\\live_<time>.wav  +  _marks.csv   (+ _ref.wav with the reference mic)

Then score it (re-runs the SAME audio through several settings):
    py score.py recordings\\live_20261218_150512.wav
    py score.py recordings                       # every recording in the folder
    py score.py recordings --tol 0.3             # matching window in s (default 0.25)

Recordings WITHOUT BOOT marks are still analysed: you get how many tissue changes, events and idle
periods each setting announces (useful to see false alarms), but no found/missed numbers.

Columns:
    found   = BOOT crossings with a code boundary within +-tol        (needs marks)
    extra   = code boundaries with no BOOT press near them (false alarms)
    delay   = when the code DECIDED - BOOT time (median / max)           (needs marks)
    changes = tissue changes announced     events = transients (tap / puncture)     idle = quiet periods
Note: your BOOT press itself is ~100-200 ms late (reaction time).  Saves <recording>_score.csv.
"""

QUIET_SEC, SENSOR_FLOOR = 1.5, -68.0
V2 = dict(gate=False, impulse_db=None, k_ref=1.5, h=3.0, revive=False, confirm_ms=300, backdated=True, nosignal=False)
V3 = dict(gate=True, impulse_db=15.0, k_ref=2.0, h=4.0, revive=True, confirm_ms=300, backdated=False)
SETTINGS = [
    ("v2 (old: confirm300 back-dated)", V2),
    ("v3 default (confirm 300)",        V3),
    ("v3 faster (confirm 150)",         dict(V3, confirm_ms=150)),
    ("v3 fastest (confirm 0)",          dict(V3, confirm_ms=0)),
    ("v3 loudness-free (--shape)",      dict(V3, shape=True)),
]


def recording_info(wav):
    """<recording>_info.json written by live (test_1_3).  {} for older recordings."""
    f = Path(wav).with_name(Path(wav).stem + "_info.json")
    try:
        return json.load(open(f)) if f.exists() else {}
    except (OSError, ValueError):
        return {}


def score_run(x, fs, cfg, ref=None, mains=50.0, sensor_floor=SENSOR_FLOOR):
    """same streaming logic as live_mic.py.  -> (switches [(start_s, decided_s, tissue)], all messages)"""
    clf = OnlineTissueClassifier(fs=fs, method="novelty2", win_ms=80.0, hop_ms=20.0, mains_hz=mains,
                                 impulse_db=cfg["impulse_db"], k_ref=cfg["k_ref"], h=cfg["h"], revive=cfg["revive"],
                                 feat_mode="shape" if cfg.get("shape") else "raw",
                                 nosignal_rms=1e-5 if cfg.get("nosignal", True) else -1.0)
    if cfg["gate"]:
        try:
            clf.calibrate_floor(x[:int(QUIET_SEC * fs)], sensor_floor_db=sensor_floor)
        except ValueError:
            clf.set_floor(sensor_floor)
    rej = None
    if ref is not None:
        rej = RefRejector(fs=fs, mains_hz=mains or 50.0)
        k = int(QUIET_SEC * fs); rej.calibrate(x[:k], ref[:k])
    an = Announcer(confirm_ms=cfg["confirm_ms"], backdated=cfg["backdated"])
    msgs, hop = [], clf.fe.hop
    for i in range(0, len(x), hop):
        if rej is not None:
            clf.force_skip = rej.step(x[i:i + hop], ref[i:i + hop])
            clf.ext_level = rej.excess_db()                           # v3.1: needle-only activity
            clf.force_idle = not rej.needle_active()
        for e in clf.process(x[i:i + hop]):
            msgs += an.step(e)
    sw = [(m["since"], m["avail"], m["tissue"]) for m in msgs if m["type"] == "switch" and not m["first"]]
    sw += [(m["t"], m["t"] + 0.04, 0) for m in msgs if m["type"] == "active"]      # contact start = a crossing too
    return sorted(sw), msgs


def read_marks(wav):
    f = wav.with_name(wav.stem + "_marks.csv")
    if not f.exists():
        return []
    with open(f) as fh:
        return [float(r["t_s"]) for r in csv.DictReader(fh)]


def score(wav, tol):
    marks = read_marks(wav)
    x, fs = read_wav(str(wav))
    rf = wav.with_name(wav.stem + "_ref.wav")
    ref = None
    if rf.exists():
        ref = read_wav(str(rf))[0]; n = min(len(x), len(ref)); x, ref = x[:n], ref[:n]
    info = recording_info(wav)
    sfl = info.get("sensor_floor_db") or SENSOR_FLOOR
    print(f"\n=== {wav.name}   ({len(x)/fs:.1f} s, " + (f"{len(marks)} BOOT marks" if marks else "NO BOOT marks -> counts only")
          + f", {info.get('board', 'i2s')} board, sensor floor {sfl:g} dBFS)")
    print(f"{'setting':<36}{'found':>8}{'extra':>7}{'delay med/max':>16}{'changes':>9}{'events':>8}{'idle':>6}")
    todo = [(n, c, None) for n, c in SETTINGS]
    if ref is not None:
        todo += [("REF + " + n, c, ref) for n, c in SETTINGS[1:]]
    rows = []
    for name, cfg, rr in todo:
        b, msgs = score_run(x, fs, cfg, rr, sensor_floor=sfl)
        n_ev = sum(m["type"] == "impulse" for m in msgs); n_idle = sum(m["type"] == "idle" for m in msgs)
        n_ch = sum(m["type"] == "switch" and not m["first"] for m in msgs)
        found, extra, dm = "-", "-", "-"
        if marks:
            used, dels = set(), []
            for m in marks:
                cand = [(abs(o - m), k) for k, (o, a, t) in enumerate(b) if k not in used and abs(o - m) <= tol]
                if cand:
                    _, k = min(cand); used.add(k); dels.append(1000 * (b[k][1] - m))
            found, extra = f"{len(used)}/{len(marks)}", len(b) - len(used)
            dm = f"{np.median(dels):.0f}/{max(dels):.0f} ms" if dels else "-"
        print(f"{name:<36}{found:>8}{extra:>7}{dm:>16}{n_ch:>9}{n_ev:>8}{n_idle:>6}")
        rows.append([name, found, extra, dm, n_ch, n_ev, n_idle, " ".join(f"{o:.2f}" for o, a, t in b)])
    out = wav.with_name(wav.stem + "_score.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["setting", "found", "extra", "delay_med_max", "changes", "events", "idle", "boundaries_s"])
        w.writerows(rows)
    print(f"saved: {out}")


def _cli_score():
    p = argparse.ArgumentParser(description="score the code against BOOT marks")
    p.add_argument("path", help="a .wav recording, or a folder of recordings")
    p.add_argument("--tol", type=float, default=0.25, help="matching window in seconds (default 0.25)")
    a = p.parse_args()
    P = Path(a.path)
    wavs = sorted(w for w in (P.glob("*.wav") if P.is_dir() else [P]) if not w.stem.endswith(("_ref", "_80k")))
    if not wavs:
        sys.exit("no .wav found")
    for w in wavs:
        score(w, a.tol)


# ==============================================================================================================
# MATERIALS: named-material tracker (learn / report / forget / live)      (was sajad_live.py)
# ==============================================================================================================
_DOC_SAJAD_LIVE = """
sajad v2 -- material tracker with NAMED materials (no endless new clusters).

Why v1 failed: the clustering had never heard any material, so every sound that was "different"
(a tap, a scratch, a hand movement) became a NEW tissue.  Here the code first LEARNS each material
once from a short labelled recording, and afterwards can only answer with one of those names
(or "unknown").  It never invents a new one.

    py sajad_live.py --port COM9 --check                 # 5 s link / mic test
    py sajad_live.py --port COM9 --learn air             # learn a material (10 s, needle moving in it)
    py sajad_live.py --port COM9 --learn silicone
    py sajad_live.py --port COM9 --learn tap             # learn the taps / knocks you want IGNORED
    py sajad_live.py --report                            # how different the learnt materials are
    py sajad_live.py --port COM9                         # LIVE: prints NOW IN: <material>
    py sajad_live.py --file recordings\\x.wav             # replay a recording through the same code
    py sajad_live.py --file recordings\\x.wav --learn silicone   # learn from an old recording
    py sajad_live.py --forget tap                        # delete one learnt material

Every run: keep the needle STILL for the first 1.5 s (the code measures the silence level).
While the needle is still the code says IDLE and keeps the last material (silence has no material).
"""

HERE = Path(__file__).resolve().parent
PROTO_FILE = HERE / "materials.json"
REC_DIR = HERE / "recordings"
FS = 16000


# ============================================================ settings (change here or with --set)
CFG = dict(
    win_ms=80.0,        # analysis window
    hop_ms=20.0,        # one decision every 20 ms
    hp_hz=80.0,         # high-pass: hand motion / DC
    mains_hz=50.0,      # notch 50/100/150 Hz
    noise_sec=1.5,      # first seconds of every run = silence -> gate
    gate_factor=3.0,    # gate = factor x silence level
    vote_n=5,           # look at the last 5 active windows (100 ms) ...
    vote_need=4,        # ... a material must win 4 of them to be accepted  (a tap lasts 1-3 windows)
    reject=3.5,         # distance above this = "unknown" (not like anything learnt)
    idle_ms=150.0,      # this long below the gate = IDLE
    ignore="tap,noise,hand",   # learnt classes that never change the current material
)


# ============================================================ front end: samples -> (t, rms, features)
class FrontEnd:
    def __init__(self, fs=FS):
        c = CFG
        self.fs = fs
        self.pre = StreamFilter(fs, hp_hz=c["hp_hz"], mains_hz=c["mains_hz"])
        self.fe = StreamFeaturizer(fs=fs, win_ms=c["win_ms"], hop_ms=c["hop_ms"], settle_ms=200.0)
        self.win = self.fe.win
        self.buf = np.zeros(0)
        self.pend = np.zeros(0)

    def feed(self, x):
        """any number of samples -> list of (t_end_s, window_rms, feature_vector)"""
        self.pend = np.concatenate([self.pend, np.asarray(x, float)])
        out, h = [], self.fe.hop
        while len(self.pend) >= h:
            blk, self.pend = self.pend[:h], self.pend[h:]
            blk = self.pre(blk)
            self.buf = np.concatenate([self.buf, blk])[-self.win:]
            for t_c, f in self.fe.push(blk):
                out.append((t_c + self.win / 2 / self.fs, float(self.buf.std()), np.asarray(f)))
        return out


def calibrate_gate(rms_list):
    r = np.array(rms_list)
    if len(r) < 5:
        return None
    return float(CFG["gate_factor"] * np.percentile(r, 95))


# ============================================================ materials (prototypes)
def load_protos():
    if PROTO_FILE.exists():
        return json.loads(PROTO_FILE.read_text())
    return {}


def save_protos(p):
    PROTO_FILE.write_text(json.dumps(p, indent=1))


def _scale(protos):
    """common per-feature scale = pooled within-material std (so every feature counts equally)"""
    v = np.mean([np.array(p["var"]) for p in protos.values()], axis=0)
    return np.sqrt(v) + 1e-3


def distance(x, p, sc):
    return float(np.sqrt(np.mean(((x - np.array(p["mean"])) / sc) ** 2)))


def report(protos):
    names = list(protos)
    if len(names) < 2:
        print("learn at least 2 materials first"); return
    sc = _scale(protos)
    print("\nhow far apart the learnt materials are (bigger = easier; < 2 = hard to tell apart):\n")
    print(" " * 12 + "".join(f"{n[:10]:>11}" for n in names))
    for a in names:
        row = ""
        for b in names:
            d = 0.0 if a == b else distance(np.array(protos[a]["mean"]), protos[b], sc)
            row += f"{d:11.2f}"
        print(f"{a[:11]:<12}{row}")
    print("\nwindows learnt:", ", ".join(f"{n}={protos[n]['n']}" for n in names))
    for a in names:
        for b in names:
            if a < b and distance(np.array(protos[a]["mean"]), protos[b], sc) < 2:
                print(f"[warn] {a} and {b} sound almost the same -> expect mix-ups between them")


# ============================================================ live decision
class Tracker:
    def __init__(self, protos, gate):
        self.protos, self.gate = protos, gate
        self.names = list(protos)
        self.M = np.array([protos[n]["mean"] for n in self.names])
        self.sc = _scale(protos)
        self.ignore = {s.strip() for s in CFG["ignore"].split(",") if s.strip()}
        self.cur, self.since = None, None
        self.votes, self.low, self.idle = [], 0, True
        self.idle_hops = max(1, int(round(CFG["idle_ms"] / CFG["hop_ms"])))

    def classify(self, f):
        d = np.sqrt(np.mean(((self.M - f) / self.sc) ** 2, axis=1))
        j = int(d.argmin())
        return (self.names[j] if d[j] <= CFG["reject"] else "unknown"), float(d[j])

    def step(self, t, rms, f):
        """-> list of event dicts (state changes only)"""
        ev = []
        if rms < self.gate:
            self.low += 1
            if self.low >= self.idle_hops and not self.idle:
                self.idle, self.votes = True, []
                ev.append(dict(t=t, type="idle", material=self.cur))
            return ev
        self.low = 0
        if self.idle:
            self.idle = False
            ev.append(dict(t=t, type="active", material=self.cur))
        lab, d = self.classify(f)
        self.votes = (self.votes + [lab])[-CFG["vote_n"]:]
        cand = max(set(self.votes), key=self.votes.count)
        if (self.votes.count(cand) >= CFG["vote_need"] and cand != self.cur
                and cand != "unknown" and cand not in self.ignore):
            prev, self.cur = self.cur, cand
            onset = t - (len(self.votes) - 1) * CFG["hop_ms"] / 1000
            self.since = onset
            ev.append(dict(t=t, type="switch", material=cand, prev=prev, onset=onset, dist=d))
        return ev


# ============================================================ audio sources
def esp_blocks(port, stop_after=None, board="auto"):
    q = queue.Queue(maxsize=5000)
    src, kind = open_board(q, port, board)
    CFG["_board"] = kind
    src.start()
    t0 = time.time()
    try:
        while True:
            if stop_after and time.time() - t0 > stop_after:
                break
            try:
                yield q.get(timeout=0.5), src
            except queue.Empty:
                if time.time() - t0 > 3 and src.n_samp == 0:
                    sys.exit("no signal from the board -> check the port / close Serial Monitor / press RST / run --check")
    finally:
        src.stop()


def file_blocks(path, stop_after=None):
    x, fs = read_wav(path)
    if fs != FS:
        sys.exit(f"{path}: sample rate {fs}, expected {FS}")
    hop = int(FS * CFG["hop_ms"] / 1000)
    n = len(x) if not stop_after else min(len(x), int(stop_after * FS))
    for i in range(0, n, hop):
        yield x[i:i + hop], None


class Recorder:
    def __init__(self, tag):
        REC_DIR.mkdir(exist_ok=True)
        self.prefix = REC_DIR / f"{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.wav = wave.open(str(self.prefix) + ".wav", "wb")
        self.wav.setnchannels(1); self.wav.setsampwidth(2); self.wav.setframerate(FS)
        self.peak = 0.0

    def write(self, x):
        self.peak = max(self.peak, float(np.abs(x).max()) if len(x) else 0.0)
        self.wav.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    def close(self):
        self.wav.close()


# ============================================================ modes
def run_learn(blocks, name, sec, rec):
    fe = FrontEnd()
    noise_n = CFG["noise_sec"]
    print(f"learning '{name}': keep the needle STILL for {noise_n:g} s ...", flush=True)
    rms0, feats, gate, t_last_msg = [], [], None, 0
    for x, src in blocks:
        if rec: rec.write(x)
        for t, rms, f in fe.feed(x):
            if t < noise_n:
                rms0.append(rms); continue
            if gate is None:
                gate = calibrate_gate(rms0) or 1e-4
                print(f"silence level measured (gate {gate:.5f}). NOW move the needle in '{name}' for {sec:g} s ...", flush=True)
            if t > noise_n + sec:
                break
            if rms >= gate:
                feats.append(f)
            if t - t_last_msg >= 1.0:
                t_last_msg = t
                print(f"  {t - noise_n:4.1f}s  windows kept: {len(feats)}", flush=True)
        else:
            continue
        break
    if len(feats) < 20:
        sys.exit(f"only {len(feats)} windows above the silence level -> move the needle more / longer, then try again")
    X = np.array(feats)
    protos = load_protos()
    protos[name] = dict(mean=X.mean(0).tolist(), var=(X.var(0) + 1e-4).tolist(), n=len(X),
                        when=datetime.now().isoformat(timespec="seconds"))
    save_protos(protos)
    print(f"saved '{name}' ({len(X)} windows) -> {PROTO_FILE.name}.  learnt so far: {', '.join(protos)}")
    if rec and rec.peak >= 0.999:
        print(f"[warn] clipping during learning: {clip_hint(CFG.get('_board', 'i2s'))}, then learn again")
    report(protos)


def run_live(blocks, rec, quiet=False):
    protos = load_protos()
    names = [n for n in protos]
    if len(names) < 2:
        sys.exit("learn at least 2 materials first, e.g.  --learn air   and   --learn silicone")
    print(f"materials: {', '.join(names)}  | ignored: {CFG['ignore']}")
    print(f"keep the needle STILL for {CFG['noise_sec']:g} s ...", flush=True)
    fe = FrontEnd()
    rms0, tr, events, next_status = [], None, [], 1.0
    worst = 0.0
    try:
      for x, src in blocks:
          if rec: rec.write(x)
          t0 = time.perf_counter()
          for t, rms, f in fe.feed(x):
              if tr is None:
                  if t < CFG["noise_sec"]:
                      rms0.append(rms); continue
                  tr = Tracker(protos, calibrate_gate(rms0) or 1e-4)
                  print(f"gate {tr.gate:.5f} -- go.  (IDLE = needle still, last material kept)", flush=True)
              for e in tr.step(t, rms, f):
                  events.append(e)
                  if e["type"] == "switch":
                      print(f"[{t:7.2f}s] NOW IN: {e['material'].upper():<12} (from {e['prev'] or '-'}, "
                            f"started {e['onset']:.2f}s, dist {e['dist']:.2f})", flush=True)
                  elif not quiet:
                      print(f"[{t:7.2f}s] {'IDLE' if e['type']=='idle' else 'moving'}   (material: {e['material'] or '-'})", flush=True)
              if not quiet and t >= next_status:
                  next_status += 1.0
                  db = 20 * np.log10(max(rms, 1e-9))
                  lab = tr.classify(f)[0] if rms >= tr.gate else "silence"
                  print(f"   {t:6.2f}s  now: {tr.cur or '-':<10} | this window sounds like: {lab:<10} | level {db:6.1f} dB", flush=True)
          worst = max(worst, (time.perf_counter() - t0) * 1e3)
    except KeyboardInterrupt:
        print("\nstopped.")
    print(f"\nmaterial changes: {sum(e['type']=='switch' for e in events)}")
    for e in events:
        if e["type"] == "switch":
            print(f"  {e['onset']:7.2f}s  {e['prev'] or '-'} -> {e['material']}")
    print(f"worst processing per block: {worst:.2f} ms")
    return events


def materials_main():
    p = argparse.ArgumentParser(description="sajad v2 -- named-material tracker")
    p.add_argument("--port", help="auto (find the SuperMini) or e.g. COM9"); p.add_argument("--file")
    p.add_argument("--board", default="auto", choices=["auto", "usb", "i2s"], help="usb = SuperMini piezo, i2s = INMP441")
    p.add_argument("--check", action="store_true")
    p.add_argument("--learn", metavar="NAME")
    p.add_argument("--sec", type=float, default=10.0, help="learning time (s)")
    p.add_argument("--forget", metavar="NAME")
    p.add_argument("--report", action="store_true")
    p.add_argument("--duration", type=float, default=None, help="stop after S seconds")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = p.parse_args()

    for kv in a.set:
        k, v = kv.split("=", 1)
        if k not in CFG or k.startswith("_"): sys.exit(f"unknown setting {k}. choose from: {', '.join(c for c in CFG if not c.startswith('_'))}")
        CFG[k] = type(CFG[k])(v) if not isinstance(CFG[k], str) else v

    if a.report:
        report(load_protos()); return
    if a.forget:
        pr = load_protos(); pr.pop(a.forget, None); save_protos(pr)
        print("left:", ", ".join(pr) or "nothing"); return
    if a.check:
        check(a.port, board=a.board); return
    if not (a.port or a.file):
        sys.exit("give --port auto / --port COM9 (live) or --file recording.wav")

    stop = a.duration
    if a.learn and not stop:
        stop = CFG["noise_sec"] + a.sec + 1.0
    blocks = esp_blocks(a.port, stop, a.board) if a.port else file_blocks(a.file, stop)
    rec = Recorder(f"learn_{a.learn}" if a.learn else "live") if a.port else None
    try:
        if a.learn:
            run_learn(blocks, a.learn, a.sec, rec)
        else:
            run_live(blocks, rec)
    except KeyboardInterrupt:
        print("\nstopped.")
    finally:
        if rec:
            rec.close()
            print(f"saved: {rec.prefix}.wav  | peak {rec.peak:.3f}"
                  + (f"  [clipping! {clip_hint(CFG.get('_board', 'i2s'))}]" if rec.peak >= 0.999 else ""))


def _cli_sajad_live():
    materials_main()



# ==============================================================================================================
# ONE ENTRY POINT: py test_1_3.py <command> [options]
# ==============================================================================================================
def _replay(rest):
    """replay = live program with --simulate (fast).  A matching <name>_ref.wav is used automatically."""
    if not rest or rest[0].startswith("-"):
        sys.exit("usage: py test_1_3.py replay recordings\\X.wav [live options] [--save]")
    wav, opts = rest[0], rest[1:]
    args = ["--simulate", wav, "--speed", "0"]
    ref = Path(wav).with_name(Path(wav).stem + "_ref.wav")
    if ref.exists() and "--simulate-ref" not in opts:
        args += ["--simulate-ref", str(ref)]
    if "--save" in opts:
        opts.remove("--save")
    else:
        args.append("--no-files")                       # do not save a second copy of the same recording
    sys.argv = [sys.argv[0]] + args + opts
    live_main()


COMMANDS = {
    #  name        (what it does,                                             function,                         help text)
    "check":     ("5 s test of the board link, level, noise floor, hum",             lambda r: (sys.argv.__setitem__(slice(1, None), ["--check"] + r), live_main()), "LIVE_MIC"),
    "live":      ("live detection from the board (--port auto) or a mic",       lambda r: (sys.argv.__setitem__(slice(1, None), r), live_main()), "LIVE_MIC"),
    "replay":    ("play a saved recording through the same live logic",         _replay, "LIVE_MIC"),
    "score":     ("grade recordings against BOOT marks, compare settings",      lambda r: (sys.argv.__setitem__(slice(1, None), r), _cli_score()), "SCORE"),
    "materials": ("named-material tracker: --learn NAME / --report / live",     lambda r: (sys.argv.__setitem__(slice(1, None), r), materials_main()), "SAJAD_LIVE"),
    "basic":     ("original v1-style offline replay of a wav",                  lambda r: (sys.argv.__setitem__(slice(1, None), r), _cli_run_online()), "RUN_ONLINE"),
}


def _help(topic=None):
    if topic in COMMANDS:
        print(globals()["_DOC_" + COMMANDS[topic][2]])
        if topic in ("check", "live"):
            print(_DOC_USB_SOURCE)
        if topic in ("check", "live", "replay", "materials"):
            print("-" * 80, "\nall options:")
            sys.argv = [f"test_1_3.py {topic}", "--help"]
            try:
                live_main() if topic != "materials" else materials_main()
            except SystemExit:
                pass
        return
    print(_DOC_SAJAD_V3)
    print("commands:")
    for k, (what, _, _) in COMMANDS.items():
        print(f"    {k:<10} {what}")


_DOC_SAJAD_V3 = __doc__


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("help", "-h", "--help"):
        _help(sys.argv[2] if len(sys.argv) > 2 else None)
        return
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd not in COMMANDS:
        sys.exit(f"unknown command '{cmd}'.  Try:  py test_1_3.py help")
    sys.argv = [f"test_1_3.py {cmd}"]                   # so every --help shows the right name
    COMMANDS[cmd][1](rest)


if __name__ == "__main__":
    main()

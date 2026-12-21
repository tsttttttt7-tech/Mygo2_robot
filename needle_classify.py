#!/usr/bin/env python3
"""
needle_classify.py  -  ONLINE needle layer classifier for the ESP32-S3 SuperMini piezo board.   (sajad v3)

    piezo + amp -> SuperMini GPIO1 (needle_usb_v6.ino, 80 000 samples/s) -> USB -> this program
    -> 80 kHz to 16 kHz -> filters -> 80 ms windows every 20 ms -> 11 wavelet features
    -> online clustering (a new layer is found when the sound changes AND stays changed)
    -> vote smoothing + confirm -> "TISSUE 2 started at 3.41 s"

Nothing is trained beforehand: the first layer is learnt in the first ~0.5 s, every new one when it appears.

Install once:   pip install numpy scipy pyserial matplotlib
Close the Arduino Serial Monitor first: only one program can use the port.

Run:
    python needle_classify.py                     live, finds the SuperMini by itself (Ctrl+C to stop)
    python needle_classify.py --check             5 s test: link, rest voltage, noise floor, mains hum
    python needle_classify.py --port COM5         if it can't find the board (--ports lists them)
    python needle_classify.py --file recordings/live_X.wav      replay a saved session through the same code
    python needle_classify.py --no-panel          console only (no window)
    python needle_classify.py --view recordings/a.wav recordings/b.wav   saved sessions, one coloured row each

The PANEL (opens by default):
    NOW tile  : the current tissue in its colour (or IDLE / CALIBRATING / NO SIGNAL), since when
    STATUS    : time, signal level, gate, tissues found, events, marks, lost / clipped samples
    EVENTS    : the last tissue changes, taps / punctures, idle / active
    LIVE      : the last 20 s of the signal, background coloured by tissue (white = IDLE)
    SESSION   : everything since the start; after STOP it shows the final cleaned segments (saved as PNG)
    keys      : SPACE = mark a layer crossing (like the BOOT button), Q or the STOP button = stop
    python needle_classify.py --help              every option

Every run: keep the needle STILL, touching nothing, for the first 1.5 s (the noise floor is measured there).
Press BOOT on the SuperMini when the needle crosses into a new layer -> MARK (saved in _marks.csv).

Saves recordings/live_<date>_<time>.wav (16 kHz) + _events.csv + _segments.csv + _marks.csv + _info.json
"""
import argparse, csv, json, queue, socket, struct, sys, threading, time, wave
import numpy as np
from datetime import datetime
from numpy.lib.stride_tricks import sliding_window_view
from pathlib import Path
from scipy.signal import butter, firwin, lfilter, sosfilt, welch

FS = 16000                    # the detector works at 16 kHz (the board's 80 kHz is converted)

# =====================  SETTINGS  (the command line can override most of them)  ==========================
SETTINGS = dict(
    sensor_floor_db=-58.0,  # noise of YOUR board in dBFS, needle still.  `--check` measures it: put its number here
    quiet_sec=1.5,          # first seconds of every run: needle STILL, touching nothing -> measures the noise floor
    gate_margin_db=4.0,     # quieter than floor + this = IDLE (needle not moving), not classified
    impulse_db=15.0,        # a 20 ms block this many dB above the last second = tap / puncture pop (never a tissue)
    confirm_ms=300.0,       # a new tissue must hold this long after it was detected before it is announced
    k_ref=2.0,              # novelty sensitivity: higher = needs a bigger change to be a new tissue
    cusum_h=4.0,            # evidence needed for a new tissue
    shape=False,            # True = loudness-free features (pushing harder does not look like a new tissue)
    hp_hz=None,             # extra high-pass in Hz (hand motion), e.g. 20.  None = off (features already use 75 Hz)
    mains_hz=50.0,          # notch 50 Hz + 2 harmonics (mains hum).  None = off, 60 in the Americas
    despike=False,          # True = remove 1-3 sample electrical pulses
    min_dur=0.2,            # shortest segment kept in the final cleaned list, s
)
# =========================================================================================================


# ==============================================================================================================
# WAVELETS (NumPy only, no FFT): Daubechies filters, one DWT step, wavelet-packet leaves
# ==============================================================================================================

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

def _dwt_step(x, f):
    """x: (..., L) -> (..., (L-n)//2+1) valid-mode filter + decimate by 2."""
    n = len(f)
    win = sliding_window_view(x, n, axis=-1)[..., ::2, :]
    return win @ f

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


# ==============================================================================================================
# FEATURES: causal high-pass -> sliding window -> 11 wavelet features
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
# CLUSTERING: NoveltyKMeans V2 (cold start, k found online, gate, pruning, revive)
# ==============================================================================================================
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

# ==============================================================================================================
# PIPELINE: filters, gate, impulse filter, clustering, vote smoother, segments
# ==============================================================================================================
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
    def __init__(self, fs=16000, win_ms=80.0, hop_ms=20.0, smoother=(6, 0.67),
                 ema=0.5, settle_ms=200.0, gate_rms=None,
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
        kw.setdefault("birth_min", int(np.ceil(win_ms / hop_ms)))   # boundary-mixture windows can't birth a cluster
        self.cl = NoveltyKMeansV2(**kw)
        self.sm = VoteSmoother(*smoother)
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
        self._imp_peak_out = None
        if nosig:
            verdict = "nosignal"; self.n_nosignal += 1
        elif verdict == "run" and self._impulse(lvl):
            verdict = "impulse"; self._imp_peak_out = self._imp_peak
        evs = []
        for t_c, f in self.fe.push(blk):                          # features always run: HPF / window stay continuous
            if self.feat_idx is not None:
                f = np.asarray(f)[self.feat_idx]
            if verdict != "run":
                if verdict in ("idle", "nosignal"):               # declared idle: tell the clusterer, restart EMA later
                    self._was_active = False
                    lab = self.cl.update(self._fmap(f), active=False)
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
            z = self._fmap(f)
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
        q = StreamFilter(self.fs, **self._fkw)(np.asarray(quiet, float))   # same pre-filter (mains notch) as the gate
        y = sosfilt(butter(2, 75.0, "highpass", fs=self.fs, output="sos"), q)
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
# ANNOUNCE: honest confirm, events, idle / active
# ==============================================================================================================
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
# USB SOURCE: ESP32-S3 SuperMini + piezo on GPIO1 (needle_usb_v6.ino)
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
USB_OUT_FS = FS
PIEZO_SENSOR_FLOOR = -58.0             # dBFS: typical 16 kHz noise of the S3 ADC + amp.  `check` measures YOURS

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



def find_port(port=None):
    try:
        from serial.tools import list_ports
    except ImportError:
        sys.exit("pyserial is not installed:  pip install pyserial")
    if port:
        return port
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == USB_VID:
            return p.device
    names = ", ".join(p.device for p in ports) or "none"
    sys.exit(f"SuperMini not found (ports: {names}). Plug it in, or give --port COM5 / --port /dev/ttyACM0")


def open_board(q, port=None):
    port = find_port(port)
    try:
        src = USBSource(q, port)
    except ImportError as e:
        sys.exit(str(e))
    except Exception as e:
        sys.exit(f"cannot open {port}: {e}\n  -> close the Arduino Serial Monitor, check the cable / port")
    print(f"board: SuperMini piezo on {port} (80 kHz -> {FS} Hz)")
    return src


def check(port=None, sec=5.0):
    """5 s link + sensor test: frames/s, lost frames, rest voltage, level, noise floor, mains hum."""
    q = queue.Queue(maxsize=10000)
    src = open_board(q, port)
    print(f"listening for {sec:g} s - keep the needle STILL for the first 2 s, then tap the setup and press BOOT ...")
    src.start(); t0 = time.time(); blocks = []
    while time.time() - t0 < sec:
        try: blocks.append(q.get(timeout=0.5))
        except queue.Empty: pass
    src.stop()
    if not blocks:
        seen = src.seen_text
        if "ADC ERROR" in seen:
            print("the board says its ADC failed (see the 'board says' line above)")
        elif "needle_usb" in seen:
            print("the board is running but sends no samples -> press RST on the board")
        elif "ESP-ROM" in seen:
            print("the board restarts but the sketch prints nothing -> Arduino IDE: Tools > USB CDC On Boot > Enabled,"
                  " board ESP32S3 Dev Module, upload needle_usb_v6.ino again")
        else:
            print("no frames at all -> firmware not uploaded, Serial Monitor still open, or wrong port (press RST)")
        print("RESULT: NOT OK"); return
    x = np.concatenate(blocks)
    print(f"frames/s = {src.frames/sec:.1f} (expect 200) | lost = {src.overflows} | bad = {src.bad}"
          f" | ADC overflows on the board = {src.adc_ovf}")
    if src.rest is not None:
        mv = src.code_to_mv(src.rest)
        print(f"rest level at GPIO1 = {mv:.0f} mV (code {src.rest:.0f})  -> best near ~1500 mV, the middle of the range"
              + ("" if 600 < mv < 2400 else "   <- far from the middle: big swings will clip"))
    print("ADC calibration: " + ("received" if src.cal is not None else "not received (mV are a rough estimate)"))
    print("BOOT marks: " + (f"{len(src.marks)} presses seen" if src.marks else "none (press BOOT; needs needle_usb_v6.ino)"))
    print(f"signal peak = {np.abs(x).max():.4f} | RMS = {np.sqrt(np.mean(x ** 2)):.5f}  (1.0 = half the ADC range)")
    y = sosfilt(butter(2, 75.0, "highpass", fs=FS, output="sos"), x)[int(0.3 * FS):int(2.0 * FS)]
    w, h = int(0.08 * FS), int(0.02 * FS)
    r = np.array([y[i:i + w].std() for i in range(0, len(y) - w + 1, h)])
    r = r[r > 1e-7]
    if len(r) >= 5:
        fl = float(np.median(20 * np.log10(r)))
        print(f"noise floor (needle still) = {fl:.1f} dBFS  -> put  SENSOR_FLOOR = {fl:.0f}  in the SETTINGS block"
              f" (now {SETTINGS['sensor_floor_db']:g})")
    hum = estimate_hum(x, FS)
    print(f"mains hum: {hum:.2f} Hz (the 50 Hz notch removes it)" if hum else "mains hum: none found")
    ok = np.abs(x).max() > 1e-4 and src.overflows == 0
    print("RESULT:", "OK - sensor and link work" if ok else "NOT OK - signal is flat or frames are lost (check wiring)")
    if src.clip:
        print(f"[warn] {src.clip} samples hit the ADC limits: lower the amplifier gain")


# ==============================================================================================================
# REPLAY: play a saved 16 kHz session through exactly the same live path
# ==============================================================================================================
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



class FileSource:
    """Plays a WAV into the queue like the board would.  speed 1 = real time, 0 = as fast as possible."""
    def __init__(self, q, path, hop, speed=0.0):
        self.x, self.fs = read_wav(path)
        if self.fs != FS:
            sys.exit(f"{path}: {self.fs} samples/s, expected {FS} (replay the .wav this program saved)")
        self.q, self.hop, self.speed, self.dropped, self.overflows = q, hop, speed, 0, 0
        self.marks, self.peak, self.clip = [], 0.0, 0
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
            self.q.put(self.x[i:i + self.hop])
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



# ==============================================================================================================
# PANEL: the online classification screen
#   top    : big tile with the CURRENT tissue | live numbers | last events
#   middle : last 20 s of the signal, coloured by tissue (white = IDLE, triangle = tap / puncture, dashed = mark)
#   bottom : the whole session so far (when you stop: the final cleaned segments)
# ==============================================================================================================
COLORS = ["#7fc97f", "#fdb462", "#80b1d3", "#fb8072", "#bc80bd", "#ffed6f", "#8dd3c7", "#bebada"]   # tissue 1, 2, 3 ...


def tissue_color(n):
    return COLORS[(n - 1) % len(COLORS)]


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("matplotlib is not installed:  pip install matplotlib   (or run with --no-panel)")
    return plt


class Track:
    """What the screen needs: a 20 ms min/max envelope of the signal, the tissue of every hop (0 = none / idle),
    event times (tap / puncture) and mark times (BOOT button / SPACE key)."""
    def __init__(self, fs=FS, hop=320):
        self.fs, self.hop = fs, hop
        self.pend, self.lo, self.hi = np.zeros(0), [], []
        self.t, self.lab, self.gate, self.events, self.marks = [], [], [], [], []

    def end(self):
        return len(self.lo) * self.hop / self.fs

    def add_signal(self, x):
        self.pend = np.concatenate([self.pend, np.asarray(x, float)])
        k = len(self.pend) // self.hop
        if k:
            b = self.pend[:k * self.hop].reshape(k, self.hop)
            self.lo += b.min(1).tolist(); self.hi += b.max(1).tolist()
            self.pend = self.pend[k * self.hop:]

    def add_event(self, e, cur):
        """one pipeline event per hop.  cur = the ANNOUNCED tissue (display number) -> colours match the NOW tile"""
        g = e.get("gate", "run")
        self.t.append(e["t"]); self.gate.append(g)
        self.lab.append(0 if not cur or g in ("idle", "nosignal") else cur)

    def recolor(self, since, cur):
        """a new tissue was announced: paint it back to where it really started (not idle hops)"""
        h = self.hop / self.fs / 2
        i = len(self.lab) - 1
        while i >= 0 and self.t[i] + h > since:
            if self.gate[i] not in ("idle", "nosignal"):
                self.lab[i] = cur
            i -= 1

    def finalize(self, segs):
        """final colours = the cleaned segments (exactly what _segments.csv says); idle hops stay white.
        segs: [(tissue display number, start_s, end_s, dur_s)]"""
        t, g = np.array(self.t), np.array(self.gate)
        lab = np.zeros(len(t), int)
        for l, s0, s1, d in segs:
            lab[(t >= s0) & (t < s1)] = l
        lab[(g == "idle") | (g == "nosignal")] = 0
        self.lab = lab.tolist()


def draw_track(ax, tr, title, x0=0.0, x1=None, legend=True):
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.clear()
    lo, hi = np.array(tr.lo), np.array(tr.hi)
    te = (np.arange(len(lo)) + 0.5) * tr.hop / tr.fs
    x1 = x1 if x1 is not None else max(tr.end(), 1.0)
    sel = te >= x0
    te, lo, hi = te[sel], lo[sel], hi[sel]
    k = max(1, len(lo) // 3000)                                         # at most ~3000 columns: fast to draw
    if k > 1:
        m = len(lo) // k * k
        te, lo, hi = te[:m].reshape(-1, k).mean(1), lo[:m].reshape(-1, k).min(1), hi[:m].reshape(-1, k).max(1)
    if len(te):
        ax.plot(np.repeat(te, 2), np.column_stack([lo, hi]).ravel(), color="#555555", lw=0.5, zorder=2)
        lim = max(1e-4, float(np.percentile(np.maximum(-lo, hi), 99.9))) * 1.15
        ax.set_ylim(-lim, lim)
    lab, tt, h = np.array(tr.lab, int), np.array(tr.t[:len(tr.lab)]), tr.hop / tr.fs / 2
    spans = {}
    if len(lab):
        edges = np.flatnonzero(np.diff(lab)) + 1
        for s0, s1 in zip(np.r_[0, edges], np.r_[edges, len(lab)]):
            if lab[s0] > 0 and tt[s1 - 1] + h >= x0:
                spans.setdefault(int(lab[s0]), []).append((tt[s0] - h, tt[s1 - 1] - tt[s0] + 2 * h))
    xt = ax.get_xaxis_transform()
    for L, xr in spans.items():
        ax.broken_barh(xr, (0, 1), facecolors=tissue_color(L), alpha=0.85, zorder=1, transform=xt)
    ev = [t for t in tr.events if t >= x0]
    if ev:
        ax.plot(ev, [0.95] * len(ev), "v", color="black", ms=5, zorder=3, transform=xt)
    mk = [t for t in tr.marks if t >= x0]
    if mk:
        ax.vlines(mk, 0, 1, colors="black", linestyles="--", lw=1.2, zorder=3, transform=xt)
    ax.set_xlim(x0, max(x1, x0 + 1.0))
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_yticks([])
    if legend:
        handles = [Patch(color=tissue_color(L), label=f"tissue {L}") for L in sorted(spans)]
        if ev:
            handles.append(Line2D([], [], marker="v", ls="", color="black", label="event (tap / puncture)"))
        if mk:
            handles.append(Line2D([], [], ls="--", color="black", label="mark"))
        if handles:
            ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.85, ncol=min(len(handles), 6))


class Panel:
    def __init__(self, title, window_s=20.0):
        self.plt = plt = _pyplot()
        from matplotlib.widgets import Button
        plt.ion()
        self.fig = fig = plt.figure(figsize=(13, 7.5))
        try:
            fig.canvas.manager.set_window_title(f"needle - online classification - {title}")
        except Exception:
            pass
        gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 2.4, 1.1], width_ratios=[1.1, 1.0, 1.6],
                              hspace=0.42, wspace=0.06, left=0.03, right=0.985, top=0.95, bottom=0.08)
        self.ax_now, self.ax_info, self.ax_log = (fig.add_subplot(gs[0, i]) for i in range(3))
        self.ax_live, self.ax_all = fig.add_subplot(gs[1, :]), fig.add_subplot(gs[2, :])
        self.title, self.w = title, window_s
        self.stop_req, self.mark_req, self.t_fast, self.t_slow = False, 0, 0.0, 0.0
        bax = fig.add_axes([0.905, 0.008, 0.08, 0.042])
        self.btn = Button(bax, "STOP", color="#f4c7c3", hovercolor="#ea9a93")
        self.btn.on_clicked(lambda e: self._stop())
        fig.canvas.mpl_connect("key_press_event", self._key)
        fig.canvas.mpl_connect("close_event", lambda e: self._stop())
        fig.text(0.03, 0.018, "SPACE = mark a layer crossing      Q or STOP = stop", fontsize=9, color="#555")
        plt.show(block=False)

    def _stop(self):
        self.stop_req = True

    def _key(self, e):
        if e.key in ("q", "escape"):
            self.stop_req = True
        elif e.key == " ":
            self.mark_req += 1

    def alive(self):
        return self.plt.fignum_exists(self.fig.number)

    def poll(self):
        """keep the window responsive (buttons, keys) between redraws"""
        if self.alive():
            self.fig.canvas.flush_events()

    @staticmethod
    def _box(ax, title=None, color="white"):
        ax.clear(); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor(color)
        if title:
            ax.set_title(title, fontsize=9, loc="left")

    def _tile(self, st):
        ph, cur, t = st["phase"], st["cur"], st["t"]
        if ph == "cal":
            big, sub, col = "CALIBRATING", f"keep the needle STILL, touching nothing ({st['cal_left']:.1f} s)", "#fff3b0"
        elif ph == "stopped":
            big, sub, col = "STOPPED", f"{st['n_seg']} segments, {st['tissues']} tissues found", "#eeeeee"
        elif st["nosignal"]:
            big, sub, col = "NO SIGNAL", "check the amp wires (3V3, GND, OUT -> GPIO1)", "#d9d9d9"
        elif st["idle"]:
            big, sub, col = "IDLE", "needle still / in air" + (f"  (last: tissue {cur})" if cur else ""), "white"
        elif not cur:
            big, sub, col = "WARMING UP", "learning the first tissue ...", "#eeeeee"
        else:
            big, sub, col = f"TISSUE {cur}", f"since {st['since']:.2f} s   ({t - st['since']:.1f} s)", tissue_color(cur)
        ax = self.ax_now
        self._box(ax, "NOW", col)
        ax.text(0.5, 0.58, big, ha="center", va="center", fontsize=28, fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.17, sub, ha="center", va="center", fontsize=9.5, color="#222", transform=ax.transAxes)

    def _info(self, st):
        lv = st["level_db"]
        bar = "#" * int(np.clip((lv + 80) / 4, 0, 20))
        lines = [f"time      {st['t']:8.1f} s",
                 f"level     {lv:8.1f} dBFS  {bar}",
                 "gate      " + (f"{st['gate_db']:8.1f} dBFS  (floor {st['floor_db']:.1f})" if st["gate_db"] is not None else "     off / not yet"),
                 f"tissues   {st['tissues']:8d}",
                 f"events    {st['events']:8d}     marks {st['marks']}",
                 f"lost {st['lost']}   dropped {st['dropped']}   clip {st['clip']}" + ("  <- lower the gain!" if st["clip"] else ""),
                 f"lag       {st['lag'] * 1e3:8.0f} ms"]
        self._box(self.ax_info, "STATUS")
        self.ax_info.text(0.03, 0.92, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=8.5,
                          transform=self.ax_info.transAxes)

    def _log(self, st):
        self._box(self.ax_log, "EVENTS")
        self.ax_log.text(0.02, 0.93, "\n".join(list(st["log"])[-7:]) or "-", va="top", ha="left", family="monospace",
                         fontsize=7.5, transform=self.ax_log.transAxes)

    def update(self, tr, st, force=False):
        now = time.monotonic()
        if not self.alive() or (not force and now - self.t_fast < 0.25):     # ~4 redraws per second
            return
        self.t_fast = now
        self._tile(st); self._info(st); self._log(st)
        end = tr.end()
        x0 = max(0.0, end - self.w)
        draw_track(self.ax_live, tr, f"LIVE  -  last {self.w:g} s", x0, x0 + self.w)
        if force or now - self.t_slow > 1.0:                                   # whole session: once a second
            self.t_slow = now
            draw_track(self.ax_all, tr, f"WHOLE SESSION  -  {self.title}", 0.0, max(end, 1.0), legend=False)
            self.ax_all.set_xlabel("time (s)", fontsize=8)
        self.fig.canvas.draw_idle(); self.fig.canvas.flush_events()

    def final(self, tr, st, png):
        """after stop: both plots show the cleaned segments; picture saved; window stays until you close it"""
        self.w = max(tr.end(), 1.0)
        st["phase"] = "stopped"
        self.t_fast = 0.0
        self.update(tr, st, force=True)
        self.ax_live.set_title("RESULT  -  cleaned segments (same as _segments.csv)", fontsize=9, loc="left")
        if png:
            self.fig.savefig(png, dpi=120)
            print(f"saved picture: {png}")
        if self.alive():
            print("close the window to finish.")
            self.plt.ioff(); self.plt.show()


def view_files(paths, a):
    """--view: classify saved sessions (same code, as fast as possible) and stack them, one panel each"""
    plt = _pyplot()
    fig, axs = plt.subplots(len(paths), 1, figsize=(13, 2.6 * len(paths)), squeeze=False)
    for ax, path in zip(axs[:, 0], paths):
        x, fs = read_wav(path)
        if fs != FS:
            sys.exit(f"{path}: {fs} samples/s, expected {FS} (use the .wav this program saved)")
        clf, an = make_pipeline(a)
        tr = Track(FS, clf.fe.hop)
        mk = Path(path).with_name(Path(path).stem + "_marks.csv")
        if mk.exists():
            with open(mk) as fh:
                tr.marks = [float(r["t_s"]) for r in csv.DictReader(fh)]
        if not a.no_gate:
            calibrate(clf, x[:int(SETTINGS["quiet_sec"] * FS)], floor_for(path, a))
        for i in range(0, len(x) - clf.fe.hop + 1, clf.fe.hop):
            blk = x[i:i + clf.fe.hop]
            tr.add_signal(blk)
            for e in clf.process(blk):
                tr.add_event(e, 0)
                tr.events += [m["t"] for m in an.step(e) if m["type"] == "impulse"]
        name = Namer()
        segs = [(name(l), s0, s1, d) for l, s0, s1, d in clean_segments(clf.segments(), SETTINGS["min_dur"])]
        tr.finalize(segs)
        draw_track(ax, tr, f"{Path(path).name}   ({len(segs)} segments, {len(name.m)} tissues)")
        print(f"{Path(path).name}: " + ", ".join(f"T{l} {s0:.2f}-{s1:.2f}s" for l, s0, s1, d in segs))
    axs[-1, 0].set_xlabel("time (s)")
    fig.tight_layout()
    png = Path(paths[0]).with_name(Path(paths[0]).stem + "_classes.png") if len(paths) == 1 else Path("classes_view.png")
    fig.savefig(png, dpi=130)
    print(f"saved picture: {png}")
    plt.show()


# ==============================================================================================================
# MAIN: online classification (panel + console + files)
# ==============================================================================================================
def parse():
    S = SETTINGS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=None, help="board port, e.g. COM5 or /dev/ttyACM0 (default: find the SuperMini)")
    p.add_argument("--ports", action="store_true", help="list serial ports and exit")
    p.add_argument("--check", action="store_true", help="5 s link / sensor test, then exit")
    p.add_argument("--file", default=None, help="replay a saved .wav through the same code instead of the board")
    p.add_argument("--speed", type=float, default=None,
                   help="replay: 1 = real time (default with the panel), 0 = as fast as possible (default without)")
    p.add_argument("--view", nargs="+", metavar="WAV", help="show saved sessions as coloured panels, then exit")
    p.add_argument("--no-panel", action="store_true", help="console only, no window")
    p.add_argument("--panel-sec", type=float, default=20.0, help="the LIVE plot shows the last S seconds")
    p.add_argument("--duration", type=float, default=None, help="stop by itself after S seconds")
    p.add_argument("--out", default=None, help="file prefix (default recordings/live_YYYYmmdd_HHMMSS)")
    p.add_argument("--no-files", action="store_true", help="do not save anything")
    p.add_argument("--udp", default=None, help="also send every event as a JSON line to IP:PORT, e.g. 127.0.0.1:9000")
    p.add_argument("--status", type=float, default=None,
                   help="console status line every S seconds (default: 1 without the panel, off with it)")
    p.add_argument("--show-transients", action="store_true", help="also print short changes that were not confirmed")
    p.add_argument("--confirm-ms", type=float, default=S["confirm_ms"])
    p.add_argument("--sensor-floor", type=float, default=None, help=f"dBFS (default {S['sensor_floor_db']:g}, see --check)")
    p.add_argument("--no-gate", action="store_true", help="classify the silence too (no IDLE)")
    p.add_argument("--impulse-db", type=float, default=S["impulse_db"], help="0 = off")
    p.add_argument("--k-ref", type=float, default=S["k_ref"])
    p.add_argument("--cusum-h", type=float, default=S["cusum_h"])
    p.add_argument("--shape", action="store_true", default=S["shape"], help="loudness-free features")
    p.add_argument("--mains", type=float, default=S["mains_hz"], help="mains notch Hz (0 = off)")
    return p.parse_args()


class Namer:
    """internal cluster id -> tissue number 1, 2, 3 ... in the order the tissues appear (no gaps)"""
    def __init__(self):
        self.m = {}

    def __call__(self, cid):
        if cid not in self.m:
            self.m[cid] = len(self.m) + 1
        return self.m[cid]


def make_pipeline(a):
    S = SETTINGS
    clf = OnlineTissueClassifier(fs=FS, win_ms=80.0, hop_ms=20.0, feat_mode="shape" if a.shape else "raw",
                                 impulse_db=a.impulse_db or None, revive=True, k_ref=a.k_ref, h=a.cusum_h,
                                 hp_hz=S["hp_hz"], mains_hz=a.mains or None, despike=S["despike"])
    return clf, Announcer(confirm_ms=a.confirm_ms, win_ms=80.0)


def floor_for(path, a):
    """sensor floor: --sensor-floor, else the one saved with the recording, else SETTINGS"""
    if a.sensor_floor is not None:
        return a.sensor_floor
    if path:
        f = Path(path).with_name(Path(path).stem + "_info.json")
        try:
            v = json.load(open(f)).get("sensor_floor_db") if f.exists() else None
            if v is not None:
                return v
        except (OSError, ValueError):
            pass
    return SETTINGS["sensor_floor_db"]


def calibrate(clf, quiet, floor):
    """gate from the quiet start -> (floor_db, gate_db, used_sensor_floor) or None when there was no signal"""
    try:
        return clf.calibrate_floor(quiet, sensor_floor_db=floor, margin_db=SETTINGS["gate_margin_db"])
    except ValueError:
        clf.set_floor(floor, SETTINGS["gate_margin_db"])
        return None


def main():
    import collections
    a = parse()
    S = SETTINGS
    if a.ports:
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(f"{p.device:20s} {p.description}" + ("   <- SuperMini" if p.vid == USB_VID else ""))
        return
    if a.check:
        check(a.port); return
    if a.view:
        view_files(a.view, a); return

    use_panel = not a.no_panel
    if a.status is None:
        a.status = 0.0 if use_panel else 1.0
    if a.speed is None:
        a.speed = 1.0 if use_panel else 0.0
    floor = floor_for(a.file, a)
    clf, an = make_pipeline(a)
    print(f"settings: gate {'OFF' if a.no_gate else 'ON'} | impulse filter {a.impulse_db or 'OFF'} dB | confirm {a.confirm_ms:g} ms"
          f" | k_ref {a.k_ref:g}, h {a.cusum_h:g} | features {'shape' if a.shape else 'raw'} | mains notch {a.mains or 'off'}")

    q = queue.Queue(maxsize=2000)                                      # ~10 s of frames
    src = FileSource(q, a.file, clf.fe.hop, a.speed) if a.file else open_board(q, a.port)
    save = not a.no_files and not a.file                                # a replay does not save a second copy
    if a.out:
        prefix = a.out
    else:
        Path("recordings").mkdir(exist_ok=True)
        prefix = str(Path("recordings") / datetime.now().strftime("live_%Y%m%d_%H%M%S"))
    out = Out(prefix, a.udp, files=save)
    wav = None
    if save:
        wav = wave.open(f"{prefix}.wav", "wb"); wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(FS)

    tr = Track(FS, clf.fe.hop)
    name = Namer()
    key_marks = []                                                      # SPACE presses in the panel
    st = dict(phase="run" if a.no_gate else "cal", cur=None, since=0.0, idle=False, nosignal=False, t=0.0,
              level_db=-120.0, floor_db=None, gate_db=None, tissues=0, events=0, marks=0, lost=0, dropped=0,
              clip=0, lag=0.0, cal_left=S["quiet_sec"], n_seg=0, log=collections.deque(maxlen=50),
              n=0, worst=0.0, transients=0, measured=None)
    lvl = np.zeros(25)                                                  # 0.5 s of block RMS for the level meter
    title = Path(a.file).name if a.file else Path(prefix).name
    panel = Panel(title, a.panel_sec) if use_panel else None
    wall0 = time.monotonic()

    def say(m, text):
        out.send(m, text)
        st["log"].append(text)

    def handle(blk):
        if wav is not None:
            wav.writeframes((np.clip(blk, -1, 1) * 32767).astype("<i2").tobytes())
        t0 = time.perf_counter()
        evs = clf.process(blk)
        st["worst"] = max(st["worst"], (time.perf_counter() - t0) * 1e3)
        st["n"] += len(blk)
        lvl[:-1] = lvl[1:]; lvl[-1] = float(np.sqrt(np.mean(blk ** 2)))
        tr.add_signal(blk)
        for e in evs:
            st["nosignal"] = e.get("gate") == "nosignal"
            iso = datetime.now().isoformat(timespec="milliseconds")
            for m in an.step(e):
                tt, typ = m["t"], m["type"]
                m["wall"] = iso
                m.setdefault("avail", tt)
                if typ == "switch":
                    m["tissue"] = name(m["tissue"] - 1)                     # 1, 2, 3 ... in order of appearance
                    st["cur"], st["since"] = m["tissue"], m["since"]
                    tr.recolor(m["since"], m["tissue"])
                    extra = "  [after a puncture/transient]" if m["punct"] else ""
                    word = "START: TISSUE" if m["first"] else "TISSUE"
                    say(m, f"[{tt:7.2f}s] {word} {m['tissue']}   (started {m['since']:.2f}s, decided at {m['avail']:.2f}s){extra}")
                elif typ == "impulse":
                    tr.events.append(tt)
                    db = m.get("db")
                    say(m, f"[{tt:7.2f}s] ! EVENT {'+%.0f dB ' % db if db else ''}(puncture or tap)")
                elif typ == "idle":
                    st["idle"] = True
                    say(m, f"[{tt:7.2f}s] IDLE   (needle still / in air)")
                elif typ == "active":
                    st["idle"] = False
                    say(m, f"[{tt:7.2f}s] ACTIVE (needle vibration again)")
                elif typ == "nosignal":
                    say(m, f"[{tt:7.2f}s] NO SIGNAL: sensor is flat -> check the amp (3V3, GND, OUT -> GPIO1) and the piezo")
                elif typ == "signal":
                    say(m, f"[{tt:7.2f}s] signal is back")
            tr.add_event(e, st["cur"])
            if a.show_transients and an.n_transients != st["transients"]:
                print(f"[{e['t']:7.2f}s] (short change not confirmed, ignored)", flush=True)
            st["transients"] = an.n_transients

    def finish_calibration(buf):
        quiet = np.concatenate(buf) if buf else np.zeros(0)
        res = calibrate(clf, quiet, floor)
        if res is None:
            st["gate_db"] = floor + S["gate_margin_db"]; st["floor_db"] = floor
            st["log"].append("[!] NO SIGNAL during calibration -> check the sensor wires")
            print("[!] NO SIGNAL during calibration -> check the sensor wires. Gate set from the sensor floor.")
        else:
            fl, gdb, used = res
            st["measured"], st["floor_db"], st["gate_db"] = clf.measured_floor_db, fl, gdb
            if used:
                msg = (f"[!] the start was NOT quiet ({clf.measured_floor_db:.0f} dBFS, "
                       f"{clf.measured_floor_db - floor:.0f} dB above the sensor floor) -> using {floor:g} dBFS")
                print(msg); st["log"].append(msg)
            print(f"gate ON: floor {fl:.1f} dBFS -> below {gdb:.1f} dBFS = IDLE (not classified)", flush=True)
            st["log"].append(f"gate ON: floor {fl:.1f} dBFS, IDLE below {gdb:.1f} dBFS")
        st["phase"], st["n"] = "run", 0                                # handle() counts these samples again
        for b in buf:
            handle(b)                                                   # these blocks are part of the session

    def refresh():
        st["t"] = st["n"] / FS
        st["lag"] = max(0.0, time.monotonic() - wall0 - st["t"]) if not a.file else 0.0
        st["level_db"] = 20 * np.log10(max(float(np.sqrt(np.mean(lvl ** 2))), 1e-9))
        st["tissues"], st["events"], st["marks"] = len(name.m), an.n_impulses, len(tr.marks)
        st["lost"], st["dropped"], st["clip"] = src.overflows, src.dropped, src.clip
        tr.marks = sorted(list(src.marks) + key_marks)

    def status_line():
        now = ("CALIBRATING" if st["phase"] == "cal" else "IDLE" if st["idle"] else
               f"tissue {st['cur']}" if st["cur"] else "warming up")
        print(f"[{st['t']:7.2f}s] now: {now} | level {st['level_db']:6.1f} dBFS | lag {st['lag']*1e3:5.0f} ms"
              f" | worst hop {st['worst']:.2f} ms | lost {st['lost']} | dropped {st['dropped']} | clip {st['clip']}"
              f" | events {st['events']}", flush=True)
        st["worst"] = 0.0

    src.start()
    print("running ... " + ("(Q / STOP button / Ctrl+C to stop)" if panel else "(Ctrl+C to stop)"))
    if st["phase"] == "cal":
        print(f"measuring the noise floor: keep the needle STILL and touching nothing for {S['quiet_sec']:g} s ...", flush=True)
    cal_buf, need, eof = [], int(S["quiet_sec"] * FS), False
    next_status = time.monotonic() + (a.status or 0)
    try:
        while not eof:
            t_end = time.monotonic() + 0.05                             # work on the stream ~50 ms, then the screen
            while time.monotonic() < t_end:
                try:
                    blk = q.get(timeout=0.02 if panel else 0.5)
                except queue.Empty:
                    break
                if blk is None:
                    eof = True; break
                if st["phase"] == "cal":
                    cal_buf.append(blk)
                    got = sum(len(b) for b in cal_buf)
                    st["cal_left"], st["n"] = max(0.0, (need - got) / FS), got
                    if got >= need:
                        finish_calibration(cal_buf); cal_buf = []
                else:
                    handle(blk)
            if eof and st["phase"] == "cal":
                finish_calibration(cal_buf)                             # file shorter than the quiet part
            if a.duration and st["n"] / FS >= a.duration:
                break
            if panel is not None:
                while panel.mark_req:                                   # SPACE = mark at the current stream time
                    panel.mark_req -= 1
                    key_marks.append(st["n"] / FS)
                    st["log"].append(f"[{st['n'] / FS:7.2f}s] MARK (SPACE)")
                    print(f"[{st['n'] / FS:7.2f}s] MARK (SPACE)", flush=True)
                refresh()
                panel.update(tr, st)
                panel.poll()
                if panel.stop_req or not panel.alive():
                    break
            else:
                refresh()
            if a.status and time.monotonic() >= next_status:
                status_line(); next_status = time.monotonic() + a.status
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        if wav is not None: wav.close()
        refresh()
        segs = [(name(l), s0, s1, d) for l, s0, s1, d in clean_segments(clf.segments(), S["min_dur"])]
        st["n_seg"], st["tissues"] = len(segs), len(name.m)
        print(f"\nstopped after {st['n']/FS:.1f} s. tissues found: {len(name.m)} | lost frames {src.overflows} | "
              f"dropped {src.dropped} | samples at the ADC limits {src.clip}"
              + ("  <- lower the amplifier gain" if src.clip else ""))
        for n, (l, s0, s1, d) in enumerate(segs, 1):
            print(f"  seg {n}: tissue {l}  {s0:.3f}s -> {s1:.3f}s  ({d:.3f}s)")
        if save:
            with open(f"{prefix}_segments.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["segment", "tissue", "start_s", "end_s", "duration_s"])
                for n, (l, s0, s1, d) in enumerate(segs, 1): w.writerow([n, l, f"{s0:.3f}", f"{s1:.3f}", f"{d:.3f}"])
            with open(f"{prefix}_marks.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["mark", "t_s", "source"])
                allm = sorted([(t, "BOOT") for t in src.marks] + [(t, "SPACE") for t in key_marks])
                for n, (t, how) in enumerate(allm, 1): w.writerow([n, f"{t:.3f}", how])
            with open(f"{prefix}_info.json", "w") as fh:
                json.dump(dict(fs=FS, board_fs=getattr(src, "fs_in", None), port=getattr(src, "port", None),
                               sensor_floor_db=floor, measured_floor_db=st["measured"], lost_frames=src.overflows,
                               dropped=src.dropped, clip_samples=src.clip, marks=len(tr.marks),
                               cal_mV=None if getattr(src, "cal", None) is None else src.cal.tolist()), fh, indent=1)
            print(f"marks: {len(tr.marks)}")
            print(f"saved: {prefix}.wav, _events.csv, _segments.csv, _marks.csv, _info.json")
        out.close()
    if panel is not None:                                               # final screen = the cleaned segments
        tr.finalize(segs)
        png = f"{prefix}_classes.png" if save else (str(Path(a.file).with_name(Path(a.file).stem + "_classes.png"))
                                                     if a.file else None)
        try:
            panel.final(tr, st, png)
        except Exception as e:                                          # window already closed etc.
            print(f"(final picture not shown: {e})")


if __name__ == "__main__":
    main()

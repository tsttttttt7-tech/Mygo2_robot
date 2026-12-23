# -*- coding: utf-8 -*-
"""
live_v1.2.py : ملف الـ tuning والرسم. خليه بنفس المجلد ويا "test_v3.py" (الكود الأصلي ما يتغير).

التنصيب مرة وحدة :   pip install numpy scipy matplotlib pyserial
التشغيل          :   py live_v1.2.py                      (أو زر Run بالـ VS)
                     py live_v1.2.py recordings\\x.wav      (تسجيل محدد)
                     py live_v1.2.py live                 (مباشر من الـ ESP32 + شباك الـ wavelet الحي)
                     py live_v1.2.py watch recordings\\x.wav   (تسجيل قديم يشتغل كأنه مباشر)
                     py live_v1.2.py verify               (يفحص كل التسجيلات ويگول ليش بس نسيج واحد)
                     py live_v1.2.py demo                 (تجربة بدون ESP32 ، إشارة صناعية)
"""
import csv, importlib.util, signal, sys, tempfile, threading, wave
from collections import deque
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

# ============================================================================
#                      الباراميترز : غيّر هنا فقط
# ============================================================================
MODE     = "wav"      # "wav" = تحليل تسجيل  |  "live" = من الـ ESP32 (Ctrl+C يوقف ويرسم)
PORT     = "auto"     # "auto" = يلگه الـ ESP32 وحده ، أو اكتب مثلاً "COM3"
WAV_FILE = None       # None = أحدث تسجيل بمجلد recordings ، وإذا ماكو => إشارة تجريبية
ZOOM_T   = 3.0        # الثانية التي تريد تشوف تحليل الـ wavelet مالتها

# --- الشباك الحي : waterfall + الإشارة ---
LIVE_WINDOW = True     # False = بس كتابة بالـ terminal
LIVE_SEC    = 15.0     # كم ثانية تظهر بالشباك
LIVE_RANGE  = 50.0     # مدى الألوان بالـ dB (أقل = تباين أقوى)

# --- النافذة والـ wavelet ---
WIN_MS     = 80.0     # طول النافذة
HOP_MS     = 20.0     # كل كم ms قرار
SETTLE_MS  = 400.0    # يتجاهل بداية التسجيل
HPF_HZ     = 75.0     # high-pass قبل الـ features
WAVELET_HI = "db4"    # "haar" / "db2" / "db4"  للنطاقات العالية
WAVELET_LO = "db2"    # لنطاقات 0-500 Hz

# --- الفلاتر المسبقة (None = مطفي) ---
FILTERS = dict(hp_hz=None, lp_hz=None, mains_hz=50.0, mains_harm=3,
               despike=False, spike_k=6.0,
               feat_idx=None)          # مثلاً [0,1,2,3,4,5,6,7]

# --- الـ gate (سكون الإبرة) ---
USE_GATE        = False  # v7: مطفي. بداية التسجيل (الإبرة ثابتة بالهواء) تصير "AIR"
QUIET_SEC       = 1.5    # أول ثواني والإبرة ثابتة
SENSOR_FLOOR_DB = -55.0  # للـ piezo (تقديري) ، المايك INMP441 كان -68
GATE_MARGIN_DB  = 4.0    # أعلى = يعتبر أشياء أكثر سكون
GATE_HI_RATIO   = 1.5
GATE_HANG_MS    = 100.0

# --- النقرات والضربات ---
IMPULSE_DB      = 15.0   # None = مطفي
POP_DB          = 8.5    # POP = ضربة أعلى من آخر ثانية بهذا القدر (يمكن اختراق طبقة). علامة فقط
POP_GAP_S       = 0.7    # ضربات أقرب من هذا تنحسب وحدة
IMPULSE_MAX_MS  = 200.0
IMPULSE_HANG_MS = 100.0

# --- كاشف الأنسجة الجديد (v6) : هذني أهم القيم ---
START_NAME  = "AIR"    # اسم أول طبقة بالتسجيل. إذا تبدي والإبرة داخل السليكون اكتب "SILICONE"
DETECTOR    = "new"    # "new" = الجديد  |  "old" = القديم (NoveltyKMeans)
NEW_TISSUE  = 6.0      # أقل = أكثر حساسية (5 يلگه فروق أصغر بس أخطاء أكثر) ، أعلى = أقل أخطاء
LOUDNESS_DB = 3.0      # تغير الصوت الطبيعي من قوة اليد. أقل = يعتبر فرق القوة نسيج جديد
WOBBLE_DB   = 1.0      # التغير الطبيعي بنفس النسيج (للهواء / الإبرة ثابتة)
TEXTURE_WOBBLE_DB = 1.25  # v1.2: التغير الطبيعي داخل نسيج ملموس (خدش ورق/جلد). أعلى = أقل تغييرات وهمية بس يفوت أنسجة متشابهة

# --- الـ clustering القديم (بس اذا DETECTOR = "old") ---
CLUSTER = dict(
    k_ref=2.0,        # أعلى = أقل حساسية
    h=4.0,            # أعلى = يحتاج دليل أكثر لطبقة جديدة
    k_max=8,          # أقصى عدد طبقات
    init_n=15,        # نوافذ تعلم الطبقة الأولى
    n_cap=300,        # أقل = يتأقلم أسرع
    tau_rate=0.03, sep=1.0, merge_ratio=0.8, tail=0.67,
    probation=20, cooldown=10, tau_floor=1.0,
    birth_min=4, n_min=10, stale=15, resume=2,
    revive=True,      # يرجع نفس رقم الطبقة القديمة
)

# --- التنعيم والإعلان ---
SMOOTHER   = (6, 0.67)   # (عدد القرارات ، نسبة الأغلبية)
EMA        = 0.5         # 1.0 = بدون تنعيم ، أقل = أنعم وأبطأ
FEAT_MODE  = "raw"       # "raw" أو "shape" (ما يتأثر بقوة الدفع)
CONFIRM_MS = 100.0       # كم لازم تستمر الطبقة حتى تنعلن
MIN_DUR_S  = 0.2         # أقصر مقطع بالقائمة النهائية
# ============================================================================

HERE = Path(__file__).resolve().parent


def load_main():
    for name in ("test_v3.py",):
        p = HERE / name
        if p.exists():
            spec = importlib.util.spec_from_file_location("needle", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    sys.exit('Put live_v1.2.py in the same folder as "test_v3.py"')


M = load_main()


def tname(n, short=False):
    """number 1 is what the sensor hears at the start, with the needle still = AIR.  Real tissues follow: 1, 2, 3 ..."""
    if DETECTOR == "new" and not USE_GATE:
        if n == 1: return START_NAME
        n -= 1
    return f"T{n}" if short else f"TISSUE {n}"


def tcolor(n):
    if DETECTOR == "new" and not USE_GATE:
        if n == 1: return "#8c8c8c"
        n -= 1
    return TISSUE_COLORS[(n - 1) % 8]


M.tname = tname


class PopAnnouncer(M.Announcer):
    """adds "pop" messages: a 20 ms block POP_DB louder than the median of the last second.  Never changes the tissue."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.lv, self.t_pop = deque(maxlen=50), -9.0
    def step(self, e):
        out, l = super().step(e), e["level_db"]
        if len(self.lv) >= 25 and l > np.median(self.lv) + POP_DB:
            if e["t"] - self.t_pop > POP_GAP_S:
                out.append(dict(type="pop", t=e["t"], db=float(l - np.median(self.lv))))
            self.t_pop = e["t"]
        self.lv.append(l)
        return out


M.Announcer = PopAnnouncer
Original = M.OnlineTissueClassifier


class TissueDetector:
    """Online tissue detector (v1.2: every tissue has its OWN normal variation).
    Every 20 ms the 8 band levels (ln) are summarised by the MEDIAN of the last `n_avg` windows (clicks drop out) and
    compared with every known tissue in units of THAT tissue's normal variation (Mahalanobis distance).
    Normal variation = measurement noise + loudness change by the hand (level_db) + spectral wobble (wobble_db),
    plus what is MEASURED inside that tissue.  A quiet, steady tissue (AIR) stays strict, so weak contact is still seen;
    a rough texture (scratching paper) learns its larger spread, so its own strokes are not taken as new tissues.
    A new tissue starts with the spread of the windows it was born from.
    Far from every known tissue for a whole window = NEW tissue."""
    def __init__(self, new=6.0, n_avg=12, level_db=3.0, wobble_db=1.0, init_n=25, k_max=8, n0=10.0, hold=4,
                 n0_new=4.0, wobble_tex_db=1.25, **_):
        self.new, self.N, self.init_n, self.k_max, self.n0, self.hold = new, n_avg, init_n, k_max, n0, hold
        self.n0_new = n0_new
        bw = np.array([4000, 2000, 1000, 500, 125, 125, 125, 125.]); T = (n_avg + 3) * .02
        db = np.log(10) / 20
        noise = 1.6 / (4 * bw * T)
        self.P0_still = np.diag(noise + (wobble_db * db) ** 2) + (level_db * db) ** 2 * np.ones((8, 8))
        self.P0_tex = np.diag(noise + (wobble_tex_db * db) ** 2) + (level_db * db) ** 2 * np.ones((8, 8))
        self.P0j = []                                            # prior of each tissue: the first (still needle) is
        self.C, self.n, self.ids, self.buf, self.next = [], [], [], [], 0
        self.Dj, self.ndj, self.Wj = [], [], []                  # per tissue: measured spread, its weight, inverse
        self.cur, self.far, self.other, self.relabel, self.t = None, 0, 0, None, 0
        self.d = np.zeros(0)
    @property
    def k(self): return len(self.C)
    def _inv(self, j):
        self.Wj[j] = np.linalg.inv((self.n0 * self.P0j[j] + self.Dj[j]) / (self.n0 + self.ndj[j]))
    def dist(self, a):
        return np.array([np.sqrt(max(0.0, float((c - a) @ W @ (c - a)))) for c, W in zip(self.C, self.Wj)])
    def _add(self, c, raw=None):
        self.C.append(c.copy()); self.n.append(float(self.N)); self.ids.append(self.next); self.next += 1
        D, nd = np.zeros((8, 8)), 0.0
        if raw is not None and len(raw) >= 8:                   # spread of the windows it was born from:
            R = np.asarray(raw)                                 # raw-window covariance -> covariance of a median of N
            D = np.cov(R.T) * (np.pi / 2) / self.N * self.n0_new
            nd = self.n0_new
        self.P0j.append(self.P0_still if not self.C[:-1] else self.P0_tex)   # strict; touched ones vary stroke to stroke
        self.Dj.append(D); self.ndj.append(nd); self.Wj.append(None); self._inv(len(self.C) - 1)
        return len(self.C) - 1
    def update(self, f, active=True):
        self.relabel = None
        if not active:
            self.buf, self.far, self.other = [], 0, 0; return -2
        self.buf = (self.buf + [np.asarray(f, float)[:8]])[-max(self.N, self.init_n):]
        if self.cur is None:                                    # first tissue: learn it from the first init_n windows
            if len(self.buf) < self.init_n: return -1
            self.cur = self._add(np.median(self.buf, 0)); self.relabel = (self.init_n, self.ids[self.cur]); return self.ids[self.cur]
        if len(self.buf) < self.N: return self.ids[self.cur]
        s = np.median(self.buf[-self.N:], 0)
        self.d = d = self.dist(s); j = int(d.argmin())
        if d[j] > self.new:                                     # unlike anything known
            self.far += 1; self.other = 0
            if self.far >= self.N and len(self.C) < self.k_max:
                self.cur = self._add(s, self.buf[-self.N:]); L = self.far + self.N // 2; self.far = 0
                self.relabel = (L, self.ids[self.cur])
            return self.ids[self.cur]
        self.far = 0
        if j != self.cur:                                       # sounds like another known tissue
            if d[j] < d[self.cur] - 1.0:
                self.other += 1
                if self.other >= self.hold and d[self.cur] > .6 * self.new:
                    self.cur = j; self.relabel = (self.other + self.N // 2, self.ids[j]); self.other = 0
            return self.ids[self.cur]
        self.other = 0
        if d[j] < .7 * self.new:                                # normal member: follow slow drift, measure ITS variation
            e = s - self.C[j]
            self.n[j] = min(self.n[j] + 1, 200); self.C[j] += e / self.n[j]
            w = 1 / self.N
            self.Dj[j] = self.Dj[j] * (1 - .002) + w * np.outer(e, e); self.ndj[j] = self.ndj[j] * (1 - .002) + w
            self._inv(j)
        return self.ids[j]


class Tuned(Original):
    """نفس الكلاس الأصلي لكن بالباراميترز مالتك (يشتغل بالـ wav والـ live)"""
    def __init__(self, *args, **kw):
        kw.update(method="novelty2", win_ms=WIN_MS, hop_ms=HOP_MS, settle_ms=SETTLE_MS,
                  smoother=SMOOTHER, ema=EMA, feat_mode=FEAT_MODE,
                  gate_hi_ratio=GATE_HI_RATIO, gate_hang_ms=GATE_HANG_MS,
                  impulse_db=IMPULSE_DB, impulse_max_ms=IMPULSE_MAX_MS,
                  impulse_hang_ms=IMPULSE_HANG_MS, **FILTERS, **CLUSTER)
        super().__init__(*args, **kw)
        self.fe = M.StreamFeaturizer(fs=self.fs, win_ms=WIN_MS, hop_ms=HOP_MS, hpf_hz=HPF_HZ,
                                     settle_ms=SETTLE_MS, wavelet_hi=WAVELET_HI,
                                     wavelet_lo=WAVELET_LO)
        if DETECTOR == "new":
            if FILTERS["feat_idx"] or FEAT_MODE != "raw":
                sys.exit('the new detector needs feat_idx=None and FEAT_MODE="raw"')
            self.cl = TissueDetector(new=NEW_TISSUE, level_db=LOUDNESS_DB, wobble_db=WOBBLE_DB,
                                     wobble_tex_db=TEXTURE_WOBBLE_DB, k_max=CLUSTER["k_max"])
            self.ema = 1.0                                # the detector does its own smoothing


def demo_signal(fs=16000):
    """إشارة صناعية للتجربة فقط، مو أنسجة حقيقية"""
    rng = np.random.default_rng(1)
    part = lambda sec, lo, hi, amp: amp * sosfilt(
        butter(4, [lo, hi], "bandpass", fs=fs, output="sos"), rng.standard_normal(int(sec * fs)))
    x = np.concatenate([np.zeros(int(1.8 * fs)), part(2, 150, 500, .08), part(2, 1000, 2500, .08),
                        part(2, 3000, 6000, .08), part(2, 150, 500, .08)])
    return x + 0.0003 * rng.standard_normal(len(x)), fs


# ============================================================================
#                 LIVE WINDOW : wave signal + tissue labels | waterfall on the left | measurements below
# ============================================================================
BG, PANEL, INK, INK2 = "#1f1f1f", "#282828", "#dadada", "#969696"
WAVE = "#c2c2c2"
TISSUE_GREYS = ["#8c8c8c", "#cfcfcf", "#626262", "#adadad", "#e0e0e0", "#777777", "#bcbcbc", "#505050"]    # live window
TISSUE_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
POWER_RAMP = [(0, "#1f1f1f"), (.15, "#2a1c40"), (.35, "#56309a"), (.55, "#a04fd0"), (.75, "#ea4f86"), (.90, "#f58a4b"), (1, "#ffe07a")]


class Scalogram:
    """streaming Morlet wavelet transform (direct, no FFT): any number of samples in -> one column per 20 ms out"""
    def __init__(self, fs, n_freq=36):
        self.pool = int(round(fs * 0.02))
        self.col_s = self.pool / fs
        self.freqs = np.geomspace(HPF_HZ, min(7000.0, 0.44 * fs), n_freq)
        self.k = [np.conj(k) * 2 / np.abs(k).sum() for k in M.morlet_bank(fs, self.freqs)]   # a sine reads its amplitude
        self.half = max(len(k) // 2 for k in self.k)
        divisors = [d for d in range(1, self.pool + 1) if self.pool % d == 0]
        self.step = [max(d for d in divisors if d <= max(1, 6 / (2 * np.pi * f) * fs)) for f in self.freqs]
        self.buf = np.zeros(self.half)

    def feed(self, x):
        self.buf = np.concatenate([self.buf, x])
        n = (len(self.buf) - 2 * self.half) // self.pool
        if n <= 0:
            return np.zeros((len(self.k), 0))
        out = np.empty((len(self.k), n))
        for i, (k, st) in enumerate(zip(self.k, self.step)):
            h = len(k) // 2
            seg = self.buf[self.half - h:self.half + h + n * self.pool]
            c = np.lib.stride_tricks.sliding_window_view(seg, len(k))[::st] @ k
            out[i] = np.sqrt(np.mean(np.abs(c.reshape(n, -1)) ** 2, axis=1))
        self.buf = self.buf[n * self.pool:]
        return 20 * np.log10(out + 1e-7)


class LiveView:
    """The classifier runs in its own thread and only drops data here.  The window draws it."""
    def __init__(self):
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.audio, self.msgs = deque(), deque()
        self.fs = self.src = self.clf = None
        self.segs, self.taps, self.seen, self.cur = [], [], set(), None
        self.t_cur, self._next_info = None, 0.0

    # ------------------------------------------------ called from the classifier thread
    def push(self, clf, blk):
        if self.stop.is_set():
            raise KeyboardInterrupt                       # live_main then stops and saves everything
        with self.lock:
            self.clf, self.fs = clf, clf.fs
            self.audio.append(np.array(blk, float))

    def message(self, m):
        with self.lock:
            self.msgs.append(dict(m))

    # ------------------------------------------------ called from the window
    def _open(self, kind, t, tissue=None, new=False):
        while self.segs and self.segs[-1]["t0"] >= t:     # a back-dated start replaces what was drawn there
            self.segs.pop()
        if self.segs and self.segs[-1]["t1"] is None:
            self.segs[-1]["t1"] = t
        self.segs.append(dict(kind=kind, t0=t, t1=None, tissue=tissue, new=new))

    def _apply(self, m):
        typ, t = m["type"], m["t"]
        if typ == "switch":
            self.cur, self.t_cur = m["tissue"], m["since"]
            self._open("tissue", m["since"], self.cur, self.cur not in self.seen)
            self.seen.add(self.cur)
        elif typ == "pop":
            self.taps.append(t)
        elif typ in ("idle", "nosignal"):
            self._open(typ, t)
        elif typ in ("active", "signal"):
            self._open("tissue" if self.cur else "wait", t, self.cur)

    def build(self, title):
        from matplotlib.colors import LinearSegmentedColormap
        self.fig = plt.figure(figsize=(14, 7), facecolor=BG)
        try: self.fig.canvas.manager.set_window_title("LIVE  waterfall | signal + tissue labels")
        except Exception: pass
        self.ax = self.fig.add_axes([.05, .26, .14, .59])           # waterfall (left)
        self.aw = self.fig.add_axes([.24, .26, .745, .59])           # long wave
        for a in (self.ax, self.aw):
            a.set_facecolor(PANEL); a.tick_params(colors=INK2, labelsize=9, length=3)
            for sp in a.spines.values(): sp.set_visible(False)
        self.big = self.fig.text(.068, .935, "LOOKING FOR THE SENSOR ...", color=INK, fontsize=21, va="center")
        self.chip = self.fig.text(.056, .935, "\u25a0", color=BG, fontsize=23, va="center", ha="center")
        self.sub = self.fig.text(.985, .935, title, color=INK2, fontsize=10, va="center", ha="right")
        self.cmap = LinearSegmentedColormap.from_list("power", POWER_RAMP)
        self.aw.set_xlabel("time (s)", color=INK2)
        self.ax.set_xlabel("frequency (Hz)", color=INK2); self.ax.set_ylabel("seconds ago", color=INK2)
        self.ax.set_title("WATERFALL", color=INK2, fontsize=10, loc="left")
        self.aw.set_title("SIGNAL  (1 = full scale)", color=INK2, fontsize=10, loc="left")
        self.line, = self.aw.plot([], [], color=WAVE, lw=1.3)
        self.val = {}                                     # the few numbers under the wave
        for i, nm in enumerate(["LEVEL", "STRONGEST FREQ", "SENSOR SWING", "DIFFERENCE / LIMIT", "TISSUES FOUND"]):
            x0 = .24 + i * .153
            self.fig.text(x0, .125, nm, color=INK2, fontsize=9, va="center")
            self.val[nm] = self.fig.text(x0, .07, "-", color=INK, fontsize=16, va="center")
        self.im, self.dyn, self.n, self.nc = None, [], 0, 0
        self.top = -30.0
        self.bg, self.bg_size, self.moving = None, None, []

    def draw(self):
        """redraw only what moves; the names and titles are kept as a picture"""
        c = self.fig.canvas
        if self.im is None or not getattr(c, "supports_blit", False):
            c.draw(); return
        size = c.get_width_height()
        if self.bg is None or self.bg_size != size:
            if not self.moving:
                self.moving = [self.ax, self.aw, self.big, self.chip, self.sub, *self.val.values()]
                for a in self.moving: a.set_animated(True)
            c.draw()
            self.bg, self.bg_size = c.copy_from_bbox(self.fig.bbox), c.get_width_height()
        c.restore_region(self.bg)
        for a in self.moving: self.fig.draw_artist(a)
        c.blit(self.fig.bbox)

    def _start(self):
        self.sc = Scalogram(self.fs)
        self.pre = M.StreamFilter(self.fs, **{k: v for k, v in FILTERS.items() if k != "feat_idx"})
        self.sos = butter(4, HPF_HZ, "hp", fs=self.fs, output="sos"); self.zi = np.zeros((self.sos.shape[0], 2))
        nf, self.w = len(self.sc.freqs), int(round(LIVE_SEC / self.sc.col_s))
        self.S = np.full((nf, self.w), -140.0)
        self.env, self.rms2 = np.zeros((2, self.w)), np.zeros(self.w); self.rest, self.ne = np.zeros(0), 0
        self.im = self.ax.imshow(self.S.T, aspect="auto", origin="lower", cmap=self.cmap, interpolation="nearest",
                                 extent=[-.5, nf - .5, LIVE_SEC, 0], vmin=-80, vmax=-30)
        ticks = [f for f in (100, 300, 1000, 3000) if f < self.sc.freqs[-1]]
        self.ax.set_xticks(np.interp(np.log(ticks), np.log(self.sc.freqs), np.arange(nf)),
                           [f"{f // 1000}k" if f >= 1000 else str(f) for f in ticks])
        self.ax.set_xlim(-.5, nf - .5); self.ax.set_ylim(LIVE_SEC, 0)

    @staticmethod
    def _roll(A, new):
        k = min(new.shape[1], A.shape[1])
        if k:
            A[:, :-k] = A[:, k:].copy(); A[:, -k:] = new[:, -k:]

    def update(self):
        with self.lock:
            x = np.concatenate(self.audio) if self.audio else None
            self.audio.clear()
            msgs = list(self.msgs); self.msgs.clear()
        for m in msgs:
            self._apply(m)
        if x is None:
            return False
        if self.im is None:
            self._start()
        self.n += len(x)
        x = self.pre(x)
        if self.n == len(x): self.zi = M.sosfilt_zi(self.sos) * x[0]      # no start-up spike in the picture
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        C = self.sc.feed(y); self.nc += C.shape[1]
        self._roll(self.S, C)
        r = np.concatenate([self.rest, y]); p = self.sc.pool; k = len(r) // p
        E = r[:k * p].reshape(k, p); self.rest = r[k * p:]; self.ne += k
        if k:
            q = (E ** 2).mean(1)[-self.w:]; self.rms2 = np.concatenate([self.rms2[len(q):], q])
        self._roll(self.env, np.stack([E.min(1), E.max(1)]) if k else np.zeros((2, 0)))

        dt = self.sc.col_s
        now = self.n / self.fs
        te = max(now, LIVE_SEC); ta = te - LIVE_SEC
        end = self.nc * dt
        self.im.set_data(self.S.T)
        self.im.set_extent([-.5, len(self.S) - .5, now - end + LIVE_SEC, now - end]); self.ax.set_ylim(LIVE_SEC, 0)
        peak = float(np.percentile(self.S[:, -min(self.nc, self.w):], 99.7)) if self.nc else -30
        self.top += .15 * (max(peak + 3, -60) - self.top)                 # colours follow the loudness slowly
        self.im.set_clim(self.top - LIVE_RANGE, self.top)
        self.aw.set_xlim(ta, te)
        tt = self.ne * dt - LIVE_SEC + dt * (np.arange(self.w) + .5)
        self.line.set_data(np.repeat(tt, 2), self.env.T.ravel())
        a = max(float(np.abs(self.env).max()) * 1.1, 1e-3); self.aw.set_ylim(-a, 1.35 * a)      # free space on top for the labels

        for d in self.dyn: d.remove()
        self.dyn = []
        self.segs = [s for s in self.segs if s["t1"] is None or s["t1"] > ta]
        self.taps = [t for t in self.taps if t > ta]
        tr, side = self.aw.get_xaxis_transform(), self.ax.get_yaxis_transform()
        for s in self.segs:
            t0, t1 = max(s["t0"], ta), min(s["t1"] or now, te)
            if t1 <= t0: continue
            wide, tissue = t1 - t0, s["kind"] == "tissue"
            if not tissue and s["kind"] not in ("idle", "nosignal"): continue
            col = tcolor(s["tissue"]) if tissue else "#555555"
            grey = TISSUE_GREYS[(s["tissue"] - 1) % 8] if tissue else "#555555"
            # ---- on the wave signal
            self.dyn.append(self.aw.axvspan(t0, t1, ymin=.975, ymax=1, color=col, lw=0))
            if tissue:
                self.dyn.append(self.aw.axvspan(t0, t1, ymax=.975, color=grey, alpha=.22, lw=0))
                if s["t0"] > ta:
                    self.dyn.append(self.aw.axvline(s["t0"], color=INK2, lw=1))
                nm = tname(s["tissue"])
                name = f"NEW: {nm}" if s["new"] and wide > 2.4 and nm != START_NAME else nm if wide > 1.6 else tname(s["tissue"], True)
                if wide > .5:
                    self.dyn.append(self.aw.text(t0 + .09, .945, name, transform=tr, color="#141414", fontsize=11,
                                                 weight="bold", va="top", clip_on=True, bbox=dict(facecolor=col, edgecolor="none", pad=5)))
            elif wide > 1:
                self.dyn.append(self.aw.text(t0 + .09, .945, "IDLE" if s["kind"] == "idle" else "NO SIGNAL", transform=tr,
                                             color=INK2, fontsize=11, va="top", clip_on=True))
            # ---- on the waterfall: coloured edge, line at the change, short name
            y0, y1 = now - t0, now - t1
            self.dyn.append(self.ax.axhspan(y1, y0, xmin=0, xmax=.035, color=col, lw=0))
            if tissue:
                if s["t0"] > ta:
                    self.dyn.append(self.ax.axhline(y0, color=INK, lw=1))
                if wide > .9:
                    self.dyn.append(self.ax.text(.06, (y0 + y1) / 2, tname(s["tissue"], True), transform=side, color="#141414", fontsize=10,
                                                 weight="bold", va="center", bbox=dict(facecolor=col, edgecolor="none", pad=2.5)))
        for t in self.taps:
            self.dyn.append(self.aw.text(t, .02, "\u25b2 POP", transform=tr, color=INK, fontsize=9, ha="center", clip_on=True,
                                         bbox=dict(facecolor=BG, edgecolor="none", pad=2.5)))
        for t in list(getattr(self.src, "marks", [])):
            if t > ta:
                self.dyn.append(self.aw.axvline(t, color=INK, lw=1.2, ls="--"))
                self.dyn.append(self.aw.text(t + .05, .07, "BOOT", transform=tr, color=INK, fontsize=9, clip_on=True,
                                             bbox=dict(facecolor=BG, edgecolor="none", pad=2.5)))

        if now >= self._next_info:                        # numbers change 2 x per second, so they can be read
            self._next_info = now + .5
            self._info(now)
        s = self.segs[-1] if self.segs else dict(kind="wait")
        if s["kind"] == "tissue":
            txt, col = f"NOW: {tname(s['tissue'])}", tcolor(s["tissue"])
        else:
            txt, col = {"idle": "IDLE  (needle still)", "nosignal": "NO SIGNAL  (check the wires)"}.get(s["kind"], "LISTENING ..."), "#555555"
        self.big.set_text(txt); self.chip.set_color(col)
        self.sub.set_text(f"{now:.0f} s   |   Ctrl+C or close the window to stop and save"
                          + (f"   |   LOST FRAMES: {self.src.overflows}" if self.src is not None and self.src.overflows else ""))
        return True


def _hz(f):
    return f"{f / 1000:.2f} kHz" if f >= 1000 else f"{f:.0f} Hz"


def _info(self, now):
    """fill in the few numbers under the wave (average of the last 0.2 s)"""
    k, v = min(self.nc, self.w, 10), self.val
    if not k: return
    on = bool(self.segs) and self.segs[-1]["kind"] == "tissue"
    v["LEVEL"].set_text(f"{10 * np.log10(max(float(self.rms2[-k:].mean()), 1e-12)):.0f} dB")
    conv = getattr(self.src, "conv", None)                # only the piezo firmware is calibrated in volts
    v["SENSOR SWING"].set_text(f"\u00b1{np.abs(self.env[:, -k:]).max() * 1550:.0f} mV" if conv is not None else "-")
    P, f = (10 ** (self.S[:, -k:] / 10)).mean(1), self.sc.freqs
    i = int(np.clip(P.argmax(), 1, len(P) - 2))           # peak between the wavelet rows (parabola through 3 points)
    a, b, c = np.log(P[i - 1:i + 2])
    d = float(np.clip(.5 * (a - c) / (a - 2 * b + c - 1e-12), -.5, .5))
    v["STRONGEST FREQ"].set_text(_hz(float(f[i] * (f[1] / f[0]) ** d)) if on else "-")
    d = getattr(getattr(self.clf, "cl", None), "d", None)   # distance to the nearest known tissue; above the limit = new
    v["DIFFERENCE / LIMIT"].set_text(f"{d.min():.1f} / {NEW_TISSUE:g}" if on and d is not None and len(d) else "-")
    v["TISSUES FOUND"].set_text(str(sum(tname(q) != START_NAME for q in self.seen)))


LiveView._info = _info


def _announcer(view, Base):
    class A(Base):
        def step(self, e):
            out = super().step(e)
            for m in out:
                view.message(m)
                if m["type"] == "pop": print(f"[{m['t']:7.2f}s] ^ POP +{m['db']:.0f} dB  (possible break into a new layer, or a knock)", flush=True)
            return out
    return A


def _with_window(title):
    """run live_main in a thread, the live window here (GUI must be in the main thread)"""
    view, result = LiveView(), {}

    class ViewTuned(Tuned):
        def process(self, chunk):
            view.push(self, chunk)
            return super().process(chunk)

    class Source(M.ESPSource):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); view.src = self

    keep = M.ESPSource, M.Announcer
    M.OnlineTissueClassifier, M.ESPSource, M.Announcer = ViewTuned, Source, _announcer(view, M.Announcer)

    def work():
        try: M.live_main()
        except SystemExit as e: result["error"] = str(e)
        except BaseException as e:
            import traceback; traceback.print_exc(); result["error"] = repr(e)

    view.build(title)
    old = signal.signal(signal.SIGINT, lambda *_: view.stop.set())
    th = threading.Thread(target=work, daemon=True); th.start()
    num = view.fig.number
    try:
        plt.show(block=False)
        while th.is_alive() and not view.stop.is_set() and plt.fignum_exists(num):
            if view.update():
                view.draw()
            elif view.im is None and view.src is not None:
                view.big.set_text("KEEP THE NEEDLE STILL ..."); view.fig.canvas.draw_idle()
            view.fig.canvas.start_event_loop(0.12)         # a short rest keeps the processor free
    except Exception:
        if plt.fignum_exists(num):                        # a real error, not just "window was closed"
            import traceback; traceback.print_exc()
    finally:
        view.stop.set()
        th.join(timeout=10)
        signal.signal(signal.SIGINT, old)
        plt.close(view.fig)
        M.ESPSource, M.Announcer = keep
    if result.get("error"):
        sys.exit(result["error"])
    return view


def _live_args():
    return ["--win", str(WIN_MS), "--hop", str(HOP_MS), "--confirm-ms", str(CONFIRM_MS), "--min-dur", str(MIN_DUR_S),
            "--quiet-sec", str(QUIET_SEC), "--sensor-floor", str(SENSOR_FLOOR_DB),
            "--gate-margin", str(GATE_MARGIN_DB)] + ([] if USE_GATE else ["--no-gate"])


def run_live():
    (HERE / "recordings").mkdir(exist_ok=True)
    prefix = HERE / "recordings" / datetime.now().strftime("live_%Y%m%d_%H%M%S")
    sys.argv = ["live_v1.2.py", "--port", PORT, "--out", str(prefix)] + _live_args()
    if LIVE_WINDOW:
        _with_window(f"ESP32 port: {PORT}")
    else:
        M.OnlineTissueClassifier = Tuned
        M.live_main()
    wav = Path(f"{prefix}.wav")
    if not wav.exists():
        sys.exit("nothing was recorded")
    return wav


def run_watch(path):
    """play a recording in real time through the same live window (nothing is saved)"""
    if not Path(path).exists():
        sys.exit(f"file not found: {path}")
    sys.argv = ["live_v1.2.py", "--simulate", str(path), "--no-files"] + _live_args()
    _with_window(f"playing {Path(path).name}")


def get_signal():
    path, arg = None, sys.argv[1:]
    if arg[:1] == ["demo"]:
        x, fs = demo_signal()
        f = Path(tempfile.mkdtemp()) / "demo.wav"
        with wave.open(str(f), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs)
            w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
        run_watch(f)
        return x, fs, None, "SYNTHETIC DEMO (not real tissue)"
    if arg[:1] == ["watch"]:
        if len(arg) < 2: sys.exit("usage: py live_v1.2.py watch recordings\\x.wav")
        path = Path(arg[1]); run_watch(path)
    elif arg[:1] == ["live"] or (MODE == "live" and not arg):
        path = run_live()
    elif arg:
        path = Path(arg[0])
    elif WAV_FILE:
        path = Path(WAV_FILE)
    else:
        found = [w for w in (HERE / "recordings").glob("*.wav") if not w.stem.endswith("_ref")]
        path = max(found, key=lambda w: w.stat().st_mtime) if found else None
    if path is None:
        x, fs = demo_signal()
        return x, fs, None, "SYNTHETIC DEMO (not real tissue)"
    x, fs = M.read_wav(path)
    return x, fs, path, path.name


def verify(path):
    """check one recording: is the signal good, how different did it get, does it agree with the BOOT marks"""
    x, fs = M.read_wav(path)
    if DETECTOR != "new": sys.exit('verify needs DETECTOR = "new"')
    clf, events, msgs = analyse(x, fs, Path(path))
    if not events: sys.exit("recording is too short")
    d1, cl = [], clf.cl                                   # distance of every moment to TISSUE 1
    for i, e in enumerate(events):
        F = [clf.X[k] for k in range(max(0, i - cl.N + 1), i + 1) if not events[k]["idle"]]
        if len(F) == cl.N and len(cl.C): d1.append((e["t"], float(cl.dist(np.median(np.array(F)[:, :8], 0))[0])))
    idle = np.mean([e["gate"] == "idle" for e in events]); clip = float(np.mean(np.abs(x) >= .98))
    sw = [m for m in msgs if m["type"] == "switch"]
    print(f"\n=== {Path(path).name}   ({len(x) / fs:.1f} s)")
    print(f"signal      : idle {idle:.0%} of the time, clipped samples {clip:.2%}")
    nt = sum(tname(i + 1) != START_NAME for i in cl.ids)
    print(f"tissues     : {nt} found ({START_NAME} not counted)   |   changes: {max(len(sw) - 1, 0)}")
    for m in sw: print(f"              {m['since']:7.2f} s  {tname(m['tissue'])}")
    contact = next((m["since"] for m in sw if tname(m["tissue"]) != START_NAME), None)
    pops = [m["t"] for m in msgs if m["type"] == "pop"]
    late = [t for t in pops if contact is not None and t > contact + POP_GAP_S]
    print("pops        : " + (", ".join(f"{t:.2f} s" for t in late) + "   <- possible break into a new layer (or a knock)" if late else "none after contact"))
    top = 0.0
    if d1:
        v = np.array([q for _, q in d1]); t = d1[int(v.argmax())][0]; top = float(np.percentile(v, 98))
        print(f"difference  : from {tname(1)} usually {np.median(v):.1f}, highest {v.max():.1f} at {t:.2f} s   (limit for a new tissue: {NEW_TISSUE:g})")
    mk = Path(path).with_name(Path(path).stem + "_marks.csv"); marks = []
    if mk.exists():
        with open(mk) as fh: marks = [float(r["t_s"]) for r in csv.DictReader(fh)]
    if marks:
        b, used = [m["since"] for m in sw[1:]], set()
        for t in marks:
            c = [(abs(q - t), i) for i, q in enumerate(b) if i not in used and abs(q - t) <= .6]
            if c: used.add(min(c)[1])
        print(f"BOOT marks  : {len(used)} of {len(marks)} crossings found   |   changes without a BOOT mark: {len(b) - len(used)}")
    else:
        print("BOOT marks  : none -> the accuracy of this recording cannot be measured. Press BOOT at every crossing.")
    print("RESULT      :", end=" ")
    if idle > .85: print("almost everything is IDLE: signal too weak or needle not moving. Lower GATE_MARGIN_DB or check the sensor.")
    elif clip > .01: print("the signal is clipping: lower the amplifier gain, clipped tissues sound alike.")
    elif not cl.ids: print("nothing could be learned: the recording is too short.")
    elif nt == 0: print(f"only {START_NAME}: the sensor never heard the needle touch anything. Check that the sensor is fixed firmly to the needle.")
    elif nt == 1 and len(cl.ids) > 1:
        print("contact was detected, but only ONE material after it. If the needle did cross into a second one,\n"
              "              the two sound the same to the sensor: check how it is fixed to the needle, the speed and the room noise.")
    elif nt > 1: print("more than one tissue was separated." + ("" if marks else " Use BOOT marks to know if the changes are right."))
    elif top > .8 * NEW_TISSUE:
        print(f"only TISSUE 1, but the sound came near the limit. If the needle never left one tissue, this is CORRECT.\n"
              f"              If it did cross, try NEW_TISSUE = {max(NEW_TISSUE - 1, 5):g} (not below 5: false changes start there).")
    else:
        print("only TISSUE 1. If the needle never left one tissue, this is CORRECT.\n"
              "              If it did cross, the tissues sound too alike to the sensor: check contact, speed and mounting.")


def analyse(x, fs, path):
    clf = Tuned(fs=fs)
    if USE_GATE:
        try:
            clf.calibrate_floor(x[:int(QUIET_SEC * fs)], sensor_floor_db=SENSOR_FLOOR_DB,
                                margin_db=GATE_MARGIN_DB)
        except ValueError:
            clf.set_floor(SENSOR_FLOOR_DB, GATE_MARGIN_DB)
    rej = ref = None
    rf = path.with_name(path.stem + "_ref.wav") if path else None
    if rf and rf.exists():                                   # المايك المرجعي إذا موجود
        ref = M.read_wav(rf)[0]
        x = x[:min(len(x), len(ref))]
        rej = M.RefRejector(fs=fs, win_ms=WIN_MS, mains_hz=FILTERS["mains_hz"] or 50.0)
        rej.calibrate(x[:int(QUIET_SEC * fs)], ref[:int(QUIET_SEC * fs)])
    an = M.Announcer(confirm_ms=CONFIRM_MS, win_ms=WIN_MS)
    events, msgs, hop = [], [], clf.fe.hop
    for i in range(0, len(x), hop):
        if rej is not None:
            clf.force_skip = rej.step(x[i:i + hop], ref[i:i + hop])
            clf.ext_level = rej.excess_db()
            clf.force_idle = not rej.needle_active()
        for e in clf.process(x[i:i + hop]):
            events.append(e)
            msgs += an.step(e)
    return clf, events, msgs


def plot_wavelets():
    """شكل الموجة نفسها (cascade algorithm)"""
    fig, ax = plt.subplots(2, 2, figsize=(10, 6))
    fig.canvas.manager.set_window_title("1 - Wavelet shapes")
    for col, name in enumerate((WAVELET_HI, WAVELET_LO)):
        h = M._H[name]
        g = np.array([(-1) ** k * h[len(h) - 1 - k] for k in range(len(h))])
        for row, (first, label) in enumerate(((h, "scaling (low-pass)"), (g, "wavelet (high-pass)"))):
            y = first.copy()
            for _ in range(7):
                up = np.zeros(2 * len(y) - 1)
                up[::2] = y
                y = np.convolve(up, h) * np.sqrt(2)
            ax[row, col].plot(np.linspace(0, len(h) - 1, len(y)), y * np.sqrt(2))
            ax[row, col].set_title(f"{name} {label}")
            ax[row, col].grid(alpha=.3)
    fig.tight_layout()


def plot_window(x, fs):
    """تحليل نافذة وحدة إلى 8 نطاقات"""
    n = int(fs * WIN_MS / 1000)
    start = int(np.clip(ZOOM_T * fs - n / 2, 0, len(x) - n))
    pre = M.StreamFilter(fs, **{k: v for k, v in FILTERS.items() if k != "feat_idx"})
    y = sosfilt(butter(4, HPF_HZ, "hp", fs=fs, output="sos"), pre(x))[start:start + n]
    lo, hi = M.filters(WAVELET_HI)
    a, parts = y, []
    for lev in range(1, 5):
        parts.append((f"D{lev}: {fs / 2 ** (lev + 1):.0f}-{fs / 2 ** lev:.0f} Hz", M._dwt_step(a, hi)))
        a = M._dwt_step(a, lo)
    step = fs / 128
    parts += [(f"P{i + 1}: {i * step:.0f}-{(i + 1) * step:.0f} Hz", c)
              for i, c in enumerate(M.wp_leaves(a, 2, WAVELET_LO))]
    fig, ax = plt.subplots(9, 1, figsize=(10, 9))
    fig.canvas.manager.set_window_title("2 - Decomposition of one window")
    t = start / fs + np.arange(n) / fs
    ax[0].plot(t, y, lw=.6)
    ax[0].set_title(f"Filtered window around {ZOOM_T:g} s  (change ZOOM_T)", fontsize=10)
    for axis, (label, c) in zip(ax[1:], parts):
        axis.plot(np.linspace(t[0], t[-1], len(c)), c, lw=.7)
        axis.set_ylabel(label.replace(": ", "\n"), rotation=0, ha="right", va="center", fontsize=8)
    fig.tight_layout()


def plot_segments(x, fs, clf, events, msgs, segs, path, title):
    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True,
                           gridspec_kw=dict(height_ratios=[2, 1, 1, 2]))
    fig.canvas.manager.set_window_title("3 - Segmentation")
    t = np.arange(len(x)) / fs
    ax[0].plot(t, x, lw=.4, color="k")
    colors = lambda i: tcolor(i + 1)
    for lab, a, b, d in segs:
        ax[0].axvspan(a, b, color=colors(lab), alpha=.3)
        ax[0].text((a + b) / 2, .92, tname(lab + 1, True), transform=ax[0].get_xaxis_transform(), ha="center")
    for m in msgs:
        if m["type"] == "switch":
            ax[0].axvline(m["avail"], color="red", lw=1)
    if path:
        marks = path.with_name(path.stem + "_marks.csv")
        if marks.exists():
            with open(marks) as fh:
                for r in csv.DictReader(fh):
                    ax[0].axvline(float(r["t_s"]), color="blue", ls="--")
    ax[0].set_title(f"{title}\ncolor = final segments | red = live decision | blue dashed = BOOT mark")

    et = [e["t"] for e in events]
    ax[1].plot(et, [e["level_db"] for e in events])
    if clf.gate_rms:
        ax[1].axhline(20 * np.log10(clf.gate_rms), color="red", ls=":", label="gate")
        ax[1].legend(loc="upper right")
    ax[1].set_ylabel("level dB")

    ax[2].step(et, [e["raw"] + 1 if e["raw"] >= 0 else 0 for e in events], where="mid", label="raw")
    ax[2].step(et, [(e["tissue"] + 1) if e["tissue"] is not None else 0 for e in events],
               where="mid", label="smoothed")
    ax[2].set_ylabel("tissue no.")
    ax[2].legend(loc="upper right")

    names = ["D1 4-8k", "D2 2-4k", "D3 1-2k", "D4 .5-1k", "0-125", "125-250", "250-375",
             "375-500", "entropy", "kurt D4", "kurt low"]
    idx = FILTERS["feat_idx"] or list(range(11))
    F = np.array(clf.X).T
    z = (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-9)
    ax[3].imshow(z, aspect="auto", origin="lower", interpolation="nearest", vmin=-2, vmax=2,
                 extent=[clf.T[0], clf.T[-1], -.5, len(idx) - .5])
    ax[3].set_yticks(range(len(idx)), [names[i] for i in idx], fontsize=8)
    ax[3].set_xlabel("time (s)   [features: yellow = high, purple = low]")
    fig.tight_layout()


def main():
    if sys.argv[1:2] == ["verify"]:
        P = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "recordings"
        files = sorted(w for w in P.glob("*.wav") if not w.stem.endswith("_ref")) if P.is_dir() else [P]
        if not files or not files[0].exists(): sys.exit(f"no recording found: {P}")
        for f in files: verify(f)
        return
    x, fs, path, title = get_signal()
    clf, events, msgs = analyse(x, fs, path)
    if not events:
        sys.exit("Recording is too short")
    segs = M.clean_segments(clf.segments(), MIN_DUR_S)
    print(f"\n{title}: {len(x) / fs:.1f} s | clusters = {clf.cl.k}")
    for n, (lab, a, b, d) in enumerate(segs, 1):
        print(f"  seg {n}: {tname(lab + 1)}   {a:.2f} -> {b:.2f} s  ({d:.2f} s)")
    plot_wavelets()
    plot_window(x, fs)
    plot_segments(x, fs, clf, events, msgs, segs, path, title)
    plt.show()


if __name__ == "__main__":
    main()

"""needle_live.py - live tissue / material classifier for the needle piezo.  ONE file, nothing else needed.

    pip install numpy scipy matplotlib pyserial
    python needle_live.py                     # live from the ESP32-S3 SuperMini (needle_usb_v6.ino)
    python needle_live.py --demo              # try the screen without the board (simulated paper / leather)
    python needle_live.py recordings/x.wav    # replay a recording as if it was live

HOW TO USE IT
  1. Start it and hold the needle STILL in the air for 1 second (it measures the noise).
  2. TEACH:  press 1 and scratch PAPER   until the bar is full (6 s of real contact: slow, fast, light, hard).
             press 2 and scratch LEATHER the same way.   (3 ... 8 for more)
  3. Scratch anything: the big tile shows what it is, normally in 0.1 - 0.2 s.
  The teaching is saved in needle_tissues.npz and loaded next time.  Press the same number again to add more examples.
  Teach nothing and it runs in AUTO mode: it finds tissues by itself (TISSUE 1, 2, 3 ...), which is less accurate.

KEYS    1-8 teach     0 = measure the noise again (needle still)     R = forget everything taught
        SPACE (or the BOOT button) = mark     Q = stop and save
"""
import argparse, csv, os, queue, struct, sys, threading, time, wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

# ===================== SETTINGS (edit here, then just press Run) =====================
NAMES     = ["PAPER", "LEATHER", "RUBBER", "SILICONE", "SKIN", "FABRIC", "PLASTIC", "WOOD"]   # keys 1 ... 8
PORT      = None      # None = find the SuperMini by itself, or for example "COM5"
TEACH_SEC = 6.0       # seconds of real contact for one teaching
SAVE_WAV  = True      # save the raw 80 kHz sound + the labels in recordings/
SHOW_SEC  = 20.0      # seconds visible in the live plot
STEADY    = 0.95      # how sure it must be before it changes the name (0.90 = faster, 0.98 = calmer)
# =====================================================================================

HERE = Path(__file__).resolve().parent
PROFILE = HERE / "needle_tissues.npz"
HOP = 0.010                                  # one decision every 10 ms
NONE, WAIT, OTHER = -2, -1, 99               # states that are not a tissue: no contact / listening / unlike anything taught
AUTO0 = 100                                  # auto tissues are 100, 101, ...


# =====================================================================================
#  1. SIGNAL -> FEATURES
# =====================================================================================
class Features:
    """sound -> every 10 ms the power in ~24 log-spaced bands, 120 Hz ... 36 kHz (all the board sends, not only < 7 kHz)"""
    def __init__(s, fs, nb=24, f_lo=120.0):
        s.fs, s.hop = fs, int(round(fs * HOP))
        s.n = 1 << int(np.ceil(np.log2(fs * 0.020)))
        s.win = np.hanning(s.n); s.win /= np.sqrt(np.sum(s.win ** 2) * s.n / 2)
        f = np.fft.rfftfreq(s.n, 1 / fs)
        want = np.geomspace(f_lo, 0.45 * fs, nb + 1)
        e = [int(np.searchsorted(f, want[0]))]
        for w in want[1:]:
            k = int(np.searchsorted(f, w))
            if k - e[-1] >= 2: e.append(k)
        s.edges = np.array(e); s.nb = len(e) - 1
        s.buf = np.zeros(0)

    def feed(s, x):
        """-> (powers [k, bands], peak amplitude [k])"""
        s.buf = np.concatenate([s.buf, x]); k = (len(s.buf) - s.n) // s.hop + 1
        if k <= 0: return np.zeros((0, s.nb)), np.zeros(0)
        w = np.lib.stride_tricks.sliding_window_view(s.buf[:s.n + (k - 1) * s.hop], s.n)[::s.hop]
        w = w - w.mean(1, keepdims=True)
        P = np.abs(np.fft.rfft(w * s.win, axis=1)) ** 2
        c = np.concatenate([np.zeros((k, 1)), np.cumsum(P, 1)], 1)
        s.buf = s.buf[k * s.hop:]
        return c[:, s.edges[1:]] - c[:, s.edges[:-1]] + 1e-14, np.abs(w[:, -s.hop:]).max(1)


class Gate:
    """contact / no contact: every band against the noise measured while nothing touches the needle.
    fast test (one 10 ms frame) for normal scratching + slow test (150 ms average) for very weak contact"""
    def __init__(s, nb, learn=100, on=5.0, off=3.0, slow_on=2.6, hang=3):
        s.learn, s.on, s.off, s.slow_min, s.hang, s.top = learn, on, off, slow_on, hang, max(4, nb // 3)
        s.relearn()

    def relearn(s):
        s.start, s.N, s.contact, s.quiet, s.last = [], None, False, 0, []
        s.score, s.slow, s.slow_on, s.low = 0.0, 0.0, s.slow_min, []

    def _top(s, p): return float(np.sort(10 * np.log10(p / s.N))[-s.top:].mean())

    def update(s, p):
        s.last = (s.last + [p])[-15:]
        if s.N is None:
            s.start.append(p)
            if len(s.start) >= s.learn:
                a = np.array(s.start); lv = np.log(a).mean(1)
                s.N = a[lv <= np.quantile(lv, .7)].mean(0)                     # skips a tap or an early touch
                sm = [s._top(a[k:k + 15].mean(0)) for k in range(0, len(a) - 15, 5)]
                s.slow_on = float(np.clip(np.median(sm) + 1.6, s.slow_min, 4.0)); s.start = []
            return False
        s.score, s.slow = s._top(p), s._top(np.mean(s.last, 0))
        fast = s.score > (s.off if s.contact else s.on)
        lim = s.slow_on - (.6 if s.contact else 0)
        weak = lim < s.slow < 9.0 and len(s.last) == 15 and min(s._top(np.mean(s.last[:7], 0)), s._top(np.mean(s.last[7:], 0))) > lim - .3   # in both halves: not the tail of a loud stroke
        if fast or weak: s.quiet, s.contact = 0, True
        else:
            s.quiet += 1; s.contact = s.contact and s.quiet < s.hang
        if not s.contact:                                                      # follow slow changes of the noise
            m = np.mean(s.last, 0)
            s.N = s.N * np.exp(np.clip(np.log(m / s.N), -1, 1) * np.where(m < s.N, .02, .001))
        s.low.append(p)
        if len(s.low) >= 100:                                                  # noise was learned while touching -> repair
            m = np.mean(np.array(s.low[-30:]), 0); s.low = []
            if np.median(10 * np.log10(m / s.N)) < -3: s.N = m
        return bool(fast or weak)


class Shape:
    """last 50 ms of contact -> shape of the spectrum in dB, without the loudness (pressure must not matter)"""
    def __init__(s, W=5, minw=3): s.W, s.minw, s.b = W, minw, []
    def reset(s): s.b = []
    def push(s, p, N):
        s.b = (s.b + [p])[-s.W:]
        if len(s.b) < s.minw: return None
        L = 10 * np.log10(np.maximum(np.mean(s.b, 0) - N, .3 * N))
        return L - L.mean()


# =====================================================================================
#  2. CLASSIFIER
# =====================================================================================
class Model:
    """one heavy-tailed Gaussian per tissue; each tissue has its own spread, shrunk to the common one"""
    def __init__(s, D, base_sd=2.0, tilt_sd=2.0, kappa=25, corr=8.0, nu=4.0):
        s.D, s.kappa, s.corr, s.nu, s.X, s.g, s.ids, s.thr = D, kappa, corr, nu, {}, {}, [], {}
        x = np.linspace(-1, 1, D); T = np.stack([x, x ** 2 - np.mean(x ** 2)])
        d = np.abs(np.subtract.outer(np.arange(D), np.arange(D)))
        s.prior = base_sd ** 2 * np.eye(D) + tilt_sd ** 2 * np.exp(-(d / 3.) ** 2) + T.T @ T * tilt_sd ** 2

    def _gauss(s, X):
        """{tissue: (mean, inverse covariance, log-norm)}"""
        S, ne = {}, {}
        for c, x in X.items():
            ne[c] = max(1., len(x) / s.corr); S[c] = np.cov(x.T, bias=True) if len(x) > 2 else np.zeros((s.D, s.D))
        pool = (sum(ne[c] * S[c] for c in X) + 15 * s.prior) / (sum(ne.values()) + 15)
        g = {}
        for c, x in X.items():
            C = (ne[c] * S[c] + s.kappa * pool) / (ne[c] + s.kappa) + .3 * np.eye(s.D)
            g[c] = (x.mean(0), np.linalg.inv(C), -.5 * np.linalg.slogdet(C)[1])
        return g

    def fit(s): s.ids = sorted(s.X); s.g = s._gauss(s.X) if s.X else {}

    def dist(s, V, c, g=None):
        m, W, _ = (g or s.g)[c]; E = np.atleast_2d(V) - m
        return np.log1p(np.einsum("ij,jk,ik->i", E, W, E) / s.nu)

    def loglik(s, V, g=None):
        """[n, tissues]"""
        g = g or s.g
        return np.stack([g[c][2] - .5 * (s.nu + s.D) * s.dist(V, c, g) for c in sorted(g)], 1)

    def check(s, run=25, factor=1.35):
        """hold out blocks of the teaching data: (a) how far may a tissue be from itself -> 'unlike anything taught' limit
        (b) how well are the taught tissues separated -> {(a, b): share of correct 0.25 s decisions}"""
        far, dec = {c: [] for c in s.X}, {c: [] for c in s.X}
        B = 4
        for b in range(B):
            tr, te = {}, {}
            for c, x in s.X.items():
                n = len(x); i, j = n * b // B, n * (b + 1) // B
                te[c] = x[i:j]; tr[c] = np.vstack([x[:i], x[j:]])
            g = s._gauss(tr)
            for c, x in te.items():
                r = min(run, len(x)); box = np.ones(r) / r
                far[c].append(np.convolve(s.dist(x, c, g), box, "valid").max())
                ll = s.loglik(x, g); dec[c].append(np.stack([np.convolve(ll[:, k], box, "valid") for k in range(ll.shape[1])], 1))
        s.thr = {c: float(np.mean(sorted(v)[-2:])) * factor for c, v in far.items()}
        ids, pairs = sorted(s.X), {}
        for i, a in enumerate(ids):
            for k in range(i + 1, len(ids)):
                A, C = np.vstack(dec[a]), np.vstack(dec[ids[k]])
                pairs[a, ids[k]] = float(.5 * np.mean(A[:, i] > A[:, k]) + .5 * np.mean(C[:, k] > C[:, i]))
        return pairs


class Decider:
    """evidence of every 10 ms is added up; the name changes only when one tissue is really sure"""
    def __init__(s, temp=.05, switch=.001, p_on=STEADY, clip=6.): s.temp, s.sw, s.p_on, s.clip, s.p, s.cur = temp, switch, p_on, clip, None, None
    def clear(s): s.p, s.cur = None, None
    def lift(s, rate=.06):
        if s.p is not None: s.p = (1 - rate) * s.p + rate / len(s.p)            # needle lifted: slowly forget
    def step(s, ll):
        n = len(ll)
        if s.p is None or len(s.p) != n: s.p, s.cur = np.full(n, 1 / n), None
        q = ((1 - s.sw) * s.p + s.sw / n) * np.exp(np.clip(s.temp * (ll - ll.max()), -s.clip, 0))
        s.p = q / q.sum(); k = int(s.p.argmax())
        if s.p[k] > s.p_on: s.cur = k
        return s.cur


class Taught:
    """tissues the user has taught"""
    RUN = 25
    def __init__(s, D): s.M, s.sh, s.dec, s.R, s.unk, s.pairs = Model(D), Shape(), Decider(), [], False, {}
    def ready(s): return len(s.M.ids) > 0
    def ids(s): return s.M.ids
    def teach(s, c, X):
        s.M.X[c] = np.vstack([s.M.X[c], X])[-6000:] if c in s.M.X else np.asarray(X)
        s.refit()
    def refit(s): s.M.fit(); s.pairs = s.M.check() if s.M.X else {}; s.dec.clear(); s.R = []; s.unk = False
    def lift(s): s.sh.reset(); s.dec.lift()
    def step(s, p, N):
        v = s.sh.push(p, N)
        if v is None: return WAIT if s.dec.cur is None else OTHER if s.unk else s.M.ids[s.dec.cur]
        k = s.dec.step(s.M.loglik(v)[0])
        s.R = (s.R + [[s.M.dist(v, c)[0] / s.M.thr[c] for c in s.M.ids]])[-s.RUN:]
        if len(s.R) >= s.RUN:
            far = np.mean(np.min(s.R, 1)); s.unk = far > (.85 if s.unk else 1.0)
        if len(s.M.ids) == 1 and len(s.R) < s.RUN: return WAIT                  # only one taught: wait for the "is it that?" test
        return WAIT if k is None else OTHER if s.unk else s.M.ids[k]
    def probs(s): return dict(zip(s.M.ids, s.dec.p)) if s.dec.p is not None else {}


class Auto:
    """nothing taught: a sound unlike every known tissue for 0.3 s becomes a new tissue"""
    def __init__(s, D, run=30, thr=2.4, hold=30, init=100, merge=.85, kmax=8):
        s.M, s.sh, s.dec, s.V = Model(D), Shape(), Decider(), []
        s.run, s.thr, s.hold, s.init, s.merge, s.kmax = run, thr, hold, init, merge, kmax
        s.far = s.cnt = s.next = 0; s.cur = WAIT; s.map = {}
    def ids(s): return s.M.ids
    def lift(s): s.sh.reset(); s.dec.lift()
    def _birth(s, X):
        s.cur = s.next; s.M.X[s.next] = np.array(X); s.next += 1; s.M.fit(); s.dec.clear(); s.far = 0
    def step(s, p, N):
        v = s.sh.push(p, N)
        if v is None: return s.cur if s.cur >= 0 else 0
        s.V = (s.V + [v])[-max(s.run, s.init):]
        if not s.M.X:
            if len(s.V) >= s.init: s._birth(s.V)
            return 0                                                           # the first contact is tissue 1
        V = np.array(s.V[-s.run:]); d = [s.M.dist(V, c).mean() for c in s.M.ids]; j = int(np.argmin(d))
        s.far = s.far + 1 if d[j] > s.thr else 0
        if s.far >= s.hold and len(s.M.X) < s.kmax:
            s._birth(s.V[-(s.hold + s.run // 3):]); return s.cur
        if len(s.M.ids) > 1:
            k = s.dec.step(s.M.loglik(v)[0])
            if k is not None: s.cur = s.M.ids[k]
        else: s.cur = s.M.ids[0]
        if s.far == 0 and d[s.M.ids.index(s.cur)] < .92 * s.thr:                # surely this tissue: keep learning it
            s.M.X[s.cur] = np.vstack([s.M.X[s.cur], v[None]])[-900:]; s.cnt += 1
            if s.cnt % 40 == 0: s.M.fit(); s._merge()
        return s.cur
    def _merge(s):
        """two tissues that turned out to be the same become one again"""
        for a in list(s.M.ids):
            for b in list(s.M.ids):
                if a < b and a in s.M.X and b in s.M.X and len(s.M.X[b]) > 60 \
                   and s.M.dist(s.M.X[b][-200:], a).mean() < s.merge * s.thr and s.M.dist(s.M.X[a][-200:], b).mean() < s.merge * s.thr:
                    s.M.X[a] = np.vstack([s.M.X.pop(b), s.M.X[a]])[-900:]; s.map[b] = a
                    if s.cur == b: s.cur = a
                    s.M.fit(); s.dec.clear()
    def probs(s): return dict(zip(s.M.ids, s.dec.p)) if s.dec.p is not None and len(s.dec.p) == len(s.M.ids) else ({s.cur: 1.0} if s.cur >= 0 else {})


class Engine:
    """sound in, one state per 10 ms out.  No screen, no files: the same code runs live, in replay and in the tests."""
    def __init__(s, fs, teach_sec=TEACH_SEC):
        s.fs, s.fe = fs, Features(fs); s.gate = Gate(s.fe.nb)
        s.taught, s.auto = Taught(s.fe.nb), Auto(s.fe.nb)
        s.teach_frames = int(teach_sec / HOP); s.n = 0
        s.state, s.teaching, s.tX, s.tsh, s.t_teach = NONE, None, [], Shape(), 0
        s.snr = deque(maxlen=300); s.clip = deque(maxlen=300); s.news = []
        s.states, s.levels, s.teach_log = [], [], []

    def t(s): return s.n * HOP
    def calibrating(s): return s.gate.N is None
    def progress(s): return len(s.tX) / s.teach_frames
    def recalibrate(s): s.gate.relearn(); s.lift()
    def lift(s): s.taught.lift(); s.auto.lift(); s.tsh.reset()

    def start_teach(s, c):
        if s.teaching == c: s.end_teach(); return
        if s.teaching is not None: s.end_teach()
        s.teaching, s.tX, s.t_teach = c, [], s.n; s.tsh.reset()

    def end_teach(s):
        c, X = s.teaching, s.tX; s.teaching, s.tX = None, []
        if c is None: return
        if len(X) < 100: s.news.append(("short", c)); return
        s.taught.teach(c, np.array(X)); s.news.append(("learned", c)); s.lift()

    def forget(s): s.taught, s.auto, s.teaching, s.tX = Taught(s.fe.nb), Auto(s.fe.nb), None, []

    def feed(s, x):
        P, pk = s.fe.feed(x)
        for p, a in zip(P, pk):
            con = s.gate.update(p); s.n += 1; st = NONE
            if con:
                N = s.gate.N; s.snr.append(s.gate.score); s.clip.append(a > .88)
                if s.teaching is not None:
                    v = s.tsh.push(p, N)
                    if v is not None: s.tX.append(v)
                    st = s.teaching
                    if len(s.tX) >= s.teach_frames: s.end_teach()
                elif s.taught.ready(): st = s.taught.step(p, N)
                else: st = AUTO0 + s.auto.step(p, N)
            elif s.state != NONE: s.lift()
            else: s.taught.dec.lift(); s.auto.dec.lift()
            if s.teaching is not None and s.n - s.t_teach > 6000: s.end_teach()   # forgotten for 60 s
            s.state = st; s.states.append(st); s.levels.append(a); s.teach_log.append(s.teaching is not None)

    def final_states(s):
        """for the picture and the file: merged auto tissues renamed, blips under 0.15 s removed"""
        o = np.array(s.states, int)
        for _ in range(8): o = np.array([AUTO0 + s.auto.map.get(q - AUTO0, q - AUTO0) if q >= AUTO0 else q for q in o], int)
        i = np.where(o != NONE)[0]
        if not len(i): return o
        c = o[i].copy(); cut = np.r_[0, np.where(np.diff(c) != 0)[0] + 1, len(c)]
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a < 15 and a > 0: c[a:b] = c[a - 1]
            elif c[a] == WAIT and b < len(c): c[a:b] = c[b]                    # "listening ..." belongs to what follows
        o[i] = c; return o


# =====================================================================================
#  3. SOUND SOURCES
# =====================================================================================
class Board:
    """ESP32-S3 SuperMini with needle_usb_v6.ino.  Finds the port, reconnects by itself, never stops the program."""
    HDR = struct.Struct("<4sIIBBBB")           # 'NDL1', seq, fs, fmt, nch, trig, adc-overflow counter
    live = True
    def __init__(s, port=None):
        s.want, s.s, s.fs, s.q, s.stop_flag = port, None, None, queue.Queue(maxsize=2000), False
        s.status, s.lost, s.seq, s.rest, s.mark, s.marks, s.frames = "looking for the board ...", 0, None, None, False, 0, 0
        s.t_last = time.time(); s.done = False; s.flat = False
    def start(s): threading.Thread(target=s._run, daemon=True).start(); threading.Thread(target=s._hello, daemon=True).start()
    def close(s):
        s.stop_flag = True; time.sleep(.1)
        try: s.s.close()
        except Exception: pass
    def _hello(s):                             # the board streams only while it hears this
        while not s.stop_flag:
            try: s.s.write(b"hello\n")
            except Exception: pass
            time.sleep(.5)
    def _open(s):
        import serial
        from serial.tools import list_ports
        while not s.stop_flag:
            ports = list(list_ports.comports()); name = s.want or next((p.device for p in ports if p.vid == 0x303A), None)
            if name is None: s.status = "board not found - plug in the USB cable  (ports: " + (", ".join(p.device for p in ports) or "none") + ")"
            else:
                try:
                    c = serial.Serial(); c.port, c.baudrate, c.timeout, c.write_timeout = name, 115200, .05, .5
                    c.dtr = c.rts = False; c.open(); s.s = c; s.status = f"connected to {name}, waiting for data ..."; s.t_last = time.time(); return
                except Exception as e:
                    s.status = f"{name} is busy - close the Arduino Serial Monitor and other programs  ({str(e)[:60]})"
            time.sleep(1.0)
    def _run(s):
        buf = bytearray(); s._open()
        while not s.stop_flag:
            try: data = s.s.read(max(1, s.s.in_waiting))
            except Exception:
                if s.stop_flag: return
                s.status = "USB link lost - reconnecting ..."; buf.clear(); s.seq = None
                try: s.s.close()
                except Exception: pass
                time.sleep(.5); s._open(); continue
            buf += data
            if not data and time.time() - s.t_last > 3: s.status = "connected, but no data - upload needle_usb_v6.ino, then press RESET on the board"
            while True:
                i = buf.find(b"NDL1")
                if i < 0:
                    del buf[:-5]; break
                if i < 2:
                    del buf[:i + 1]; continue
                n = buf[i - 2] | buf[i - 1] << 8
                if not s.HDR.size < n <= 8192 or n % 2:
                    del buf[:i + 1]; continue
                if len(buf) < i + n:
                    if i > 2: del buf[:i - 2]
                    break
                pkt = bytes(buf[i:i + n]); del buf[:i + n]; s._frame(pkt)
    def _frame(s, pkt):
        _, seq, fs, fmt, nch, trig, _ = s.HDR.unpack_from(pkt)
        if fmt != 1 or nch != 1 or not 8000 <= fs <= 200000: return
        c = np.frombuffer(pkt[s.HDR.size:], "<u2").astype(float)
        if s.fs is None: s.fs = int(fs)
        if s.seq is not None and 0 < (seq - s.seq - 1) & 0xFFFFFFFF < 100000: s.lost += (seq - s.seq - 1) & 0xFFFFFFFF
        s.seq = seq; s.frames += 1; s.t_last = time.time(); s.status = ""
        s.flat = c.max() - c.min() < 1 or c.mean() < 40 or c.mean() > 4055
        m = bool(trig & 1); s.marks += m and not s.mark; s.mark = m
        if s.rest is None: s.rest = float(np.median(c))
        s.rest += (c.mean() - s.rest) * .004
        try: s.q.put_nowait((c - s.rest) / 2048)
        except queue.Full: s.lost += 1


class Player:
    """a wav file (or any array) at real speed"""
    live = False
    def __init__(s, x, fs, name, speed=1.0):
        s.x, s.fs, s.speed, s.q, s.stop_flag = x, int(fs), speed, queue.Queue(maxsize=2000), False
        s.status, s.lost, s.marks, s.done, s.flat, s.t_last = "", 0, 0, False, False, time.time()
    @classmethod
    def wav(cls, path, speed):
        with wave.open(str(path)) as w:
            n, ch, sw, fs = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate(); d = w.readframes(n)
        if sw == 2: x = np.frombuffer(d, "<i2") / 32768
        elif sw == 4: x = np.frombuffer(d, "<i4") / 2 ** 31
        elif sw == 1: x = (np.frombuffer(d, np.uint8) - 128.) / 128
        else: sys.exit(f"{path}: {8*sw}-bit wav is not supported, save it as 16-bit")
        x = x[:len(x) // ch * ch].reshape(-1, ch)[:, 0]
        return cls(x - np.median(x), fs, Path(path).name, speed)
    def start(s): threading.Thread(target=s._run, daemon=True).start()
    def close(s): s.stop_flag = True
    def _run(s):
        b = max(1, s.fs // 200); t0 = time.time()
        for i in range(0, len(s.x), b):
            if s.stop_flag: return
            while (i / s.fs) / s.speed > time.time() - t0 and not s.stop_flag: time.sleep(.002)
            s.q.put(s.x[i:i + b])
        s.done = True


def demo_signal(fs=80000, sec=(9, 9, 5, 5, 5, 5), seed=3):
    """simulated scratching: paper = bright hiss, leather = dull crackle.  Only to try the screen."""
    from scipy.signal import butter, sosfilt
    r = np.random.default_rng(seed); out = [np.zeros(2 * fs)]
    bp = lambda lo, hi, x: sosfilt(butter(2, [lo, hi], "bandpass", fs=fs, output="sos"), x)
    for k, d in enumerate(sec):
        n = 0
        while n < d * fs:
            L = int(r.uniform(.35, 1.0) * fs); v = r.uniform(.8, 1.25)
            if k % 2 == 0: y = bp(1500 * v, 9000 * v, r.standard_normal(L)) + .5 * bp(12000, 25000, r.standard_normal(L))
            else:
                e = np.zeros(L); c = r.poisson(500 * v * L / fs); e[r.integers(0, L, c)] = r.lognormal(0, .7, c) * r.choice([-1, 1], c)
                y = bp(300 * v, 2200 * v, e)
            a = np.minimum(1, np.minimum(np.arange(L), L - np.arange(L)) / (.02 * fs))
            y = y / y.std() * .05 * 10 ** (r.uniform(-6, 6) / 20) * a; g = np.zeros(int(r.uniform(.08, .3) * fs)); out += [y, g]; n += L + len(g)
    x = np.concatenate(out); return x + .0012 * r.standard_normal(len(x)) + .002 * np.sin(2 * np.pi * 50 * np.arange(len(x)) / fs)


# =====================================================================================
#  4. WORKER: source -> engine -> files
# =====================================================================================
class Worker:
    def __init__(s, src, save, names):
        s.src, s.save, s.names, s.E, s.cmd, s.stop, s.lock = src, save, names, None, queue.Queue(), False, threading.Lock()
        s.msg, s.msg_t, s.marks, s._bm, s.wav, s.wbuf, s.base, s.error = "", 0, [], 0, None, [], None, ""
        s.th = threading.Thread(target=s._guard, daemon=True)
    def say(s, m): s.msg, s.msg_t = m, time.time(); print("  ", m, flush=True)
    def name(s, st):
        if st == NONE: return "NO CONTACT"
        if st == WAIT: return "LISTENING"
        if st == OTHER: return "UNKNOWN"
        return f"TISSUE {st - AUTO0 + 1}" if st >= AUTO0 else s.names[st]
    def start(s): s.src.start(); s.th.start()
    def _guard(s):
        while not s.stop:
            try: s._run(); return
            except Exception as e:                                             # never die silently in front of the user
                import traceback; s.error = f"{type(e).__name__}: {e}"; traceback.print_exc(); time.sleep(.2)
    def _setup(s):
        s.E = Engine(s.src.fs); s._load()
        if s.save:
            try:
                d = Path.cwd() / "recordings"; d.mkdir(exist_ok=True); s.base = d / f"live_{datetime.now():%Y%m%d_%H%M%S}"
                s.wav = wave.open(str(s.base) + ".wav", "wb"); s.wav.setnchannels(1); s.wav.setsampwidth(2); s.wav.setframerate(s.src.fs)
            except OSError as e: s.wav = None; s.say(f"cannot save here ({e}) - continuing without a recording")
    def _run(s):
        while not s.stop:
            try: x = [s.src.q.get(timeout=.1)]
            except queue.Empty: s._commands(); continue
            while not s.src.q.empty() and len(x) < 100: x.append(s.src.q.get_nowait())
            if s.E is None: s._setup()
            x = np.concatenate(x)
            with s.lock: s.E.feed(x)
            if s.wav:
                s.wbuf.append(x)
                if sum(map(len, s.wbuf)) > s.src.fs // 2: s._flush()
            while s._bm < s.src.marks: s._bm += 1; s.mark()
            s._commands()
    def _flush(s):
        try: s.wav.writeframes((np.clip(np.concatenate(s.wbuf), -1, 1) * 32767).astype("<i2").tobytes())
        except (OSError, ValueError) as e: s.wav = None; s.say(f"recording stopped: {e}")
        s.wbuf = []
    def mark(s):
        if s.E: s.marks.append(s.E.t()); s.say(f"mark {len(s.marks)} at {s.E.t():.2f} s")
    def _commands(s):
        E = s.E
        while not s.cmd.empty():
            c = s.cmd.get()
            if E is None: s.say("wait until the sound arrives"); continue
            if c == "mark": s.mark()
            elif c == "quiet": E.recalibrate(); s.say("measuring the noise: keep the needle STILL in the air")
            elif c == "forget":
                with s.lock: E.forget()
                try:
                    if PROFILE.exists(): os.replace(PROFILE, PROFILE.with_suffix(".old.npz"))
                except OSError: pass
                s.say("everything taught is forgotten -> AUTO mode")
            elif isinstance(c, int):
                with s.lock: E.start_teach(c)
                if E.teaching == c: s.say(f"TEACHING {s.names[c]}: scratch it slow, fast, light and hard")
        if E:
            while E.news:
                k, c = E.news.pop(0)
                if k == "short": s.say(f"too little contact, {s.names[c]} was NOT learned - press {c+1} and scratch again")
                else:
                    s._save_profile(); bad = [(a, b, p) for (a, b), p in E.taught.pairs.items() if p < .9]
                    if bad: a, b, p = min(bad, key=lambda q: q[2]); s.say(f"{s.names[c]} learned, but {s.names[a]} and {s.names[b]} sound almost the same ({100*p:.0f}% separable)")
                    elif E.taught.pairs: s.say(f"{s.names[c]} learned - tissues are {100*min(E.taught.pairs.values()):.0f}% separable")
                    else: s.say(f"{s.names[c]} learned - now teach a second tissue")
    def _save_profile(s):
        T = s.E.taught.M
        try:
            np.savez(PROFILE, fs=s.src.fs, nb=s.E.fe.nb, ids=np.array(T.ids), names=np.array([s.names[c] for c in T.ids]), **{f"x{c}": T.X[c].astype(np.float32) for c in T.ids})
        except OSError as e: s.say(f"could not save the teaching: {e}")
    def _load(s):
        if not PROFILE.exists(): return
        try:
            with np.load(PROFILE, allow_pickle=False) as z:
                if int(z["fs"]) != s.src.fs or int(z["nb"]) != s.E.fe.nb: s.say(f"saved teaching is for {int(z['fs'])} Hz, this sound is {s.src.fs} Hz -> not used"); return
                for c, n in zip(z["ids"].tolist(), z["names"].tolist()): s.E.taught.M.X[int(c)] = z[f"x{c}"].astype(float); s.names[int(c)] = str(n)
            s.E.taught.refit(); s.say("loaded the saved teaching: " + ", ".join(s.names[c] for c in s.E.taught.ids()) + "   (R = forget it)")
        except Exception as e: s.say(f"the saved teaching could not be read ({e}) -> starting fresh"); s.E.taught = Taught(s.E.fe.nb)
    def finish(s):
        """stop, save, return the segments [(start, end, name)]"""
        s.stop = True; s.src.close(); s.th.join(timeout=3)
        if s.E is None: return []
        if s.wav:
            if s.wbuf: s._flush()
            if s.wav: s.wav.close()
        o = s.E.final_states(); seg = []; teach = np.array(s.E.teach_log, bool)
        for i in np.where(o != NONE)[0]:
            if seg and seg[-1][2] == o[i] and seg[-1][3] == teach[i] and i - seg[-1][1] < 100: seg[-1][1] = i
            else: seg.append([i, i, o[i], teach[i]])
        seg = [(a * HOP, (b + 1) * HOP, s.name(c) + (" (teaching)" if q else ""), c) for a, b, c, q in seg if b - a >= 9]
        try: s._picture(seg) if s.base else None
        except Exception as e: print(f"   picture not saved: {e}")
        if s.base:
            with open(str(s.base) + "_segments.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["start_s", "end_s", "tissue"]); w.writerows([(f"{a:.2f}", f"{b:.2f}", n) for a, b, n, _ in seg]); w.writerows([(f"{m:.2f}", "", "MARK") for m in s.marks])
        return seg


    def _picture(s, seg):
        from matplotlib.figure import Figure
        from matplotlib.patches import Patch
        A = np.array(s.E.levels); k = max(1, len(A) // 3000); A = A[:len(A) // k * k].reshape(-1, k).max(1); t = np.arange(len(A)) * k * HOP
        f = Figure(figsize=(16, 4.5), facecolor=BG); a = f.add_axes([.03, .12, .94, .74], facecolor=CARD); used = {}
        for x, y, n, c in seg: a.axvspan(x, y, color=color(c), alpha=.8 if "teach" not in n else .35, lw=0); used.setdefault(n, Patch(color=color(c), alpha=.8 if "teach" not in n else .35))
        a.fill_between(t, -A, A, color=INK, lw=0); a.set_xlim(0, max(.1, len(s.E.levels) * HOP)); a.set_yticks([]); a.tick_params(colors=INK2); a.set_xlabel("seconds", color=INK2)
        for m in s.marks: a.axvline(m, color=WARN, lw=1.5, ls="--")
        if used: f.legend(used.values(), used.keys(), loc="upper right", ncol=8, frameon=False, labelcolor=INK, fontsize=10)
        f.text(.03, .92, s.base.name, color=INK, fontsize=12, weight="bold"); f.savefig(str(s.base) + "_classes.png", dpi=130, facecolor=BG)


# =====================================================================================
#  5. SCREEN
# =====================================================================================
BG, CARD, INK, INK2, OFF = "#191919", "#242424", "#efefef", "#9c9c9c", "#383838"
COL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
WARN = "#fab219"

def color(st):
    if st == NONE: return CARD
    if st in (WAIT, OTHER): return "#6b6b6b"
    return COL[(st - AUTO0 if st >= AUTO0 else st) % 8]

class Screen:
    def __init__(s, wk, title):
        import matplotlib as mpl
        for k in [k for k in mpl.rcParams if k.startswith("keymap.")]: mpl.rcParams[k] = []      # our keys, not matplotlib's
        mpl.rcParams["toolbar"] = "None"
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_rgb
        from matplotlib.widgets import Button
        s.plt, s.rgb, s.wk, s.closed = plt, to_rgb, wk, False
        s.fig = f = plt.figure("needle live", figsize=(13, 7.6), facecolor=BG);
        f.text(.03, .955, "NEEDLE LIVE", color=INK, fontsize=15, weight="bold"); s.src_txt = f.text(.97, .957, title, color=INK2, fontsize=10, ha="right")
        def card(r):
            a = f.add_axes(r, facecolor=CARD); a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]; return a
        s.now = card([.03, .62, .44, .30]); s.now.set_xlim(0, 1); s.now.set_ylim(0, 1)
        s.stripe = s.now.axvspan(0, .025, color=OFF, lw=0)
        s.big = s.now.text(.07, .56, "", color=INK, fontsize=40, weight="bold", va="center"); s.sub = s.now.text(.07, .20, "", color=INK2, fontsize=12, va="center")
        s.prog = s.now.axvspan(0, 0, ymin=0, ymax=.04, color=INK, lw=0)
        s.pb = card([.49, .62, .48, .30]); s.pb.set_xlim(-.36, 1.12); s.pb.set_ylim(8 - .4, -1.6)
        s.pb.text(-.34, -1.0, "HOW SURE", color=INK2, fontsize=9, va="center"); s.sig = s.pb.text(1.10, -1.0, "", color=INK2, fontsize=9, ha="right", va="center")
        s.bars = [s.pb.barh(i, 0, height=.55, color=COL[i])[0] for i in range(8)]
        s.bn = [s.pb.text(-.34, i, "", color=INK, fontsize=10.5, va="center") for i in range(8)]; s.bv = [s.pb.text(0, i, "", color=INK2, fontsize=9.5, va="center") for i in range(8)]
        s.nshow = int(SHOW_SEC / HOP)
        s.live = f.add_axes([.03, .285, .94, .27], facecolor=CARD); s.live.set_xlim(-SHOW_SEC, 0); s.live.set_ylim(-1, 1); s.live.set_yticks([])
        s.live.set_title(f"LAST {SHOW_SEC:.0f} SECONDS", color=INK2, fontsize=9, loc="left"); s.live.tick_params(colors=INK2, labelsize=8.5, length=0); [q.set_visible(False) for q in s.live.spines.values()]
        s.live.set_xticks(np.arange(-SHOW_SEC, 1, 5)); s.live.set_xticklabels([f"{int(v)} s" if v else "now" for v in np.arange(-SHOW_SEC, 1, 5)])
        s.im = s.live.imshow(np.zeros((1, s.nshow, 3)), extent=(-SHOW_SEC, 0, -1, 1), aspect="auto", interpolation="nearest", alpha=.75, zorder=1)
        s.line, = s.live.plot([], [], color=INK, lw=.7, zorder=3); s.lab = [s.live.text(0, .84, "", color=INK, fontsize=9.5, weight="bold", ha="center", va="center", zorder=4) for _ in range(16)]
        s.all = card([.03, .175, .94, .05]); s.all.set_title("WHOLE SESSION", color=INK2, fontsize=9, loc="left"); s.im2 = s.all.imshow(np.zeros((1, 1200, 3)), extent=(0, 1, 0, 1), aspect="auto", interpolation="nearest")
        s.all_t = f.text(.97, .232, "", color=INK2, fontsize=9, ha="right")
        s.msg = f.text(.03, .125, "", color=WARN, fontsize=10.5)
        s.btn = []
        labs = [(f"{i+1}  {wk.names[i]}", i) for i in range(8)] + [("0  QUIET", "quiet"), ("R  FORGET", "forget"), ("Q  STOP", "stop")]
        w = .94 / len(labs)
        for i, (t, c) in enumerate(labs):
            b = Button(f.add_axes([.03 + i * w, .035, w - .006, .06]), t, color=OFF, hovercolor="#505050"); b.label.set_color(INK); b.label.set_fontsize(8.5); b.on_clicked(lambda _, c=c: s.do(c)); s.btn.append(b)
        s.anim = [s.stripe, s.prog, s.big, s.sub, s.sig, *s.bars, *s.bn, *s.bv, s.im, s.line, *s.lab, s.im2, s.all_t, s.msg]   # redrawn every time
        s.bgd, s.fast, s.held, s.t_held = None, bool(getattr(f.canvas, "supports_blit", False)), NONE, 0
        if s.fast: [q.set_animated(True) for q in s.anim]; f.canvas.mpl_connect("draw_event", s._drawn)
        f.canvas.mpl_connect("key_press_event", s.key); f.canvas.mpl_connect("close_event", lambda _: setattr(s, "closed", True))

    def _drawn(s, _=None):
        s.bgd = s.fig.canvas.copy_from_bbox(s.fig.bbox); s._top_layer()
    def _top_layer(s):
        for q in s.anim: (q.axes or s.fig).draw_artist(q)
    def paint(s):
        if s.fast and s.bgd is not None: s.fig.canvas.restore_region(s.bgd); s._top_layer(); s.fig.canvas.blit(s.fig.bbox)
        else: s.fig.canvas.draw_idle()
        s.fig.canvas.flush_events()

    def do(s, c):
        if c == "stop": s.closed = True
        else: s.wk.cmd.put(c)
    def key(s, e):
        k = (e.key or "").lower()
        if k in "12345678" and len(k) == 1: s.do(int(k) - 1)
        elif k == "0": s.do("quiet")
        elif k == "r": s.do("forget")
        elif k in (" ", "space"): s.do("mark")
        elif k in ("q", "escape"): s.closed = True

    def set_now(s, big, sub, col, prog=0):
        s.big.set_text(big); s.big.set_fontsize(40 if len(big) < 12 else 30 if len(big) < 17 else 22); s.sub.set_text(sub); s.stripe.set_facecolor(col); s.prog.set_width(min(1, prog)); s.prog.set_facecolor(col)

    def warning(s):
        E, src = s.wk.E, s.wk.src
        if s.wk.error: return "internal error: " + s.wk.error
        if src.live and src.flat: return "NO PIEZO SIGNAL: check the amp wires (3V3, GND, OUT -> GPIO1)"
        if E is None or E.calibrating(): return ""
        if len(E.clip) > 100 and np.mean(E.clip) > .2: return "TOO LOUD: the signal hits the limit of the ADC. Turn the amplifier gain down or press less"
        if len(E.snr) >= 200 and np.median(E.snr) < 6: return f"WEAK SIGNAL: contact is only {np.median(E.snr):.0f} dB above the noise. Turn the amp gain up / fix the piezo firmly to the needle"
        if src.live and src.lost > 40 and src.lost > .01 * src.frames: return f"USB is losing data ({src.lost} frames): use another cable / port, no hub"
        return ""

    def update(s):
        wk, src = s.wk, s.wk.src; E = wk.E; warn = s.warning()
        s.msg.set_text(("! " + warn) if warn else wk.msg if time.time() - wk.msg_t < 12 else "SPACE = mark a crossing"); s.msg.set_color(WARN if warn else INK2)
        if E is None: s.set_now("NO BOARD" if src.live else "LOADING", src.status or "...", OFF); return
        with wk.lock:
            n = E.n; st, teach, prog = E.state, E.teaching, E.progress(); S = np.array(E.states[-s.nshow:], int); A = np.array(E.levels[-s.nshow:]); cal = E.calibrating(); snr = np.median(E.snr) if len(E.snr) > 20 else None
            C = E.taught if E.taught.ready() else E.auto; off = 0 if E.taught.ready() else AUTO0; P = {c + off: p for c, p in C.probs().items()}; ids = [c + off for c in C.ids()]
            step = max(1, n // 1200); allS = np.array(E.states[::step], int)
        if st == NONE and time.time() - s.t_held < .3 and teach is None: st = s.held     # a short lift must not make the name blink
        elif st not in (NONE, WAIT): s.held, s.t_held = st, time.time()
        if src.live and src.status: s.set_now("NO DATA", src.status, OFF)
        elif cal: s.set_now("KEEP STILL", "measuring the noise - the needle must not touch anything", WARN)
        elif teach is not None: s.set_now(f"TEACH {wk.names[teach]}", f"{prog*TEACH_SEC:.1f} of {TEACH_SEC:.0f} s of contact" + ("" if st != NONE else "   -  scratch it now"), COL[teach], prog)
        elif st == NONE: s.set_now("NO CONTACT", "teach: press 1 and scratch the first material, then 2 ..." if off else "ready", OFF)
        elif st == WAIT: s.set_now("LISTENING", "", color(st))
        elif st == OTHER: s.set_now("UNKNOWN", "unlike everything taught", color(st))
        else: s.set_now(wk.name(st), (f"{100*P.get(st, 1):.0f}% sure" + ("   -  AUTO mode, teach with 1, 2 ... for better accuracy" if off else "")), color(st))
        for i in range(8):
            on = i < len(ids); p = P.get(ids[i], 0) if on and st != NONE else 0
            s.bars[i].set_width(p); s.bn[i].set_text(wk.name(ids[i]) if on else ""); s.bv[i].set_text(f"{100*p:.0f}%" if on else ""); s.bv[i].set_x(p + .02)
            if on: s.bars[i].set_color(color(ids[i]))
        s.sig.set_text("" if snr is None else f"signal {snr:.0f} dB above the noise")
        m = len(S)
        if m:
            img = np.zeros((1, s.nshow, 3)); img[:] = s.rgb(CARD)
            for q in np.unique(S): img[0, s.nshow - m:][S == q] = s.rgb(color(q))
            s.im.set_data(img); g = .72 / max(.02, A.max()); x = -(m - np.arange(m)) * HOP
            s.line.set_data(np.repeat(x, 2), np.ravel(np.column_stack([A * g - .12, -A * g - .12])))
            i = np.where(S != NONE)[0]; seg = []
            for j in i:
                if seg and seg[-1][2] == S[j] and j - seg[-1][1] < 60: seg[-1][1] = j
                else: seg.append([j, j, S[j]])
            seg = [q for q in seg if q[1] - q[0] > .055 * s.nshow][-16:]
            for k, t in enumerate(s.lab):
                if k < len(seg): a, b, q = seg[k]; t.set_position(((a + b) / 2 * HOP - m * HOP, .84)); t.set_text(wk.name(q))
                else: t.set_text("")
            j = np.minimum(np.arange(1200) * len(allS) // 1200, len(allS) - 1); im = np.zeros((1, 1200, 3))
            for q in np.unique(allS): im[0][allS[j] == q] = s.rgb(color(q))
            s.im2.set_data(im); s.all_t.set_text(f"{n*HOP:.0f} s")

    def run(s):
        s.plt.show(block=False); end = None
        while not s.closed and s.plt.fignum_exists(s.fig.number):
            t = time.time(); s.update(); s.paint()
            if s.wk.src.done and s.wk.src.q.empty() and end is None: end = t; s.wk.say("end of the recording - press Q to close")
            time.sleep(max(.005, .04 - (time.time() - t)))


# =====================================================================================
def console(wk):
    """--no-window: only text"""
    last = None
    try:
        while not (wk.src.done and wk.src.q.empty()):
            time.sleep(.03); E = wk.E
            if E is None: q = wk.src.status or "waiting"
            elif E.calibrating(): q = "KEEP STILL (measuring the noise)"
            else: q = wk.name(E.state)
            if q != last: print(f"[{E.t() if E else 0:7.2f} s]  {q}", flush=True); last = q
        time.sleep(.3)
    except KeyboardInterrupt: pass


def main():
    ap = argparse.ArgumentParser(description="Live tissue classifier for the needle piezo")
    ap.add_argument("file", nargs="?", help="a .wav to replay instead of the board"); ap.add_argument("--port"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-window", action="store_true"); ap.add_argument("--speed", type=float, default=1.0, help="replay speed")
    a, extra = ap.parse_known_args()
    if extra: print("   ignoring:", " ".join(extra))
    if a.demo: src, title, save = Player(demo_signal(), 80000, "demo"), "demo (simulated sound)", False
    elif a.file:
        p = Path(a.file)
        if not p.exists(): sys.exit(f"file not found: {p.resolve()}")
        src, title, save = Player.wav(p, max(.1, a.speed)), p.name, False
    else:
        try: import serial  # noqa
        except ImportError: sys.exit("pyserial is missing. Run:   python -m pip install pyserial")
        src, title, save = Board(a.port or PORT), "ESP32-S3 SuperMini, piezo", SAVE_WAV
    names = (list(NAMES) + [f"MATERIAL {i+1}" for i in range(8)][len(NAMES):])[:8]
    wk = Worker(src, save, names); sc = None
    if not a.no_window:
        try: sc = Screen(wk, title)
        except Exception as e: print(f"   no window possible ({e}) -> text only")
    wk.start()
    try: sc.run() if sc else console(wk)
    except KeyboardInterrupt: pass
    seg = wk.finish()
    print("\nRESULT"); [print(f"  {x:7.2f} - {y:7.2f} s   {n}") for x, y, n, _ in seg] or print("  no contact was found")
    if wk.base: print(f"saved: {wk.base}.wav  and  {wk.base.name}_segments.csv, _classes.png")


if __name__ == "__main__":
    main()

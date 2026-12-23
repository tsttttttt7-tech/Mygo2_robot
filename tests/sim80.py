"""Hard simulator, 80 kHz 12-bit like the board. Random materials; hand speed/pressure/direction vary; lifts, taps, rumble, hum."""
import numpy as np
from scipy.signal import butter, sosfilt, lfilter, firwin2
FS = 80000
GRID = np.geomspace(100, 38000, 16)

def smooth(rng, sd, n=16):
    d = rng.normal(size=n + 4); d = np.convolve(d, [.25, .5, 1, .5, .25], "same")[2:-2]
    return d / 1.27 * sd

class World:
    """sensor response shared by all materials"""
    def __init__(s, seed):
        s.rng = np.random.default_rng(seed)
        s.sensor = smooth(s.rng, 6) - 14 * np.linspace(0, 1, 16) ** 1.5       # needle+piezo+amp: falls to HF
        s.noise_db = s.rng.uniform(-62, -54)
        s.hum = 10 ** (s.rng.uniform(-60, -40) / 20)
    def material(s, diff_db, base=None):
        r = s.rng
        b = np.zeros(16) if base is None else base
        return dict(spec=b + smooth(r, diff_db), rate=np.exp(r.uniform(np.log(150), np.log(15000))) if diff_db >= 4 else 3000.,
                    lvl=r.uniform(-4, 4), direction=smooth(r, 1.2))

def stroke(rng, w, m, n, fast=False):
    """one stroke: texture noise whose spatial content moves with speed, shaped by material+sensor"""
    t = np.linspace(0, 1, n)
    sp = np.exp(rng.normal(0, .22)) * (0.75 + 0.5 * np.sin(np.pi * t) ** .7)      # bell-shaped speed profile
    blk = 4000; out = np.zeros(n + 2 * blk); win = np.hanning(2 * blk)
    d = rng.choice([-1, 1]); wob = smooth(rng, 1.0)
    for i in range(0, n, blk):                                                     # overlap-add of locally stationary pieces
        v = sp[min(i, n - 1)]
        shape = np.interp(np.log(GRID / v), np.log(GRID), m["spec"]) * .6 + m["spec"] * .4   # texture part moves, material part fixed
        db = shape + w.sensor + d * m["direction"] + wob
        k = 2 * blk
        rate = m["rate"] * v / FS
        if rate < .15:
            e = np.zeros(k); c = rng.poisson(rate * k); np.add.at(e, rng.integers(0, k, c), rng.lognormal(0, .8, c) * rng.choice([-1, 1], c)); e /= np.sqrt(rate * 3.6) + 1e-9
        else:
            e = rng.standard_normal(k)
        E = np.fft.rfft(e); f = np.fft.rfftfreq(k, 1 / FS)
        E *= 10 ** (np.interp(np.log(np.maximum(f, 1)), np.log(GRID), db) / 20) * (f > 60)
        out[i:i + k] += np.fft.irfft(E, k) * win * (v ** .8)
    y = out[blk // 2:blk // 2 + n]
    a = np.minimum(1, np.minimum(np.arange(n), n - np.arange(n)) / (.015 * FS))
    slow = np.interp(np.arange(n), np.linspace(0, n, 6), rng.normal(0, 2.5, 6))     # pressure inside the stroke
    return y * a * 10 ** ((slow + rng.uniform(-7, 7) + m["lvl"]) / 20)

def render(w, plan, seed, quiet=2.0, level=0.035, lifts=True, rumble=1.0):
    """plan = [(material index, dict, seconds)], returns codes, truth list (t, idx), contact mask per 10 ms"""
    rng = np.random.default_rng(seed)
    parts = [np.zeros(int(quiet * FS))]; con = [np.zeros(int(quiet * FS), bool)]; truth = []; t = len(parts[0])
    for idx, m, sec in plan:
        truth.append((t / FS, idx)); left = int(sec * FS)
        while left > .12 * FS:
            n = int(min(left, rng.uniform(.25, 1.1) * FS)); y = stroke(rng, w, m, n)
            if rng.random() < .5:                                                   # touch-down tap
                k = min(n, 1600); y[:k] += rng.uniform(1, 6) * .9 * np.exp(-np.arange(k) / 200) * np.sin(np.arange(k) * rng.uniform(.03, .4))
            parts.append(y); con.append(np.ones(n, bool)); left -= n; t += n
            if lifts and left > 0:
                g = int(min(left, rng.uniform(.04, .30) * FS)); parts.append(np.zeros(g)); con.append(np.zeros(g, bool)); left -= g; t += g
    x = np.concatenate(parts); con = np.concatenate(con)
    ref = np.sqrt(np.mean(x[con] ** 2)); x *= level / ref
    n = len(x); tt = np.arange(n) / FS
    r = sosfilt(butter(2, [4, 45], "bandpass", fs=FS, output="sos"), rng.standard_normal(n)); r *= .02 * rumble / r.std()
    x = x + r + w.hum * (np.sin(2 * np.pi * 50.03 * tt) + .4 * np.sin(2 * np.pi * 150.09 * tt) + .2 * np.sin(2 * np.pi * 250.15 * tt))
    x += 10 ** (w.noise_db / 20) * rng.standard_normal(n)
    codes = np.clip(np.round(1850 + 2048 * x), 0, 4095).astype(np.uint16)
    return codes, truth, con

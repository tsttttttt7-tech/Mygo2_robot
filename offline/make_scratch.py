"""Synthetic hand scratching: still -> material A -> material B, written as 16 kHz WAV + true crossing times.
Each material = random micro-impacts (rate, sharpness) through its own resonances; strokes with pauses,
pressure (+-6 dB) and speed (+-15 % pitch) changing from stroke to stroke."""
import sys, wave, json
import numpy as np
from scipy.signal import butter, sosfilt, lfilter

FS = 16000
MAT = {   # impact rate /s, impact length (samples), resonances (Hz, Q), level
    "paper":   dict(rate=2500, tau=1.5, res=[(2600, 4), (4800, 3), (1200, 3)], lvl=0.05),
    "leather": dict(rate=350,  tau=6.0, res=[(450, 3), (900, 4), (2000, 2)],   lvl=0.05),
}

def resonator(f, q):
    w = 2 * np.pi * f / FS; r = np.exp(-w / (2 * q))
    return [1 - r], [1, -2 * r * np.cos(w), r * r]

def texture(name, n, rng, speed):
    m = MAT[name]
    x = np.zeros(n)
    k = rng.poisson(m["rate"] * speed * n / FS)
    pos = rng.integers(0, n, k)
    amp = rng.lognormal(0, 0.7, k) * rng.choice([-1, 1], k)
    L = int(8 * m["tau"]) + 1
    pulse = np.exp(-np.arange(L) / m["tau"])
    np.add.at(x, pos, amp)
    x = np.convolve(x, pulse)[:n]
    y = np.zeros(n)
    for f, q in m["res"]:
        b, a = resonator(f * speed, q)
        y += lfilter(b, a, x)
    return y

def strokes(name, sec, rng):
    out = []
    while sum(len(o) for o in out) < sec * FS:
        L = int(rng.uniform(0.25, 0.7) * FS)
        speed = rng.uniform(0.85, 1.15)
        s = texture(name, L, rng, speed)
        env = np.minimum(1, np.minimum(np.arange(L), L - np.arange(L)) / (0.03 * FS))
        s *= env * 10 ** (rng.uniform(-6, 6) / 20)
        out.append(s / (np.std(s) + 1e-12) * MAT[name]["lvl"] * 10 ** (rng.uniform(-6, 6) / 20) * env)
        out.append(np.zeros(int(rng.uniform(0.03, 0.2) * FS)))       # lift between strokes
    return np.concatenate(out)[:int(sec * FS)]

def make(path, order, seed):
    rng = np.random.default_rng(seed)
    parts, cuts, t = [np.zeros(2 * FS)], [], 2.0
    for name in order:
        cuts.append((t, name)); s = strokes(name, 8, rng); parts.append(s); t += len(s) / FS
    x = np.concatenate(parts)
    x += 0.0008 * rng.standard_normal(len(x))                          # sensor noise
    x += 0.002 * np.sin(2 * np.pi * 50 * np.arange(len(x)) / FS)       # mains hum
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(FS)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    json.dump(cuts, open(path[:-4] + "_truth.json", "w"))
    print(path, "truth:", cuts)

if __name__ == "__main__":
    out = sys.argv[1]
    make(f"{out}/paper_leather.wav", ["paper", "leather"], 1)
    make(f"{out}/leather_paper.wav", ["leather", "paper"], 2)
    make(f"{out}/paper_leather_paper.wav", ["paper", "leather", "paper"], 3)

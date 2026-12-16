#!/usr/bin/env python3
"""LIVE needle-puncture detection (and optional tissue classification) from the wireless sensor.

USB cable (no battery needed):  python live.py --serial COM5     (python live.py --ports lists the ports)
Wi-Fi: join "NEEDLE-SENSOR" (password needle1234), then:
   python live.py                              # live puncture detection
   python live.py --model model.joblib         # + tissue class ~0.1 s after each puncture
   python live.py --out session.wav            # also save the raw stream

Detection works on 5 ms blocks as packets arrive (causal band-pass + RMS vs. a running baseline).
Classification uses exactly the same pre-processing and features as analyze.py (train with analyze.py).
"""
import argparse
import collections
import struct
import sys
import threading
import time

import numpy as np
from scipy import signal

import analyze
from link import list_ports, open_link
from receiver import HDR, DualRange, decode


class Live:
    def __init__(self, fs, k=5.0, min_rms=0.004, model=None):
        self.fs = fs
        hi = min(20000, 0.45 * fs)
        self.sos = signal.butter(4, [50, hi], btype="band", fs=fs, output="sos")
        self.zi = signal.sosfilt_zi(self.sos) * 0.0
        self.k, self.min_rms = k, min_rms
        self.base = collections.deque(maxlen=400)          # ~2 s of 5 ms block RMS values
        self.raw = np.zeros(0, np.float32)                  # raw history for classification
        self.n0 = 0                                         # absolute index of raw[0]
        self.n = 0                                          # samples received so far
        self.last_event = -10 ** 9
        self.pending = []                                   # (onset_index, t_arrival)
        self.model = model
        self.pre = int(analyze.PRE_S * fs)
        self.post = int(analyze.POST_S * fs)
        self.pad = int(0.2 * fs)

    def push(self, x):
        """x: float block (centred). Returns list of event dicts."""
        out = []
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        rms = float(np.sqrt(np.mean(y ** 2)))
        start = self.n
        self.n += len(x)
        self.raw = np.concatenate([self.raw, x.astype(np.float32)])
        keep = 2 * self.fs
        if len(self.raw) > keep:
            drop = len(self.raw) - keep
            self.raw = self.raw[drop:]
            self.n0 += drop
        base = np.median(self.base) if len(self.base) > 20 else None
        if base is not None and rms > max(self.k * base, self.min_rms) and \
                start - self.last_event > analyze.REFRACTORY_S * self.fs:
            a = np.abs(y)
            onset = start + int(np.argmax(a > 0.5 * a.max()))
            self.last_event = onset
            t = time.perf_counter()
            out.append(dict(kind="puncture", t=onset / self.fs, level=rms / base))
            self.pending.append((onset, t))
        else:
            self.base.append(rms)                          # baseline only from quiet blocks
        # classify events whose 90 ms post-window is complete
        ready = [p for p in self.pending if self.n >= p[0] + self.post + 1]
        for onset, t_arr in ready:
            self.pending.remove((onset, t_arr))
            if self.model is None:
                continue
            a0 = onset - self.pre - self.pad - self.n0
            a1 = onset + self.post + self.pad - self.n0
            seg = self.raw[max(0, a0):max(0, min(len(self.raw), a1))].astype(np.float64)
            if len(seg) < self.pre + self.post + 200:
                continue
            seg = analyze.preprocess(seg, self.fs)
            c = onset - self.pre - self.n0 - max(0, a0)
            w = seg[c:c + self.pre + self.post]
            p = self.model.predict_proba(analyze.features(w, self.fs)[None, :])[0]
            out.append(dict(kind="class", t=onset / self.fs, label=self.model.classes_[int(np.argmax(p))],
                            conf=float(p.max()), delay_ms=(time.perf_counter() - t_arr) * 1000))
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--serial", help="USB port of the ESP32 (e.g. COM5, /dev/ttyACM0); omit to use Wi-Fi")
    ap.add_argument("--ports", action="store_true", help="list USB serial ports and exit")
    ap.add_argument("--esp", default="192.168.4.1")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--esp-port", type=int, default=None, help=argparse.SUPPRESS)   # testing only
    ap.add_argument("--model", help="model.joblib from analyze.py train")
    ap.add_argument("--k", type=float, default=5.0, help="detection threshold = k x background RMS")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N s (0 = until Ctrl+C)")
    ap.add_argument("--out", help="also save the raw stream to this WAV")
    a = ap.parse_args()
    if a.ports:
        for dev, desc in list_ports():
            print(f"{dev:20s} {desc}")
        return
    model = None
    if a.model:
        import joblib
        model = joblib.load(a.model)
        print("model classes:", list(model.classes_))

    link = open_link(a.serial, a.esp, a.port, a.esp_port)
    stop = threading.Event()

    def hello():
        while not stop.is_set():
            link.hello()
            stop.wait(1.0)
    threading.Thread(target=hello, daemon=True).start()

    live, last_seq, lost, got, saved, merger = None, None, 0, 0, [], None
    t0 = time.time()
    t_stat = t0
    print(f"waiting for the sensor on {link.name} ...")
    try:
        while not (a.seconds and time.time() - t0 > a.seconds):
            data = link.recv()
            if data is None:
                continue
            magic, seq, fs, fmt, nch, trig, _ = HDR.unpack_from(data)
            if magic != b"NDL1":
                continue
            x = decode(data[HDR.size:], fmt, nch)
            if fmt == 1 and nch == 2:                       # dual-range ESP32 ADC: merge the two pins
                if merger is None:
                    merger = DualRange()
                x = merger.merge(x[:, 0], x[:, 1])
            else:
                x = x[:, 0]
            if live is None:
                live = Live(fs, a.k, model=model)
                print(f"streaming at {fs} Hz")
            if last_seq is not None and seq > last_seq + 1:
                gap = seq - last_seq - 1
                lost += gap
                live.push(np.zeros(gap * len(x), np.float32))   # keep the time axis correct
            last_seq = seq
            got += 1
            if a.out:
                saved.append(x.copy())
            for ev in live.push(x):
                if ev["kind"] == "puncture":
                    print(f"[{ev['t']:8.3f} s] PUNCTURE  (x{ev['level']:.1f} above background)", flush=True)
                else:
                    print(f"[{ev['t']:8.3f} s]   -> {ev['label']}  ({ev['conf']:.0%})  decided {ev['delay_ms']:.0f} ms after onset",
                          flush=True)
            if time.time() - t_stat > 5:
                t_stat = time.time()
                print(f"   stream ok: {got} packets, lost {lost} ({100 * lost / max(1, got + lost):.2f} %)", flush=True)
    except KeyboardInterrupt:
        pass
    stop.set()
    if a.out and saved and live:
        import soundfile as sf
        sf.write(a.out, np.concatenate(saved), live.fs, subtype="FLOAT")
        print("saved", a.out)


if __name__ == "__main__":
    sys.exit(main())

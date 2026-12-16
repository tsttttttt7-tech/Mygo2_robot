#!/usr/bin/env python3
"""Record the needle sensor stream (USB cable or Wi-Fi) and save it as a WAV file.

USB cable:  python receiver.py --serial COM5 --seconds 20 --out data/fat/ins_001.wav
Wi-Fi:      join "NEEDLE-SENSOR" (password needle1234), then  python receiver.py --seconds 20 --out ...

Output WAV: float32, last channel = robot trigger (0/1). Lost packets are filled with zeros and reported.
  ESP32 ADC, dual-range (2 pins): ch0 = MERGED signal (use this), ch1 = direct pin, ch2 = divider pin
  PCM1808: ch0 = needle piezo, ch1 = 2nd piezo
"""
import argparse
import struct
import time

import numpy as np

HDR = struct.Struct("<4sIIBBBB")


def decode(payload, fmt, nch):
    if fmt == 1:                                   # uint16 12-bit codes -> float around 0
        x = np.frombuffer(payload, "<u2").astype(np.float32)
        return ((x - 2048.0) / 2048.0).reshape(-1, nch)
    if fmt == 2:                                   # packed int24, interleaved
        b = np.frombuffer(payload, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v & 0x800000, v - (1 << 24), v)
        return (v / float(1 << 23)).astype(np.float32).reshape(-1, nch)
    raise ValueError(f"unknown format {fmt}")


class DualRange:
    """Merge the two ESP32 ADC pins into one signal with full resolution and no clipping.

    A = direct pin (best resolution), B = pin behind the 4.7k/10k divider (x0.68, never clips).
    Where A is inside the ADC's linear range it is used as is; elsewhere B is mapped onto A's scale with a
    straight-line fit A = a*B + b that is learned continuously from samples where both pins are in range
    (this absorbs resistor tolerance and ADC offset differences).
    """
    A_LO, A_HI = 150, 3500                         # linear part of the 12-bit ADC (codes)

    def __init__(self, ratio=10 / 14.7, forget=0.999):
        self.a0 = 1.0 / ratio
        self.a, self.b = self.a0, 0.0
        self.f = forget
        self.S = np.zeros(5)                       # sum w, wB, wA, wBB, wBA
        self.replaced = 0
        self.total = 0

    def merge(self, xa, xb):
        A = xa * 2048.0 + 2048.0
        B = xb * 2048.0 + 2048.0
        ok = (A > self.A_LO) & (A < self.A_HI)
        # learn the scale only from samples that clearly move away from the resting level (a slope fitted to
        # pure noise around one point collapses towards 0), and only where both pins are in their linear range
        rest = np.median(A)
        use = ok & (B > 100) & (B < self.A_HI) & (np.abs(A - rest) > 120)
        n = int(use.sum())
        if n > 10:
            fb, fa = B[use], A[use]
            self.S = self.S * (self.f ** n) + np.array([n, fb.sum(), fa.sum(), (fb * fb).sum(), (fb * fa).sum()])
            w, sb, sa, sbb, sba = self.S
            den = w * sbb - sb * sb
            if w > 200 and den > 0:
                a = (w * sba - sb * sa) / den
                if 0.8 * self.a0 < a < 1.25 * self.a0:          # sanity bound around the nominal divider ratio
                    self.a, self.b = a, (sa - a * sb) / w
        out = np.where(ok, A, self.a * B + self.b)
        self.replaced += int((~ok).sum())
        self.total += len(A)
        return ((out - 2048.0) / 2048.0).astype(np.float32)


def receive(link, seconds, verbose=True):
    chunks, last_seq, lost, fs, t_end, t_hello = [], None, 0, None, time.time() + seconds, 0
    merger = None
    while time.time() < t_end:
        if time.time() - t_hello > 1.0:            # keep-alive so the ESP keeps streaming to us
            link.hello(); t_hello = time.time()
        data = link.recv()
        if data is None:
            if verbose:
                print("waiting for sensor ...")
            continue
        magic, seq, fs_pkt, fmt, nch, trig, _ = HDR.unpack_from(data)
        if magic != b"NDL1":
            continue
        x = decode(data[HDR.size:], fmt, nch)
        if fmt == 1 and nch == 2:                  # dual-range ESP32 ADC -> [merged, direct, divider]
            if merger is None:
                merger = DualRange()
            x = np.hstack([merger.merge(x[:, 0], x[:, 1])[:, None], x])
        if last_seq is not None and seq != last_seq + 1 and seq > last_seq:
            gap = seq - last_seq - 1
            lost += gap
            chunks += [np.zeros((len(x), x.shape[1] + 1), np.float32)] * gap
        last_seq, fs = seq, fs_pkt
        chunks.append(np.hstack([x, np.full((len(x), 1), trig, np.float32)]))
    if not chunks:
        raise SystemExit(f"no data received on {link.name} - check the cable / port name or the Wi-Fi")
    return np.vstack(chunks), fs, lost, len(chunks)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--out", default="wireless.wav")
    p.add_argument("--serial", help="USB port of the ESP32 (e.g. COM5, /dev/ttyACM0); omit to use Wi-Fi")
    p.add_argument("--esp", default="192.168.4.1")
    p.add_argument("--port", type=int, default=5005)
    a = p.parse_args()

    import soundfile as sf
    from link import open_link
    link = open_link(a.serial, a.esp, a.port)
    x, fs, lost, n = receive(link, a.seconds)
    sf.write(a.out, x, fs, subtype="FLOAT")
    print(f"saved {a.out}: {len(x)/fs:.1f} s @ {fs} Hz, {x.shape[1]-1} signal ch + trigger, "
          f"lost packets {lost}/{n + lost} ({100*lost/max(1, n+lost):.2f} %)")


if __name__ == "__main__":
    main()

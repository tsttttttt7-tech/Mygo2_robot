#!/usr/bin/env python3
"""Needle piezo sensor over the USB cable (ESP32-S3 SuperMini + needle_usb_v6.ino).

v6: the BOOT button on the SuperMini is a MARK (needs needle_usb_v6.ino): printed live, saved in marks.csv,
    drawn green in summary.png.  Everything else is v5.  For LAYER detection use test_1_3.py.

Live:  puncture detection, live RMS / dominant frequency / rest level / clipping / lost-data counters,
       mains-hum notch tuned automatically, optional live waveform window.
Saves: EVERYTHING, every run, crash-safe (the WAV stays valid even if PyCharm's Stop button kills the script).
After: spectrum, summary picture, puncture close-ups, noise-reduced copy, range/clipping report.

Install once:   pip install pyserial numpy scipy matplotlib

Run:
    python needle_usb_v6.py                          # finds the SuperMini, records until ENTER / Ctrl+C / Stop
    python needle_usb_v6.py --plot                   # + live waveform window
    python needle_usb_v6.py --name fat               # folder name starts with "fat" (e.g. tissue type)
    python needle_usb_v6.py --seconds 20             # stop by itself after 20 s
    python needle_usb_v6.py --gain 31.6              # show values at the piezo (amp gain), not at the ADC pin
    python needle_usb_v6.py --hum 50                 # fixed mains notch (default: measured), --hum 0 = off
    python needle_usb_v6.py --no-save                # only watch
    python needle_usb_v6.py --analyze recordings/fat_20261217_013500     # redo the analysis of a saved run
    python needle_usb_v6.py --port /dev/ttyACM0      # if it can't find the board by itself (--ports lists them)

Close the Arduino Serial Monitor first: only one program can use the port.

Each run makes  recordings/<name>_<date>_<time>/  with
    signal.wav            every sample, lossless (16-bit = 12-bit ADC code x16), 80 000 samples/s   [live]
    events.csv            detected punctures: time, strength                                         [live]
    marks.csv             BOOT presses: time (press when the needle crosses into a new layer)       [live]
    metrics.csv           every 0.5 s: RMS, peak, crest, kurtosis, dominant Hz, band levels          [live]
    gaps.csv              where USB data was lost (filled with the rest level, so timing stays right) [live]
    info.json             sample rate, ADC calibration, gain, hum, totals
    signal.npz            raw codes + millivolts (for Python / MATLAB)                               [after]
    spectrum.csv          average and peak-hold spectrum                                            [after]
    summary.png           waveform with punctures, spectrum, RMS/band trend                          [after]
    punctures.png         close-up of each puncture (10 ms before .. 90 ms after)                    [after]
    denoised.wav          noise-reduced copy (32-bit float, volts) - for LISTENING / VIEWING          [after]
    denoise_compare.png   before / after noise reduction                                             [after]
Keep using signal.wav for measurements and training: noise reduction also changes the real signal.
If a denoise.py with run(folder, noise_seconds) sits next to this file, it is used instead of the built-in one.
"""
import argparse
import collections
import csv
import json
import os
import signal as os_signal
import struct
import sys
import threading
import time
import wave

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter
from scipy.stats import kurtosis

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("please run:  pip install pyserial")

HERE = os.path.dirname(os.path.abspath(__file__))
HDR = struct.Struct("<4sIIBBBB")          # 'NDL1', seq, fs, fmt, nch, trig, adc-overflow counter
ESPRESSIF_VID = 0x303A
CAL_NODES = np.minimum(np.arange(17) * 256, 4095)   # codes of the calibration table the board sends
ADC_OK_MV = (150.0, 2900.0)               # accurate part of the ESP32-S3 ADC range (12 dB attenuation)
UPDATE_S = 0.5                            # live status / metrics interval
BANDS = [(20, 100), (100, 1000), (1000, 5000), (5000, 10000), (10000, 20000), (20000, 40000)]
HIGHPASS_HZ = 20.0                        # metrics / analysis: removes DC drift and slow movement
DETECT_BAND = (50.0, 20000.0)             # puncture detector band
HUM_MAX_HZ, NOTCH_BW = 2000.0, 3.0       # notch every mains harmonic up to 2 kHz, each 3 Hz wide
HUM_NOMINAL = 50.0                        # Iraq / Europe; the real value is measured while recording
PRE_S, POST_S, REFRACTORY_S = 0.010, 0.090, 0.060

BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, INK, MUTED, GRID = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#d43d51", "#0b0b0b", "#52514e", "#e4e3df")


# ============================================================================ USB link
def find_port():
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == ESPRESSIF_VID:
            return p.device
    names = ", ".join(p.device for p in ports) or "none"
    sys.exit(f"SuperMini not found (ports: {names}). Plug it in, or give --port /dev/ttyACM0")


class Usb:
    """Binary frames from needle_usb_v5/v6.ino + the text lines it sends between them."""

    def __init__(self, port):
        self.port, self.ser = port, None
        self.buf, self.text = bytearray(), bytearray()
        self.cal, self.last_line, self.seen_text = None, "", ""
        self.stop = threading.Event()
        self._open()
        threading.Thread(target=self._hello, daemon=True).start()

    def _open(self):
        # Open WITHOUT touching DTR/RTS: on the ESP32-S3 USB port those lines reset the chip.
        while True:
            try:
                s = serial.Serial()
                s.port, s.baudrate, s.timeout = self.port, 115200, 0.02   # native USB: baud is ignored
                s.dtr, s.rts = False, False
                s.open()
                self.ser = s
                return
            except (serial.SerialException, OSError) as e:
                if self.stop.is_set():
                    return
                print(f"\n   can't open {self.port} ({e}) - retrying ...")
                time.sleep(1.0)

    def _reopen(self):
        print("\n   USB link lost (board reset or unplugged) - reconnecting ...")
        try:
            self.ser.close()
        except Exception:
            pass
        time.sleep(1.0)
        self.buf.clear()
        self._open()
        print(f"   reconnected to {self.port}")

    def _hello(self):                             # tells the board to keep streaming
        while not self.stop.is_set():
            try:
                self.ser.write(b"hello\n")
            except Exception:
                pass
            self.stop.wait(1.0)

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
                    print(f"\n   board says: {line}")
                    self.last_line = line
            elif 32 <= b < 127:
                self.text.append(b)
                if len(self.text) > 300:
                    self.text.clear()
            else:
                self.text.clear()

    def packet(self, timeout=0.5):
        """Next frame (bytes starting with b'NDL1') or None after `timeout` s without one."""
        t_end = time.time() + timeout
        while True:
            i = self.buf.find(b"NDL1")
            if i >= 2:
                n = struct.unpack_from("<H", self.buf, i - 2)[0]
                if not 16 <= n <= 1500:                       # not a real frame start
                    self._feed_text(self.buf[:i + 1]); del self.buf[:i + 1]
                    continue
                if i > 2:
                    self._feed_text(self.buf[:i - 2]); del self.buf[:i - 2]
                if len(self.buf) >= 2 + n:
                    pkt = bytes(self.buf[2:2 + n])
                    del self.buf[:2 + n]
                    return pkt
            elif i >= 0:
                self._feed_text(self.buf[:i + 1]); del self.buf[:i + 1]
                continue
            elif len(self.buf) > 5:                        # keep 2 length bytes + a possible 'NDL'
                self._feed_text(self.buf[:-5]); del self.buf[:-5]
            if time.time() > t_end:
                return None
            try:
                self.buf += self.ser.read(max(1, self.ser.in_waiting))
            except (serial.SerialException, OSError, AttributeError):
                self._reopen()
                return None

    def close(self):
        self.stop.set()
        try:
            self.ser.close()
        except Exception:
            pass


# ============================================================================ files
class WavWriter:
    """WAV whose header is rewritten every second: the file stays playable if the script is killed."""

    def __init__(self, path, fs, float32=False):
        self.f = open(path, "wb")
        self.fs, self.float32, self.frames, self.t_patch = int(fs), float32, 0, time.time()
        self.bps = 4 if float32 else 2
        self._header()

    def _header(self):
        n = self.bps * self.frames
        if self.float32:      # IEEE float: fmt (18 bytes) + fact chunk
            h = (b"RIFF" + struct.pack("<I", 50 + n) + b"WAVEfmt " +
                 struct.pack("<IHHIIHHH", 18, 3, 1, self.fs, 4 * self.fs, 4, 32, 0) +
                 b"fact" + struct.pack("<II", 4, self.frames) + b"data" + struct.pack("<I", n))
        else:
            h = (b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " +
                 struct.pack("<IHHIIHH", 16, 1, 1, self.fs, 2 * self.fs, 2, 16) + b"data" + struct.pack("<I", n))
        self.f.seek(0)
        self.f.write(h)
        self.f.seek(0, 2)

    def write(self, data):
        self.f.write(data)
        self.frames += len(data) // self.bps
        if time.time() - self.t_patch > 1.0:
            self._header(); self.f.flush(); self.t_patch = time.time()

    def close(self):
        self._header()
        self.f.close()


class LiveCsv:
    def __init__(self, path, header):
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(header); self.f.flush()

    def row(self, values):
        self.w.writerow(values); self.f.flush()

    def close(self):
        self.f.close()


def codes_to_mv(codes, cal):
    if cal is None:
        return codes.astype(np.float64) * (3100.0 / 4095.0)     # rough linear estimate until the table arrives
    return np.interp(codes.astype(np.float64), CAL_NODES, cal)


def read_signal(folder):
    with wave.open(os.path.join(folder, "signal.wav"), "rb") as w:
        fs = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    return (x.astype(np.int32) // 16 + 2048).astype(np.uint16), fs


def save_info(folder, info):
    with open(os.path.join(folder, "info.json"), "w") as f:
        json.dump(info, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


# ============================================================================ signal processing
def estimate_hum(x, fs, nominal=50.0):
    """Real mains frequency near `nominal` (grids drift, e.g. 49.8 / 50.3 Hz). None if there is no clear hum."""
    if len(x) < 8192:
        return None
    nper = int(min(1 << 17, 1 << int(np.log2(len(x) // 2))))
    f, p = signal.welch(x - np.mean(x), fs, nperseg=nper, window="hann", scaling="spectrum")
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


def make_sos(fs, hum, band=None, highpass=None):
    sos = []
    if band:
        sos.append(signal.butter(4, [band[0], min(band[1], 0.45 * fs)], "bandpass", fs=fs, output="sos"))
    if highpass:
        sos.append(signal.butter(2, highpass, "highpass", fs=fs, output="sos"))
    if hum:
        k = 1
        while k * hum <= min(HUM_MAX_HZ, 0.45 * fs):    # generators / chargers make a long comb of harmonics
            b, a = signal.iirnotch(k * hum, k * hum / NOTCH_BW, fs=fs)
            sos.append(signal.tf2sos(b, a))
            k += 1
    return np.vstack(sos) if sos else np.array([[1.0, 0, 0, 1.0, 0, 0]])


class Filt:
    """Causal SOS filter that keeps its state between blocks."""

    def __init__(self, sos):
        self.sos, self.zi = sos, None

    def __call__(self, x):
        if self.zi is None:
            self.zi = signal.sosfilt_zi(self.sos) * x[0]
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        return y


class Live:
    """Everything computed while recording: rest level, hum, puncture detector, 0.5 s metrics."""

    def __init__(self, fs, gain, hum_mode, k):
        self.fs, self.gain, self.k = fs, gain, k
        self.hum_auto = str(hum_mode) == "auto"
        if self.hum_auto:
            self.hum = HUM_NOMINAL                      # notch 50 Hz from the first sample, refine when measured
        else:
            self.hum = None if float(hum_mode) == 0 else float(hum_mode)
        self.hum_buf, self.hum_n, self.hum_next = [], 0, 3
        self.rest = None
        self.n = 0
        self.base = collections.deque(maxlen=400)       # ~2 s of quiet 5 ms block RMS values
        self.last_event = -10 ** 9
        self.recent = collections.deque()               # filtered blocks for the metrics window
        self.recent_n = 0
        self.min_rms = 6.0 / gain                       # ~ 8 ADC codes: below this nothing is a puncture
        self._filters()

    def _filters(self):
        self.det = Filt(make_sos(self.fs, self.hum, band=DETECT_BAND))
        self.met = Filt(make_sos(self.fs, self.hum, highpass=HIGHPASS_HZ))
        self.holdoff = self.n + int(0.2 * self.fs)      # let the filters settle

    def push(self, mv):
        """mv: block in millivolts at the ADC pin. Returns (time_s, strength) for a puncture, or None."""
        if self.rest is None:
            self.rest = float(np.median(mv))
        else:
            self.rest += (float(np.mean(mv)) - self.rest) * min(1.0, len(mv) / (5 * self.fs))
        x = (mv - self.rest) / self.gain                # signal at the piezo (or at the ADC pin if gain = 1)
        if self.hum_auto:                               # measure the mains hum at 3 s, then every 10 s
            self.hum_buf.append(x); self.hum_n += len(x)
            while sum(len(b) for b in self.hum_buf) > 3 * self.fs:
                self.hum_buf.pop(0)
            if self.hum_n >= self.hum_next * self.fs:
                self.hum_next += 10
                h = estimate_hum(np.concatenate(self.hum_buf), self.fs)
                if h and abs(h - self.hum) > 0.05:
                    self.hum = h
                    self._filters()
                    print(f"\n   mains hum measured at {h:.2f} Hz - notch filters (all harmonics to 2 kHz) tuned to it")
        y = self.met(x)
        self.recent.append(y); self.recent_n += len(y)
        while self.recent_n - len(self.recent[0]) >= self.fs:     # keep 1 s
            self.recent_n -= len(self.recent.popleft())

        d = self.det(x)
        rms = float(np.sqrt(np.mean(d ** 2)))
        start, self.n = self.n, self.n + len(x)
        if start < self.holdoff:
            return None
        base = np.median(self.base) if len(self.base) > 20 else None
        if base is not None and rms > max(self.k * base, self.min_rms) and \
                start - self.last_event > REFRACTORY_S * self.fs:
            a = np.abs(d)
            onset = start + int(np.argmax(a > 0.5 * a.max()))
            self.last_event = onset
            return onset / self.fs, rms / base
        self.base.append(rms)
        return None

    def metrics(self):
        y = np.concatenate(self.recent)
        last = y[-int(UPDATE_S * self.fs):]
        rms = float(np.sqrt(np.mean(last ** 2)))
        peak = float(np.max(np.abs(last)))
        m = {"t_s": round(self.n / self.fs, 3), "rms_mV": rms, "peak_mV": peak,
             "crest": peak / rms if rms > 0 else 0.0,
             "kurtosis": float(kurtosis(last, fisher=False)) if rms > 0 else 0.0,
             "dominant_Hz": 0.0, "rest_mV_at_adc": self.rest}
        nper = 1 << int(np.log2(min(8192, len(y))))
        f, p = signal.welch(y, self.fs, window="hann", nperseg=nper, scaling="density")
        df = f[1] - f[0]
        sel = f >= 20
        m["dominant_Hz"] = float(f[sel][np.argmax(p[sel])])
        for lo, hi in BANDS:
            band = (f >= lo) & (f < hi)
            m[f"band_{lo}_{hi}_mV"] = float(np.sqrt(np.sum(p[band]) * df))
        return m


# ============================================================================ after recording
def style(ax, title, xl, yl):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.set_xlabel(xl, color=MUTED)
    ax.set_ylabel(yl, color=MUTED)
    ax.grid(True, which="both", color=GRID, lw=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def envelope(t, x, n=4000):
    """Min/max per pixel column so long recordings plot fast and no spike disappears."""
    if len(x) <= 2 * n:
        return t, x
    k = len(x) // n
    xr = x[:k * n].reshape(n, k)
    tt = np.repeat(t[:k * n].reshape(n, k)[:, 0], 2)
    yy = np.column_stack([xr.min(1), xr.max(1)]).ravel()
    return tt, yy


def chunked_filter(x, sos, chunk=1 << 20):
    f, out = Filt(sos), np.empty_like(x)
    for i in range(0, len(x), chunk):
        out[i:i + chunk] = f(x[i:i + chunk].astype(np.float64))
    return out


def spectral_gate(x, fs, noise_s=None):
    """Learn the noise spectrum, attenuate time-frequency bins close to it. Chunked: long files are fine."""
    nfft, hop = 2048, 512
    if len(x) < 4 * nfft:
        return x.copy()
    # noise profile: quietest 10 % of frames from up to 60 s spread over the recording, or the first noise_s
    if noise_s:
        sample = x[:max(nfft * 4, int(noise_s * fs))]
    else:
        seg = int(2 * fs)
        starts = np.linspace(0, max(0, len(x) - seg), num=min(30, max(1, len(x) // seg))).astype(int)
        sample = np.concatenate([x[s:s + seg] for s in starts])
    _, _, Zs = signal.stft(sample, fs, nperseg=nfft, noverlap=nfft - hop)
    mag = np.abs(Zs)
    cols = np.arange(mag.shape[1]) if noise_s else np.argsort(mag.sum(0))[:max(3, mag.shape[1] // 10)]
    noise = mag[:, cols].mean(1, keepdims=True)

    out = np.zeros_like(x)
    chunk, pad = 1 << 20, 4 * nfft
    for s in range(0, len(x), chunk):
        a, b = max(0, s - pad), min(len(x), s + chunk + pad)
        seg = x[a:b]
        e = min(len(x), s + chunk)
        if len(seg) < 4 * nfft:
            out[s:e] = seg[s - a:s - a + (e - s)]
            continue
        _, _, Z = signal.stft(seg, fs, nperseg=nfft, noverlap=nfft - hop)
        g = np.maximum(1.0 - 1.5 * noise / np.maximum(np.abs(Z), 1e-12), 0.1)   # spectral subtraction, floor 0.1
        g = uniform_filter(g, size=(3, 3))                                       # less "musical noise"
        _, y = signal.istft(Z * g, fs, nperseg=nfft, noverlap=nfft - hop)
        y = np.pad(y, (0, max(0, len(seg) - len(y))))[:len(seg)]
        out[s:e] = y[s - a:s - a + (e - s)]
    return out


def analyze(folder, noise_s=None):
    import matplotlib.pyplot as plt
    print(f"\nAnalysing {folder} ...")
    info_path = os.path.join(folder, "info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    raw, fs = read_signal(folder)
    if len(raw) < fs // 2:
        print("Recording too short to analyse (< 0.5 s).")
        return
    cal = np.array(info["cal_mV"], float) if info.get("cal_mV") else None
    gain = float(info.get("gain", 1.0))
    unit = "mV at piezo" if gain != 1 else "mV at ADC pin"
    adc_mv = codes_to_mv(raw, cal).astype(np.float32)
    rest = float(np.median(adc_mv))
    x = ((adc_mv - rest) / gain).astype(np.float32)
    t = np.arange(len(x)) / fs

    hum = info.get("hum_Hz")
    if hum is None and str(info.get("hum_mode", "auto")) == "auto":
        hum = estimate_hum(x[:int(60 * fs)].astype(np.float64), fs)
    y = chunked_filter(x, make_sos(fs, hum, highpass=HIGHPASS_HZ)).astype(np.float32)

    mk_t = []
    mk_path = os.path.join(folder, "marks.csv")
    if os.path.exists(mk_path):
        with open(mk_path) as f:
            mk_t = [float(r["time_s"]) for r in csv.DictReader(f)]
    ev_t = []
    ev_path = os.path.join(folder, "events.csv")
    if os.path.exists(ev_path):
        with open(ev_path) as f:
            ev_t = [float(r["time_s"]) for r in csv.DictReader(f)]

    np.savez_compressed(os.path.join(folder, "signal.npz"), fs=fs, raw=raw, adc_mV=adc_mv, piezo_mV=x,
                        filtered_mV=y, cal_mV=cal if cal is not None else np.array([]), gain=gain,
                        hum_Hz=hum or 0.0, punctures_s=np.array(ev_t), marks_s=np.array(mk_t))

    # spectrum: average and peak hold over 1 s pieces
    sec, nper = int(fs), 8192
    s_sum = s_peak = f = None
    n = 0
    for i in range(0, len(y) - nper + 1, sec):
        fq, p = signal.welch(y[i:i + sec], fs, window="hann", nperseg=nper, scaling="spectrum")
        f = fq
        s_sum = p if s_sum is None else s_sum + p
        s_peak = p if s_peak is None else np.maximum(s_peak, p)
        n += 1
    if n:
        with open(os.path.join(folder, "spectrum.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["freq_Hz", "avg_dB_re_1mV", "peak_dB_re_1mV"])
            for fr, a_, pk in zip(f, 10 * np.log10(s_sum / n + 1e-12), 10 * np.log10(s_peak + 1e-12)):
                w.writerow([round(fr, 2), round(a_, 2), round(pk, 2)])

    # RMS / band trend from the file (every 0.5 s)
    step = int(UPDATE_S * fs)
    tr_t, tr_rms, tr_b = [], [], {b: [] for b in BANDS}
    for i in range(0, len(y) - step + 1, step):
        seg = y[i:i + step].astype(np.float64)
        tr_t.append((i + step) / fs)
        tr_rms.append(np.sqrt(np.mean(seg ** 2)))
        fq, pq = signal.welch(seg, fs, nperseg=min(4096, len(seg)), scaling="density")
        dfq = fq[1] - fq[0]
        for lo, hi in BANDS:
            tr_b[(lo, hi)].append(np.sqrt(np.sum(pq[(fq >= lo) & (fq < hi)]) * dfq))

    # ---- summary.png
    fig, ax = plt.subplots(3, 1, figsize=(12, 10))
    te, ye = envelope(t, y)
    ax[0].plot(te, ye, color=BLUE, lw=0.5)
    for e in ev_t:
        ax[0].axvline(e, color=RED, lw=0.8, alpha=0.7)
    for e in mk_t:
        ax[0].axvline(e, color=AQUA, lw=1.4, ls="--")
    style(ax[0], f"Signal ({HIGHPASS_HZ:.0f} Hz high-pass" + (f", {hum:.2f} Hz hum notch" if hum else "") +
          f")  -  {len(ev_t)} punctures (red)" + (f", {len(mk_t)} BOOT marks (green)" if mk_t else ""), "Time (s)", unit)
    if n:
        ax[1].semilogx(f[1:], 10 * np.log10(s_sum[1:] / n + 1e-12), color=BLUE, lw=1.2, label="Average")
        ax[1].semilogx(f[1:], 10 * np.log10(s_peak[1:] + 1e-12), color=MUTED, lw=1, label="Peak hold")
        ax[1].legend(frameon=False)
    style(ax[1], "Spectrum", "Frequency (Hz)", "dB re 1 mV")
    if tr_t:
        ax[2].plot(tr_t, tr_rms, color=INK, lw=1.6, label="Total RMS")
        for (lo, hi), c in zip(BANDS, [BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED]):
            ax[2].plot(tr_t, tr_b[(lo, hi)], color=c, lw=1.0, label=f"{lo}-{hi} Hz")
        ax[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=7, fontsize=8)
    style(ax[2], "RMS and frequency bands", "Time (s)", f"RMS ({unit})")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "summary.png"), dpi=120)
    plt.close(fig)

    # ---- punctures.png
    if ev_t:
        show = ev_t[:12]
        cols = min(3, len(show))
        rows = int(np.ceil(len(show) / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(4.2 * cols, 2.8 * rows), squeeze=False)
        for j, e in enumerate(show):
            a_ = axs[j // cols][j % cols]
            i0, i1 = max(0, int((e - PRE_S) * fs)), min(len(y), int((e + POST_S) * fs))
            a_.plot((np.arange(i0, i1) / fs - e) * 1000, y[i0:i1], color=BLUE, lw=0.6)
            a_.axvline(0, color=RED, lw=0.8)
            style(a_, f"#{j + 1}  at {e:.3f} s", "ms from onset", unit)
        for j in range(len(show), rows * cols):
            axs[j // cols][j % cols].axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "punctures.png"), dpi=110)
        plt.close(fig)

    # ---- noise reduction
    ext = None
    if os.path.exists(os.path.join(HERE, "denoise.py")):
        sys.path.insert(0, HERE)
        try:
            import denoise as ext
        except Exception as e:
            print(f"denoise.py found but could not be loaded ({e}) - using the built-in one")
            ext = None
    if ext is not None:
        print("Noise reduction: using denoise.py")
        ext.run(folder, noise_s)
    else:
        z = spectral_gate(y.astype(np.float64), fs, noise_s).astype(np.float32)
        wv = WavWriter(os.path.join(folder, "denoised.wav"), fs, float32=True)
        wv.write((z / 1000.0).astype("<f4").tobytes())       # volts (at the piezo if --gain was given)
        wv.close()
        fig, ax = plt.subplots(2, 1, figsize=(12, 7))
        te, ye = envelope(t, y)
        tz, ze = envelope(t, z)
        ax[0].plot(te, ye, color=MUTED, lw=0.5, label="Filtered")
        ax[0].plot(tz, ze, color=BLUE, lw=0.5, label="Denoised")
        ax[0].legend(frameon=False)
        style(ax[0], "Before / after noise reduction", "Time (s)", unit)
        nper = int(min(8192, len(y) // 2))
        f0, p0 = signal.welch(y, fs, nperseg=nper, scaling="spectrum")
        f1, p1 = signal.welch(z, fs, nperseg=nper, scaling="spectrum")
        ax[1].semilogx(f0[1:], 10 * np.log10(p0[1:] + 1e-12), color=MUTED, lw=1, label="Filtered")
        ax[1].semilogx(f1[1:], 10 * np.log10(p1[1:] + 1e-12), color=BLUE, lw=1.2, label="Denoised")
        ax[1].legend(frameon=False)
        style(ax[1], "Spectrum", "Frequency (Hz)", "dB re 1 mV")
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "denoise_compare.png"), dpi=120)
        plt.close(fig)

    # ---- report
    dur = len(raw) / fs
    rails = (raw >= 4090) | (raw <= 5)
    out_rng = (adc_mv < ADC_OK_MV[0]) | (adc_mv > ADC_OK_MV[1])
    print(f"Recording: {dur:.1f} s at {fs} samples/s, {len(ev_t)} punctures, {len(mk_t)} BOOT marks")
    print(f"Rest level at the ADC pin: {rest:.0f} mV  (best near ~1500 mV, the middle of the range)")
    if cal is None:
        print("Note: no ADC calibration received from the board - millivolts are a linear estimate.")
    if hum:
        print(f"Mains hum: {hum:.2f} Hz (notched in the analysis)")
    if info.get("lost_frames"):
        print(f"USB data lost: {info['lost_frames']} frames of 5 ms (filled with the rest level, see gaps.csv)")
    if info.get("adc_overflows"):
        print(f"ADC buffer overflows on the board: {info['adc_overflows']}")
    if rails.any():
        pct = 100 * rails.mean()
        print(f"CLIPPING: {pct:.3f} % of the samples hit the ADC limits. Lower the amplifier gain about "
              f"{6 if pct > 2 else 4 if pct > 0.3 else 2}x - clipped data can't be repaired.")
    elif out_rng.any():
        print(f"Note: {int(out_rng.sum())} samples were outside the most accurate ADC range "
              f"({ADC_OK_MV[0]:.0f}-{ADC_OK_MV[1]:.0f} mV); the biggest peaks may be slightly compressed.")
    else:
        swing = min(ADC_OK_MV[1] - rest, rest - ADC_OK_MV[0]) / gain
        print(f"ADC range OK: no clipping (room for +/-{swing:.0f} {unit}).")
    info.update(analysed=True, duration_s=round(dur, 3), punctures=len(ev_t), hum_Hz=hum, rest_mV_at_adc=rest)
    save_info(folder, info)
    print("Saved: signal.npz, spectrum.csv, summary.png" + (", punctures.png" if ev_t else "") +
          (", denoised.wav, denoise_compare.png" if ext is None else ""))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="e.g. /dev/ttyACM0 or COM5 (default: find the SuperMini)")
    ap.add_argument("--ports", action="store_true", help="list serial ports and exit")
    ap.add_argument("--name", default="needle", help="start of the folder name, e.g. fat, muscle, liver")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = until ENTER / Ctrl+C)")
    ap.add_argument("--plot", action="store_true", help="live waveform window")
    ap.add_argument("--gain", type=float, default=1.0, help="amplifier gain: values are shown at the piezo")
    ap.add_argument("--hum", default="auto", help="mains notch: auto (measured), a number like 50, or 0 = off")
    ap.add_argument("--k", type=float, default=5.0, help="puncture threshold = k x background")
    ap.add_argument("--noise-s", type=float, default=None, help="seconds at the start with only noise (denoiser)")
    ap.add_argument("--no-save", action="store_true", help="don't record, only watch")
    ap.add_argument("--no-analysis", action="store_true", help="skip the analysis after recording")
    ap.add_argument("--analyze", metavar="FOLDER", help="only analyse an existing recording folder")
    a = ap.parse_args()

    if a.ports:
        for p in list_ports.comports():
            print(f"{p.device:20s} {p.description}")
        return
    import matplotlib
    if not a.plot:
        matplotlib.use("Agg")                    # no windows needed: pictures are saved to files
    if a.analyze:
        analyze(a.analyze, a.noise_s)
        return

    stop = threading.Event()
    os_signal.signal(os_signal.SIGTERM, lambda *_: stop.set())      # PyCharm Stop button
    os_signal.signal(os_signal.SIGINT, lambda *_: stop.set())       # Ctrl+C

    def wait_enter():
        try:
            input()
            stop.set()
        except Exception:
            pass
    threading.Thread(target=wait_enter, daemon=True).start()

    port = a.port or find_port()
    usb = Usb(port)
    print(f"connected to {port}, waiting for data ...   (stop with ENTER, Ctrl+C or the Stop button)")

    folder = wav = ev_csv = met_csv = gap_csv = mk_csv = live = None
    mark_prev, n_marks = False, 0
    fs = last_seq = None
    info = {}
    got = lost = rails = punct = ovf0 = ovf = 0
    t_warn = t_stat = 0.0
    cal_saved = False
    if a.plot:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, axp = plt.subplots(figsize=(11, 4))
        line, = axp.plot([], [], lw=0.6, color=BLUE)
        axp.set_xlabel("time (s)")
        axp.set_ylabel("mV at piezo" if a.gain != 1 else "mV at ADC pin")
        axp.set_title("needle sensor - live (20 Hz high-pass)")
        plt.show(block=False)
        t_draw = 0.0

    try:
        while not stop.is_set() and not (a.seconds and fs and got * 400 / fs >= a.seconds):
            pkt = usb.packet()
            if usb.cal is not None and folder and not cal_saved:
                info["cal_mV"] = usb.cal.tolist(); save_info(folder, info); cal_saved = True
            if pkt is None:
                if time.time() - t_warn > 3:
                    t_warn = time.time()
                    seen = usb.seen_text
                    if "ADC ERROR" in seen:
                        print("\n   the board says its ADC failed (see above) - send me that line")
                    elif "needle_usb" in seen:
                        print("\n   board is running but sends no samples - press RST on the board")
                    elif "ESP-ROM" in seen:
                        print("\n   the board restarts but the sketch prints nothing -> in Arduino IDE set\n"
                              "   Tools > USB CDC On Boot > Enabled (board: ESP32S3 Dev Module) and upload needle_usb_v6.ino again")
                    else:
                        print("\n   no data yet - check: needle_usb_v6.ino uploaded, Serial Monitor closed, "
                              "press RST on the board")
                continue
            _, seq, fs_pkt, fmt, nch, trig, ovf_b = HDR.unpack_from(pkt)
            if fmt != 1 or nch != 1:
                continue
            codes = np.frombuffer(pkt[HDR.size:], "<u2")
            if live is None:
                fs = fs_pkt
                live = Live(fs, a.gain, a.hum, a.k)
                ovf0 = ovf_b
                print(f"streaming {fs} samples/s")
                if not a.no_save:
                    folder = os.path.join(HERE, "recordings", f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}")
                    os.makedirs(folder, exist_ok=True)
                    wav = WavWriter(os.path.join(folder, "signal.wav"), fs)
                    ev_csv = LiveCsv(os.path.join(folder, "events.csv"), ["time_s", "strength_x_background"])
                    gap_csv = LiveCsv(os.path.join(folder, "gaps.csv"), ["time_s", "lost_frames_of_5ms"])
                    mk_csv = LiveCsv(os.path.join(folder, "marks.csv"), ["mark", "time_s"])
                    info = dict(fs=fs, gain=a.gain, hum_mode=a.hum, port=port, name=a.name,
                                start=time.strftime("%Y-%m-%d %H:%M:%S"), pin="GPIO1",
                                wav_format="16-bit PCM = (12-bit ADC code - 2048) x 16",
                                cal_mV=usb.cal.tolist() if usb.cal is not None else None)
                    cal_saved = usb.cal is not None
                    save_info(folder, info)
                    print(f"recording to {folder}")
                if a.plot:
                    plot_buf = np.zeros(2 * fs, np.float32)
                    line.set_xdata(np.arange(len(plot_buf)) / fs)
                    axp.set_xlim(0, 2)

            if last_seq is not None and seq > last_seq + 1:          # lost frames: fill, keep timing right
                gap = seq - last_seq - 1
                lost += gap
                if gap_csv:
                    gap_csv.row([round(live.n / fs, 4), gap])
                filler = np.full(gap * len(codes), int(np.round(np.mean(codes))), np.uint16)
                if wav:
                    wav.write(((filler.astype(np.int32) - 2048) * 16).astype("<i2").tobytes())
                live.push(codes_to_mv(filler, usb.cal))
            last_seq = seq
            got += 1
            if (trig & 1) and not mark_prev:                         # BOOT pressed (needle_usb_v6.ino)
                n_marks += 1
                print(f"\n[{live.n / fs:8.3f} s] MARK #{n_marks} (BOOT pressed)", flush=True)
                if mk_csv:
                    mk_csv.row([n_marks, f"{live.n / fs:.4f}"])
            mark_prev = bool(trig & 1)
            ovf = (ovf_b - ovf0) % 256

            if wav:
                wav.write(((codes.astype(np.int32) - 2048) * 16).astype("<i2").tobytes())
            rails += int(np.sum((codes >= 4090) | (codes <= 5)))
            ev = live.push(codes_to_mv(codes, usb.cal))
            if ev:
                punct += 1
                print(f"\n[{ev[0]:8.3f} s] PUNCTURE #{punct}  (x{ev[1]:.1f} above background)", flush=True)
                if ev_csv:
                    ev_csv.row([f"{ev[0]:.4f}", f"{ev[1]:.2f}"])

            if a.plot:
                yb = live.recent[-1].astype(np.float32)
                plot_buf = np.roll(plot_buf, -len(yb)); plot_buf[-len(yb):] = yb
                if time.time() - t_draw > 0.08:
                    line.set_ydata(plot_buf)
                    lim = max(1.0, float(np.max(np.abs(plot_buf))) * 1.1)
                    axp.set_ylim(-lim, lim)
                    fig.canvas.draw_idle(); fig.canvas.flush_events()
                    t_draw = time.time()
                    if not plt.fignum_exists(fig.number):
                        break

            if time.time() - t_stat > UPDATE_S and live.recent_n >= UPDATE_S * fs:
                t_stat = time.time()
                m = live.metrics()
                m.update(lost_frames=lost, adc_limit_hits=rails, punctures=punct)
                if folder:
                    if met_csv is None:
                        met_csv = LiveCsv(os.path.join(folder, "metrics.csv"), list(m.keys()))
                    met_csv.row([round(v, 5) if isinstance(v, float) else v for v in m.values()])
                warn = "  <-- CLIPPING: lower the gain!" if rails else ""
                print(f"\r {m['t_s']:7.1f} s | RMS {m['rms_mV']:7.3f} mV | peak {m['peak_mV']:7.2f} mV | "
                      f"{m['dominant_Hz']:6.0f} Hz | rest {live.rest:5.0f} mV | clip {rails} | "
                      f"lost {lost} | ovf {ovf} | punctures {punct}{warn}   ", end="", flush=True)
    finally:
        usb.close()
        for c in (ev_csv, met_csv, gap_csv, mk_csv):
            if c:
                c.close()
        if wav:
            wav.close()
            info.update(duration_s=round(wav.frames / fs, 3), frames=got, lost_frames=lost, adc_limit_hits=rails,
                        adc_overflows=ovf, punctures=punct, marks=n_marks, hum_Hz=live.hum if live else None,
                        cal_mV=usb.cal.tolist() if usb.cal is not None else info.get("cal_mV"))
            save_info(folder, info)
            print(f"\n\nsaved {wav.frames / fs:.1f} s in {folder}")

    if folder and not a.no_analysis:
        os_signal.signal(os_signal.SIGINT, os_signal.SIG_DFL)
        try:
            analyze(folder, a.noise_s)
        except Exception as e:
            print(f"analysis failed ({e}). The recording is safe; retry with:  python needle_usb_v6.py --analyze {folder}")


if __name__ == "__main__":
    main()



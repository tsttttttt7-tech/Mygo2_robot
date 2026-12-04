"""Vibroacoustic piezo recorder (PC side) for the ESP32 sketch esp32_piezo_adc.ino.

Signal is on GPIO34 (Arduino-ESP32 core 3.x, adc_continuous driver). Streams the data, shows
live RMS in the terminal, and stops when you press ENTER. Then it saves WAV / NPZ / CSV / PNG
files and runs automatic noise reduction (spectral gating, built in).

Install:  pip install numpy scipy matplotlib pyserial
Run:      python vibro_sensor.py            (optional: --port COM5 --gain 31.6 --highpass 20)

If a denoise.py (your friend's wavelet module) sits next to this file, it is used instead
of the built-in denoiser. It is NOT required.

Background noise: almost all of it is 50 Hz mains hum and its harmonics. The live view
removes it with causal notches; after the recording, metrics.csv / summary.png are
recomputed from the whole file with zero-phase (forward-backward) notches, which take out
roughly twice as much hum (in dB) and do not shift the timing of the bursts.
"""

import argparse
import csv
import datetime
import os
import struct
import sys
import threading
import time
import wave

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless: figures are saved, no GUI windows
import matplotlib.pyplot as plt
from scipy import signal
from scipy.ndimage import uniform_filter
from scipy.stats import kurtosis
import serial
import serial.tools.list_ports

try:
    import denoise as external_denoise  # optional
except ImportError:
    external_denoise = None

# ---------------- File Paths & Dynamic Limits ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "recordings")
ADC_OK_MV = (150.0, 2450.0)  # accurate ADC range at 12 dB attenuation on the classic ESP32
ADC_MID_MV = sum(ADC_OK_MV) / 2  # ideal amplifier rest (bias) voltage: ~1300 mV gives equal headroom both ways
RAW_MAX = 4095

# ---------------- Hardware & Signal Settings ----------------
BAUD = 921600
GAIN = 31.6                 # piezo -> ADC gain of YOUR amplifier: (1 + R3/R4) x R2/(R1+R2). Check it!
NOTCH_HZ = 50.0             # mains hum frequency (50 Hz for Iraq/Europe, 60 Hz Americas), 0 to disable
HUM_HARMONICS = 7           # notch 1x ... 7x NOTCH_HZ (odd harmonics 150/250/350 Hz are clearly present)
NOTCH_BW_HZ = 2.0           # width of every notch in Hz (same for all harmonics, so high ones don't eat signal)
HIGHPASS_HZ = 20.0          # removes DC drift / slow movement / amplifier recovery after clipping, 0 to disable
UPDATE_S = 0.5              # status update rate and metrics window in seconds
NOISE_SPAN_S = None         # seconds at the START of the recording that contain only noise (None = auto)
SPECTRUM_S = 1.0            # Welch spectrum window size in seconds

BANDS = [(20, 100), (100, 1000), (1000, 5000), (5000, 10000)]

# Raw ADC value positions of the calibration table sent by the ESP32 (0, 256, ..., 3840, 4095)
CAL_NODES = np.minimum(np.arange(17) * 256, 4095)

BLUE, ORANGE, AQUA, YELLOW, VIOLET, INK, MUTED, GRID, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#0b0b0b", "#52514e", "#e4e3df", "#d23c3c"
)


# ----------------------------------------------------------------------------- Serial & protocol helpers
def find_port():
    """Finds the ESP32 serial port automatically."""
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        sys.exit("Error: No serial ports detected. Connect the ESP32 via USB.")
    for p in ports:
        text = f"{p.description} {p.device}"
        if any(k in text for k in ("CP210", "CH340", "CH910", "USB", "ACM")):
            return p.device
    return ports[0].device


def open_port(port, baud, timeout=0.2):
    try:
        return serial.Serial(port, baud, timeout=timeout)
    except Exception as e:
        sys.exit(f"Failed to open port {port}: {e}")


def read_info(ser, timeout=15.0):
    """Asks the ESP32 for its INFO line. The ESP32 needs a few seconds after reset to calibrate its ADC rate."""
    ser.reset_input_buffer()
    ser.write(b"I")
    t0 = time.time()
    while time.time() - t0 < timeout:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", errors="ignore").strip()
        if line.startswith("ERR"):
            print(f"ESP32: {line}")
            continue
        if not line.startswith("INFO"):
            continue
        fs, pin, cal_table, rest_mv = 48000, "GPIO34", [], None
        for token in line.split():
            if token.startswith("fs="):
                fs = int(token.split("=")[1])
            elif token.startswith("pin="):
                pin = token.split("=")[1]
            elif token.startswith("cal="):
                cal_table = [int(x) for x in token.split("=")[1].split(",") if x.strip()]
            elif token.startswith("rest="):  # resting amplifier voltage (newer sketch only)
                rest_mv = int(token.split("=")[1])
        return fs, cal_table, pin, rest_mv
    sys.exit("Error: no INFO reply from the ESP32. Check: sketch uploaded, Serial Monitor closed, baud 921600.")


def to_mv(raw_samples, cal_table):
    """Raw 12-bit ADC values -> millivolts using the ESP32 calibration table."""
    if not cal_table or len(cal_table) < 17 or min(cal_table) < 0:
        return (raw_samples / 4095.0) * 3300.0  # uncalibrated linear estimate
    return np.interp(raw_samples, CAL_NODES, cal_table)


class BlockParser:
    """Parser for the binary sample packets streamed by the ESP32."""

    def __init__(self):
        self.buf = bytearray()
        self.blocks = []
        self.times = []
        self.overflows = 0
        self.lost = 0
        self.last_seq = None

    def feed(self, chunk):
        self.buf.extend(chunk)
        while len(self.buf) >= 12:
            if self.buf[0] != 0xA5 or self.buf[1] != 0x5A:
                del self.buf[0]
                continue

            seq, t_us, ovf, n = struct.unpack("<HIHH", bytes(self.buf[2:12]))
            pkt_len = 12 + n * 3 // 2
            if len(self.buf) < pkt_len:
                break  # wait for the rest of the packet

            payload = bytes(self.buf[12:pkt_len])
            del self.buf[:pkt_len]

            if n == 0 or n % 2:
                continue

            if self.last_seq is not None:
                expected = (self.last_seq + 1) & 0xFFFF
                if seq != expected:
                    self.lost += (seq - expected) & 0xFFFF
            self.last_seq = seq
            self.overflows = ovf

            # 3 bytes -> 2 samples of 12 bits
            d = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3).astype(np.uint16)
            samples = np.empty(n, dtype=np.uint16)
            samples[0::2] = d[:, 0] | ((d[:, 1] & 0x0F) << 8)
            samples[1::2] = (d[:, 1] >> 4) | (d[:, 2] << 4)

            self.blocks.append(samples)
            self.times.append(t_us)


def measured_rate(times, blocks, lost, default_fs):
    """Real sample rate from the ESP32 microsecond timestamps (handles the 32-bit wrap)."""
    if len(times) < 2:
        return float(default_fs)
    t = np.asarray(times, dtype=np.int64)
    dt_s = float(np.sum(np.diff(t) % (1 << 32))) / 1e6
    n = sum(len(b) for b in blocks[1:]) + lost * len(blocks[0])
    return float(default_fs) if dt_s <= 0 else float(n / dt_s)


def wait_for_enter(stop_event):
    input()
    stop_event.set()


# ----------------------------------------------------------------------------- Signal processing
def hum_freqs(fs):
    if not NOTCH_HZ:
        return []
    return [k * NOTCH_HZ for k in range(1, HUM_HARMONICS + 1) if k * NOTCH_HZ < 0.45 * fs]


def make_filter(fs):
    sos = []
    if HIGHPASS_HZ:
        sos.append(signal.butter(2, HIGHPASS_HZ, "highpass", fs=fs, output="sos"))
    for f0 in hum_freqs(fs):
        b, a = signal.iirnotch(f0, f0 / NOTCH_BW_HZ, fs=fs)  # Q = f0 / bandwidth -> constant width
        sos.append(signal.tf2sos(b, a))
    return np.vstack(sos) if sos else np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])


def clipped_mask(raw, adc_mv):
    """Samples that hit the ADC rails or left the accurate range: their value is wrong."""
    return (raw <= 0) | (raw >= RAW_MAX) | (adc_mv < ADC_OK_MV[0]) | (adc_mv > ADC_OK_MV[1])


def hum_level(x_unfiltered, fs):
    """RMS (mV) of the mains hum (all notched harmonics) in an UNFILTERED piezo signal."""
    freqs = hum_freqs(fs)
    if not freqs or len(x_unfiltered) < 256:
        return 0.0
    f, p = signal.periodogram(x_unfiltered - np.mean(x_unfiltered), fs, window="hann", scaling="density")
    df = f[1] - f[0]
    sel = np.zeros_like(f, dtype=bool)
    for f0 in freqs:
        sel |= np.abs(f - f0) <= max(NOTCH_BW_HZ, 1.5 * df)
    return float(np.sqrt(np.sum(p[sel]) * df))


def window_metrics(x, fs):
    """Metrics of one window of FILTERED piezo signal. RMS, peak and the bands use the same samples."""
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    m = {
        "rms_mV": rms,
        "peak_mV": peak,
        "crest": peak / rms if rms > 0 else 0.0,
        "kurtosis": float(kurtosis(x, fisher=False)) if rms > 0 else 0.0,
        "dom_Hz": 0.0,
    }
    if len(x) >= 256:
        # one periodogram over the whole window (boxcar): every sample counts once, so the
        # band RMS values add up to the total RMS (Parseval). Resolution = 1 / UPDATE_S.
        f, pd = signal.periodogram(x, fs, window="boxcar", detrend="constant", scaling="density")
        df = f[1] - f[0]
        # dominant frequency from a Hann-windowed periodogram (low leakage), ignoring the bins at
        # the notches: what is left there is residual mains hum, not the robot
        _, ph = signal.periodogram(x, fs, window="hann", detrend="constant", scaling="density")
        sel = f >= max(5.0, HIGHPASS_HZ)
        for f0 in hum_freqs(fs):
            sel &= np.abs(f - f0) > max(NOTCH_BW_HZ, 2 * df)
        if sel.any():
            m["dom_Hz"] = float(f[sel][np.argmax(ph[sel])])
        for lo, hi in BANDS:
            band = (f >= lo) & (f < hi)
            m[f"band_{lo}_{hi}_mV"] = float(np.sqrt(np.sum(pd[band]) * df))
    else:
        for lo, hi in BANDS:
            m[f"band_{lo}_{hi}_mV"] = 0.0
    return m


class Analyzer:
    """Live (causal) processing for the terminal display and the live spectrum."""

    def __init__(self, fs):
        self.fs = fs
        self.sos = make_filter(fs)
        self.zi = None
        self.rest = None
        self.keep = int(max(SPECTRUM_S, UPDATE_S) * fs)
        self.buf = np.zeros(0)
        self.nperseg = 1 << int(np.log2(min(8192, self.keep)))

    def push(self, adc_mv):
        if self.rest is None:
            self.rest = float(np.median(adc_mv))
        else:
            self.rest += (float(np.mean(adc_mv)) - self.rest) * min(1.0, len(adc_mv) / (5 * self.fs))
        x = (adc_mv - self.rest) / GAIN
        if self.zi is None:
            self.zi = signal.sosfilt_zi(self.sos) * x[0]
        y, self.zi = signal.sosfilt(self.sos, x, zi=self.zi)
        self.buf = np.concatenate([self.buf, y])[-self.keep:]
        return y

    def spectrum(self):
        x = self.buf[-int(SPECTRUM_S * self.fs):]
        if len(x) < self.nperseg:
            return None, None
        return signal.welch(x, self.fs, window="hann", nperseg=self.nperseg, scaling="spectrum")

    def metrics(self):
        return window_metrics(self.buf[-int(UPDATE_S * self.fs):], self.fs)


def offline_metrics(raw, adc_mv, fs):
    """Recompute the metric rows from the whole recording with zero-phase filtering.

    Adds two columns: hum_mV (mains pickup before filtering) and clip_pct (share of samples in
    the window that hit the ADC limits; when it is > 0, peak/crest/kurtosis of that row are too low).
    """
    x_raw = (adc_mv - np.median(adc_mv)) / GAIN
    x = signal.sosfiltfilt(make_filter(fs), x_raw)
    clip = clipped_mask(raw, adc_mv)
    n = int(UPDATE_S * fs)
    rows = []
    for i in range(0, len(x) - n + 1, n):
        m = {"t_s": (i + n) / fs}
        m.update(window_metrics(x[i:i + n], fs))
        m["hum_mV"] = hum_level(x_raw[i:i + n], fs)
        m["clip_pct"] = 100.0 * float(np.mean(clip[i:i + n]))
        rows.append(m)
    return x, rows


class Reader(threading.Thread):
    def __init__(self, ser, parser, stop):
        super().__init__(daemon=True)
        self.ser = ser
        self.parser = parser
        self.stop = stop
        self.lock = threading.Lock()

    def run(self):
        while not self.stop.is_set():
            try:
                data = self.ser.read(self.ser.in_waiting or 1)
            except Exception as e:  # cable unplugged etc.
                print(f"\nSerial error: {e}")
                self.stop.set()
                return
            if data:
                with self.lock:
                    self.parser.feed(data)


# ----------------------------------------------------------------------------- Noise reduction (built in)
def builtin_denoise(folder, adc_mv, fs, noise_span_s=None):
    """Spectral gating: learn the noise spectrum, then attenuate every time-frequency bin that is close to it.

    Runs AFTER the hum notches, so it only deals with the broadband hiss that is left.
    """
    x = (adc_mv - np.median(adc_mv)) / GAIN  # piezo mV
    if len(x) < 4096:
        print("Recording too short for noise reduction, skipped.")
        return
    x = signal.sosfiltfilt(make_filter(fs), x)

    nfft = int(min(2048, 2 ** np.floor(np.log2(len(x) // 4))))
    noverlap = nfft * 3 // 4
    _, t, Z = signal.stft(x, fs, nperseg=nfft, noverlap=noverlap)
    mag = np.abs(Z)

    if noise_span_s:
        cols = np.where(t <= noise_span_s)[0]
    else:  # no noise-only section given: use the quietest 10 % of the frames
        cols = np.argsort(mag.sum(axis=0))[: max(3, mag.shape[1] // 10)]
    if len(cols) < 3:
        cols = np.arange(min(3, mag.shape[1]))
    noise = mag[:, cols].mean(axis=1, keepdims=True)

    g = np.maximum(1.0 - 1.5 * noise / np.maximum(mag, 1e-12), 0.1)  # spectral subtraction with a floor
    g = uniform_filter(g, size=(3, 3))                                # smooth the mask (less "musical noise")
    _, y = signal.istft(Z * g, fs, nperseg=nfft, noverlap=noverlap)
    y = np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]

    peak = float(np.max(np.abs(y))) or 1.0
    with wave.open(os.path.join(folder, "denoised.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(round(fs)))
        w.writeframes(np.round(y / peak * 0.9 * 32767).astype("<i2").tobytes())
    np.savez_compressed(os.path.join(folder, "denoised.npz"), fs=fs, piezo_mV_filtered=x, piezo_mV_denoised=y)

    nper = int(min(8192, len(x) // 2))
    f0, p0 = signal.welch(x, fs, nperseg=nper, scaling="spectrum")
    f1, p1 = signal.welch(y, fs, nperseg=nper, scaling="spectrum")
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    tt = np.arange(len(x)) / fs
    ax[0].plot(tt, x, color=MUTED, lw=0.5, label="Filtered (high-pass + hum notches)")
    ax[0].plot(tt, y, color=BLUE, lw=0.6, label="Denoised")
    ax[0].legend(frameon=False)
    style(ax[0], "Before / after noise reduction", "Time (s)", "mV")
    ax[1].semilogx(f0[1:], 10 * np.log10(p0[1:] + 1e-12), color=MUTED, lw=1, label="Filtered")
    ax[1].semilogx(f1[1:], 10 * np.log10(p1[1:] + 1e-12), color=BLUE, lw=1.2, label="Denoised")
    ax[1].legend(frameon=False)
    style(ax[1], "Spectrum", "Frequency (Hz)", "dB re 1 mV")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "denoise_compare.png"), dpi=120)
    plt.close(fig)
    print("Saved denoised.wav, denoised.npz, denoise_compare.png")


# ----------------------------------------------------------------------------- Save & plot results
def style(ax, title, xl, yl):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.set_xlabel(xl, color=MUTED)
    ax.set_ylabel(yl, color=MUTED)
    ax.grid(True, which="both", color=GRID, lw=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def shade_clipping(ax, clip, fs):
    """Red bands where the ADC clipped."""
    if not clip.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, clip.astype(np.int8), 0]))
    gap = int(0.02 * fs)  # merge clipped runs closer than 20 ms
    spans = []
    for a, b in zip(edges[0::2], edges[1::2]):
        if spans and a - spans[-1][1] < gap:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    for i, (a, b) in enumerate(spans):
        ax.axvspan(a / fs, b / fs, color=RED, alpha=0.15, lw=0, label="ADC clipped" if i == 0 else None)


def offline_spectrum(x, fs):
    """Average and peak-hold spectrum of the filtered recording, one Welch spectrum per SPECTRUM_S."""
    n = int(SPECTRUM_S * fs)
    nper = 1 << int(np.log2(min(8192, n)))
    spec_f, specs = None, []
    for i in range(0, len(x) - n + 1, n):
        spec_f, p = signal.welch(x[i:i + n], fs, window="hann", nperseg=nper, scaling="spectrum")
        specs.append(p)
    if not specs:
        return None, None, None
    specs = np.array(specs)
    return spec_f, specs.mean(axis=0), specs.max(axis=0)


def save(folder, raw, adc_mv, fs):
    os.makedirs(folder, exist_ok=True)
    x_raw = (adc_mv - np.median(adc_mv)) / GAIN
    x_filt, hist = offline_metrics(raw, adc_mv, fs)
    clip = clipped_mask(raw, adc_mv)
    spec_f, spec_avg, spec_peak = offline_spectrum(x_filt, fs)

    ac = (adc_mv - np.median(adc_mv)) / 1000.0
    with wave.open(os.path.join(folder, "signal.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(round(fs)))
        w.writeframes(np.round(np.clip(ac, -1, 1) * 32767).astype("<i2").tobytes())

    # hum-free version for listening (zero-phase high-pass + notches, normalised)
    peak = float(np.max(np.abs(x_filt))) or 1.0
    with wave.open(os.path.join(folder, "filtered.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(round(fs)))
        w.writeframes(np.round(x_filt / peak * 0.9 * 32767).astype("<i2").tobytes())

    np.savez_compressed(
        os.path.join(folder, "signal.npz"),
        fs=fs, raw=raw, adc_mV=adc_mv, piezo_mV=x_raw, piezo_mV_filtered=x_filt, clipped=clip,
    )

    if hist:
        with open(os.path.join(folder, "metrics.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(hist[0].keys()))
            wr.writeheader()
            for h in hist:
                wr.writerow({k: round(v, 5) for k, v in h.items()})

    if spec_f is not None:
        with open(os.path.join(folder, "spectrum.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["freq_Hz", "avg_dB_re_1mV", "peak_dB_re_1mV"])
            for fr, a, p in zip(spec_f, 10 * np.log10(spec_avg + 1e-12), 10 * np.log10(spec_peak + 1e-12)):
                wr.writerow([round(fr, 2), round(a, 2), round(p, 2)])

    fig, ax = plt.subplots(3, 1, figsize=(11, 9))
    t = np.arange(len(x_raw)) / fs
    ax[0].plot(t, x_raw, color=MUTED, lw=0.4, alpha=0.6, label="Raw (with hum)")
    ax[0].plot(t, x_filt, color=BLUE, lw=0.5, label="Filtered (high-pass + hum notches)")
    shade_clipping(ax[0], clip, fs)
    ax[0].legend(frameon=False, loc="upper left", fontsize=8)
    style(ax[0], "Signal at Piezo", "Time (s)", "mV")

    if spec_f is not None:
        ax[1].semilogx(spec_f[1:], 10 * np.log10(spec_avg[1:] + 1e-12), color=BLUE, lw=1.2, label="Average")
        ax[1].semilogx(spec_f[1:], 10 * np.log10(spec_peak[1:] + 1e-12), color=MUTED, lw=1, label="Peak Hold")
        ax[1].legend(frameon=False)
    style(ax[1], "Power Spectrum (filtered)", "Frequency (Hz)", "dB re 1 mV")

    if hist:
        th = [h["t_s"] for h in hist]
        ax[2].plot(th, [h["rms_mV"] for h in hist], color=INK, lw=1.6, label="Total RMS")
        for (lo, hi), c in zip(BANDS, [BLUE, ORANGE, AQUA, VIOLET]):
            ax[2].plot(th, [h[f"band_{lo}_{hi}_mV"] for h in hist], color=c, lw=1.1, label=f"{lo}-{hi} Hz")
        # hum estimate is meaningless where the ADC clipped -> leave a gap there
        hum = [h["hum_mV"] if h["clip_pct"] == 0 else np.nan for h in hist]
        ax[2].plot(th, hum, color=YELLOW, lw=1.1, ls="--", label="Mains hum (removed)")
        shade_clipping(ax[2], clip, fs)
        ax[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=7, fontsize=8)
    style(ax[2], "RMS Amplitude Trend", "Time (s)", "RMS (mV)")

    fig.tight_layout()
    fig.savefig(os.path.join(folder, "summary.png"), dpi=120)
    plt.close(fig)
    return x_raw, hist


def report_hum(x_raw, fs):
    """Prints the measured mains frequency and how much hum the notches removed."""
    if not NOTCH_HZ or len(x_raw) < int(2 * fs):
        return
    f, p = signal.welch(x_raw - np.mean(x_raw), fs, nperseg=int(min(len(x_raw), 1 << 18)))
    near = (f > NOTCH_HZ - 1.5) & (f < NOTCH_HZ + 1.5)
    f_mains = float(f[near][np.argmax(p[near])])
    print(f"Mains hum: {hum_level(x_raw, fs):.2f} mV RMS at the piezo, fundamental {f_mains:.2f} Hz "
          f"(removed by the notches).")
    if abs(f_mains - NOTCH_HZ) > NOTCH_BW_HZ / 2:
        print(f"WARNING: mains is at {f_mains:.2f} Hz but NOTCH_HZ = {NOTCH_HZ}. Set NOTCH_HZ to {round(f_mains)}.")
    print("         To lower it at the source: shielded/twisted piezo cable, one common ground point,")
    print("         keep the wiring away from motor/power cables, run the laptop from battery if possible.")


def report_range(raw, adc_mv):
    over = clipped_mask(raw, adc_mv)
    rest = float(np.median(adc_mv))
    up, down = ADC_OK_MV[1] - rest, rest - ADC_OK_MV[0]
    limit = min(up, down) / GAIN
    if abs(rest - ADC_MID_MV) > 200:
        print(f"WARNING: amplifier rests at {rest:.0f} mV, not mid-range (~{ADC_MID_MV:.0f} mV). Headroom is "
              f"+{up / GAIN:.0f} / -{down / GAIN:.0f} mV at the piezo. Adjust the bias divider so it rests near "
              f"{ADC_MID_MV:.0f} mV.")
    if not over.any():
        print(f"ADC range OK (usable swing +/-{limit:.0f} mV at the piezo).")
        return
    peak = np.max(np.abs(adc_mv - rest)) / GAIN
    max_gain = 0.9 * (ADC_OK_MV[1] - ADC_OK_MV[0]) / 2 / peak  # with a centred bias
    print(f"WARNING: {over.sum()} samples ({100 * over.mean():.2f} %) clipped or left the accurate ADC range.")
    print(f"         Peak was AT LEAST {peak:.0f} mV at the piezo (the real peak is cut off).")
    print("         Peak / crest / kurtosis of those rows (clip_pct > 0 in metrics.csv) are too low.")
    print(f"         Fix: centre the bias near {ADC_MID_MV:.0f} mV AND lower the gain to {max_gain:.1f} or less "
          f"(now {GAIN}), then use --gain with the new value.")


# ----------------------------------------------------------------------------- Main application
def main():
    global GAIN, HIGHPASS_HZ, NOISE_SPAN_S, NOTCH_HZ

    ap = argparse.ArgumentParser(description="ESP32 piezo vibroacoustic recorder")
    ap.add_argument("--port", help="serial port (default: auto-detect)")
    ap.add_argument("--gain", type=float, default=GAIN, help="piezo->ADC gain of your amplifier")
    ap.add_argument("--highpass", type=float, default=HIGHPASS_HZ, help="high-pass cutoff in Hz (0 = off)")
    ap.add_argument("--mains", type=float, default=NOTCH_HZ, help="mains hum frequency, 50 or 60 (0 = no notches)")
    ap.add_argument("--noise-s", type=float, default=None, help="seconds at the start that contain only noise")
    args = ap.parse_args()
    GAIN, HIGHPASS_HZ, NOISE_SPAN_S, NOTCH_HZ = args.gain, args.highpass, args.noise_s, args.mains

    port = args.port or find_port()
    print(f"Opening {port} at {BAUD} baud...")
    ser = open_port(port, BAUD, timeout=0.2)
    time.sleep(1.0)

    print("Waiting for the ESP32 (it calibrates its ADC rate for a few seconds after reset)...")
    fs, cal, pin, rest_mv = read_info(ser)
    print(f"ESP32 connected: {fs} S/s on {pin}")
    if pin != "GPIO34":
        print(f"WARNING: ESP32 reported input on {pin}, expected GPIO34!")
    if rest_mv is not None and rest_mv >= 0:
        print(f"Amplifier rest voltage: {rest_mv} mV (ideal ~{ADC_MID_MV:.0f} mV)")
        if abs(rest_mv - ADC_MID_MV) > 200:
            print("WARNING: bias is off-centre, the signal will clip on one side first.")

    stop = threading.Event()
    parser = BlockParser()
    reader = Reader(ser, parser, stop)
    an = Analyzer(fs)

    used = 0

    ser.reset_input_buffer()
    ser.write(b"S")
    reader.start()

    threading.Thread(target=wait_for_enter, args=(stop,), daemon=True).start()
    print("\n[RECORDING] Streaming data... Press ENTER to stop.")

    t_next = time.time() + UPDATE_S
    total = 0
    clipped = 0

    while not stop.is_set():
        with reader.lock:
            new = parser.blocks[used:]
            used = len(parser.blocks)
            lost = parser.lost
            esp_ovf = parser.overflows

        if new:
            raw_new = np.concatenate(new)
            mv = to_mv(raw_new.astype(float), cal)
            clipped += int(np.sum(clipped_mask(raw_new, mv)))
            an.push(mv)
            total += len(mv)

        if time.time() >= t_next and len(an.buf) >= int(UPDATE_S * fs):
            t_next += UPDATE_S
            m = an.metrics()

            line = (f"  {total / fs:6.1f} s | Piezo RMS: {m['rms_mV']:7.3f} mV | Peak: {m['peak_mV']:7.3f} mV | "
                    f"Rest DC: {an.rest:5.0f} mV | Clipped: {clipped} | USB lost: {lost} | ESP ovf: {esp_ovf}")
            print("\r" + line.ljust(120), end="", flush=True)
        else:
            time.sleep(0.02)

    stop.set()
    try:
        ser.write(b"X")
        time.sleep(0.3)
        ser.close()
    except Exception:
        pass

    if not parser.blocks:
        sys.exit("\nError: No data received from ESP32.")

    raw = np.concatenate(parser.blocks)
    adc_mv = to_mv(raw.astype(float), cal)
    fs_meas = measured_rate(parser.times, parser.blocks, parser.lost, fs)
    folder = os.path.join(OUT_DIR, "vibro_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))

    x_raw, _ = save(folder, raw, adc_mv, fs_meas)
    plt.close("all")

    print(f"\n\nDone! Recorded {len(raw) / fs_meas:.1f} s at {fs_meas:.0f} S/s (ESP32 reported {fs}).")
    print(f"Data saved to: {folder}")
    if parser.lost:
        print(f"WARNING: {parser.lost} blocks were lost on USB. Close other programs using the port or lower OVERSAMPLE.")
    report_hum(x_raw, fs_meas)
    report_range(raw, adc_mv)

    print("Running noise reduction...")
    if external_denoise is not None:
        external_denoise.run(folder, NOISE_SPAN_S)
    else:
        builtin_denoise(folder, adc_mv, fs_meas, NOISE_SPAN_S)


if __name__ == "__main__":
    main()

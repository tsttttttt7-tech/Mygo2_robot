#!/usr/bin/env python3
"""
needle_tissue_dsp.py — Comprehensive DSP Pipeline for Needle-Tissue Vibroacoustic Signals
═══════════════════════════════════════════════════════════════════════════════════════════

Implements the signal-processing methods catalogued in the literature review of
needle-tissue acoustic sensing. For EACH DSP method, a dedicated sub-folder is
created containing a SINGLE figure (.png) plus the processed data as CSV.

Designed for needle-tissue interaction recordings (currently air / silicon, with
arbitrarily many tissue layers in the future) and downstream ML / deep-learning
classifiers.

Output Layout
─────────────
{input_dir}/{stem}_dsp/
├── 01_raw/
│   └── waveform/                       — raw time-domain signal
├── 02_filtering/
│   ├── butterworth_bandpass_3_6kHz/    — papers [12], [13]   (needle-specific)
│   ├── butterworth_bandpass_300_16000/ — paper  [4]
│   ├── butterworth_highpass_75Hz/      — paper  [21]
│   ├── spectral_gating/                — papers [6], [10], [22]
│   ├── moving_average_20tap/           — papers [9], [15]
│   ├── baseline_removal_200tap/        — paper  [17]
│   ├── dwt_daubechies_filter/          — papers [6], [12], [18], [19], [22]
│   └── periodic_noise_subtraction/     — paper  [11]
├── 03_envelope/
│   ├── homomorphic/                    — papers [5], [8], [13]
│   ├── hilbert/                        — paper  [5]
│   └── rectification_averaging/        — papers [9], [15]
├── 04_segmentation/
│   ├── peak_detection_adaptive/        — papers [9], [15]
│   ├── fixed_window_100ms/             — paper  [17]
│   └── cusum/                          — papers [12], [16]
├── 05_time_frequency/
│   ├── stft_hamming_256/               — paper  [2]
│   ├── stft_hann_2048/                 — paper  [3]
│   ├── mel_spectrogram/                — papers [3], [9], [11], [15], [17], [24]
│   ├── cwt_morlet/                     — paper  [20]
│   └── cepstrum_transform/             — paper  [7]
├── 06_spectral/
│   ├── fft_spectrum/
│   ├── welch_psd/
│   ├── ar_yule_walker_psd/             — papers [12], [16]
│   ├── subband_energy_4bands/          — papers [18], [19]
│   ├── subband_energy_10bands/         — paper  [4]
│   └── freq_band_power_2bands/         — paper  [2]
├── 07_features/
│   ├── statistical/
│   ├── feature_vector_19/              — paper  [4]
│   └── fft_3freq/                      — paper  [23]
└── 08_idf/
    ├── idf_timeseries/                 — papers [18], [19], [22]
    └── idf_histogram/                  — papers [18], [19]

Usage
─────
    python needle_tissue_dsp.py <wavfile>
    python needle_tissue_dsp.py --compare <air.wav> <silicon.wav>
    python needle_tissue_dsp.py --list-methods

Requirements
────────────
    numpy, scipy, matplotlib, librosa, pywavelets
    Optional (better spectral gating): noisereduce
"""

from __future__ import annotations

import argparse
import sys
import wave as wave_mod
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import scipy.signal as sig
import scipy.stats as stats
import scipy.linalg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    warnings.warn("librosa not installed — Mel spectrogram will be skipped.")

try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False
    warnings.warn("pywavelets not installed — wavelet methods will be skipped.")

try:
    import noisereduce as nr
    HAS_NOISEREDUCE = True
except ImportError:
    HAS_NOISEREDUCE = False  # fallback implementation provided below


# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

CFG = {
    # ── Plot styling (dark, matches existing analyzer.py aesthetic) ────────
    "BG_COLOR":       "#0B0E14",
    "GRID_COLOR":     "#1A1F2B",
    "TEXT_COLOR":     "#D4D9E3",
    "WAVE_COLOR":     "#4FC3F7",   # sky blue
    "ENV_COLOR":      "#FFB74D",   # amber
    "ACCENT1":        "#64B5F6",
    "ACCENT2":        "#81C784",
    "ACCENT3":        "#FFD54F",
    "ACCENT4":        "#FF8A65",
    "ACCENT5":        "#CE93D8",
    "INSERT_COLOR":   "#EF5350",
    "WITHDRAW_COLOR": "#66BB6A",
    "CMAP_MEL":       "inferno",
    "CMAP_CWT":       "turbo",
    "CMAP_STFT":      "magma",
    "CMAP_CEP":       "viridis",
    "DPI":            160,
    "FIG_SCALE":      1.5,    # Global figure-size multiplier — bump up/down here.
    "FIG_FACECOLOR":  "#0B0E14",

    # ── Plotting limits ────────────────────────────────────────────────────
    "WAVE_MAX_POINTS": 20000,        # downsample for line plots only

    # ── Filter parameters (from review) ───────────────────────────────────
    "BPF_NEEDLE_LOW":   3000.0,       # papers [12], [13]
    "BPF_NEEDLE_HIGH":  6000.0,
    "BPF_NEEDLE_ORDER": 7,
    "BPF_WIDE_LOW":     300.0,        # paper [4]
    "BPF_WIDE_HIGH":    16000.0,
    "BPF_WIDE_ORDER":   4,
    "HPF_DC_CUTOFF":    75.0,         # paper [21]
    "HPF_DC_ORDER":     4,
    "MA_TAPS":          20,           # papers [9], [15]
    "MA_PASSES":        4,
    "BASELINE_TAPS":    200,          # paper [17]
    "BASELINE_PASSES":  4,
    "DWT_WAVELET":      "db4",
    "DWT_LEVELS":       10,
    "DWT_BPF_LOW":      5.0,          # papers [18], [19]
    "DWT_BPF_HIGH":     7000.0,
    "PERIODIC_PERIOD":  2048,         # paper [11]

    # ── Time-frequency parameters ──────────────────────────────────────────
    "STFT_HAMMING_WIN":  256,         # paper [2]
    "STFT_HAMMING_HOP":  128,
    "STFT_HANN_WIN":     2048,        # paper [3]
    "STFT_HANN_OVERLAP": 0.75,
    "MEL_BINS":          64,          # paper [11]; 256 is also common
    "MEL_N_FFT":         1024,
    "MEL_HOP":           512,
    "CWT_WAVELET":       "cmor1.5-1.0",
    "CWT_N_FREQS":       128,
    "CWT_MAX_TIME_SAMPLES": 4096,   # decimate signal to this length before CWT (memory cap)
    "CEPSTRUM_NFFT":     2 ** 14,     # paper [7]

    # ── Segmentation parameters ────────────────────────────────────────────
    "FIXED_WIN_MS":      100,         # paper [17]
    "FIXED_OVERLAP":     0.75,
    "PEAK_CHUNK_MS":     100,         # papers [9], [15]
    "PEAK_JITTER":       0.25,        # ±25% random displacement
    "CUSUM_K":           0.5,
    "CUSUM_H":           5.0,

    # ── Statistical-features segmentation ──────────────────────────────────
    "FEAT_SEG_MS":       200,

    # ── AR / Yule-Walker ───────────────────────────────────────────────────
    "AR_ORDER":          40,          # paper [16]

    # ── Sub-bands ──────────────────────────────────────────────────────────
    # Papers [18], [19]
    "BANDS_4": [
        ("VLF",  0.0,    116.0,  "#64B5F6"),
        ("LF",   116.0,  286.0,  "#81C784"),
        ("MF",   286.0,  1300.0, "#FFD54F"),
        ("HF",   1300.0, 7000.0, "#FF8A65"),
    ],
    # Paper [4] — 1 kHz bins from 0 to 10 kHz
    "BANDS_10": [(f"B{i+1}", i*1000.0, (i+1)*1000.0,
                  ["#64B5F6", "#81C784", "#FFD54F", "#FF8A65", "#CE93D8",
                   "#4FC3F7", "#A5D6A7", "#FFE082", "#FFAB91", "#B39DDB"][i])
                 for i in range(10)],
    # Paper [2]
    "BANDS_2": [
        ("Low (50–500 Hz)",    50.0,   500.0,  "#64B5F6"),
        ("High (500–1500 Hz)", 500.0, 1500.0,  "#FF8A65"),
    ],

    # ── Paper [23] — FFT amplitudes at fixed frequencies ────────────────────
    "FFT_3FREQ_TARGETS": [500.0, 1000.0, 1500.0],
    "FFT_3FREQ_FRAME_S": 0.1,
}


# ═════════════════════════════════════════════════════════════════════════════
# I/O UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def ask_sample_rate(default: int = 16000) -> int:
    while True:
        try:
            s = input(f"  Sample rate (Hz) [default {default}]: ").strip()
            return int(s) if s else default
        except ValueError:
            print("  ⚠️  Please enter a valid integer.")


def load_audio_file(file_path: Path) -> Tuple[np.ndarray, int, dict]:
    """Load .wav / .npy / .txt / .csv → (waveform, sr, metadata)."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    suffix = file_path.suffix.lower()
    sr: int = 16000
    metadata: dict = {}

    if suffix == ".wav":
        with wave_mod.open(str(file_path), "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            n_frames   = wf.getnframes()
            raw        = wf.readframes(n_frames)
            sw         = wf.getsampwidth()
            if sw == 2:
                dtype = np.int16
            elif sw == 4:
                dtype = np.int32
            else:
                dtype = np.int8
            waveform = np.frombuffer(raw, dtype=dtype).astype(np.float64)
            if n_channels > 1:
                waveform = waveform.reshape(-1, n_channels).mean(axis=1)
            # Normalise integer ranges to ±1 for consistency
            if dtype == np.int16:
                waveform /= 32768.0
            elif dtype == np.int32:
                waveform /= 2147483648.0
            elif dtype == np.int8:
                waveform /= 128.0
        print(f"  📄  WAV — {sr} Hz, {n_frames:,} samples, {n_channels} ch")

    elif suffix == ".npy":
        waveform = np.load(str(file_path)).astype(np.float64)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=tuple(range(waveform.ndim - 1)))
        sr = ask_sample_rate()
        print(f"  📄  NPY — {len(waveform):,} samples")

    elif suffix in (".txt", ".csv", ".tsv"):
        try:
            waveform = np.loadtxt(str(file_path))
        except Exception:
            waveform = np.loadtxt(str(file_path), delimiter=",")
        if waveform.ndim > 1:
            waveform = waveform[:, 0]
        waveform = waveform.astype(np.float64)
        sr = ask_sample_rate()
        print(f"  📄  TEXT — {len(waveform):,} samples")

    else:
        raise ValueError(f"Unsupported format: '{suffix}'. Use .wav/.npy/.txt/.csv")

    waveform = np.asarray(waveform, dtype=np.float64).ravel()

    metadata = {
        "sample_rate": sr,
        "duration":    len(waveform) / sr,
        "tissue_type": file_path.stem,
        "file_path":   str(file_path),
    }
    return waveform, sr, metadata


def setup_dir(parent: Path, *parts: str) -> Path:
    """Create and return a sub-directory chain under `parent`."""
    out = parent
    for p in parts:
        out = out / p
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_csv(out_dir: Path, name: str, header: str,
             data: np.ndarray, fmt: str = "%.8f") -> None:
    path = out_dir / f"{name}.csv"
    np.savetxt(str(path), data, delimiter=",", header=header, comments="", fmt=fmt)
    print(f"    💾  CSV → {path.relative_to(out_dir.parents[2])}")


def save_wav(out_dir: Path, name: str, signal: np.ndarray, sr: int,
             normalize: bool = True, peak: float = 0.95) -> None:
    """Save a 1-D signal as a 16-bit PCM mono WAV file.

    Filtered outputs are written so they can be loaded back into audio tools,
    re-played, or chained into downstream analysis. The peak is normalised to
    `peak` of full-scale by default to avoid clipping; set `normalize=False`
    to preserve raw amplitudes (truncated to int16 range).
    """
    path = out_dir / f"{name}.wav"
    y = np.asarray(signal, dtype=np.float64).ravel()
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    if normalize:
        pk = float(np.max(np.abs(y)))
        if pk > 0:
            y = y * (peak / pk)

    # Clip then convert to int16
    y = np.clip(y, -1.0, 1.0)
    pcm = (y * 32767.0).astype(np.int16)

    with wave_mod.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)             # 16-bit
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())

    rel = (path.relative_to(out_dir.parents[2])
           if len(out_dir.parents) >= 3 else path)
    print(f"    🔊  WAV → {rel}  ({sr} Hz, 16-bit mono"
          + (", peak-normalised)" if normalize else ", raw)"))


def save_2d_csv(out_dir: Path, name: str,
                row_axis: np.ndarray, col_axis: np.ndarray,
                matrix: np.ndarray, row_label: str = "freq_hz",
                col_prefix: str = "t",
                csv_cell_threshold: int = 200_000) -> None:
    """Save a 2-D matrix with axis labels.

    Small matrices → human-readable CSV (rows × cols with labelled header).
    Large matrices → compact binary .npz (matrix + axes + label) so dense
    scalograms / spectrograms don't blow up disk and memory.
    """
    n_cells = int(matrix.shape[0]) * int(matrix.shape[1])

    if n_cells <= csv_cell_threshold:
        path = out_dir / f"{name}.csv"
        col_headers = ",".join(f"{col_prefix}={c:.6f}" for c in col_axis)
        header = f"{row_label},{col_headers}"
        data = np.column_stack([row_axis, matrix])
        np.savetxt(str(path), data, delimiter=",", header=header,
                   comments="", fmt="%.6f")
        rel = path.relative_to(out_dir.parents[2]) if len(out_dir.parents) >= 3 else path
        print(f"    💾  CSV → {rel}  [{matrix.shape[0]}×{matrix.shape[1]}]")
    else:
        path = out_dir / f"{name}.npz"
        np.savez_compressed(str(path),
                            matrix=matrix.astype(np.float32),
                            row_axis=np.asarray(row_axis, dtype=np.float32),
                            col_axis=np.asarray(col_axis, dtype=np.float32),
                            row_label=row_label, col_prefix=col_prefix)
        rel = path.relative_to(out_dir.parents[2]) if len(out_dir.parents) >= 3 else path
        print(f"    💾  NPZ → {rel}  [{matrix.shape[0]}×{matrix.shape[1]}, "
              f"compact binary — load with np.load(...)]")


# ═════════════════════════════════════════════════════════════════════════════
# PLOTTING UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def _fs(w: float, h: float) -> Tuple[float, float]:
    """Apply the global FIG_SCALE multiplier to a (width, height) tuple."""
    s = float(CFG.get("FIG_SCALE", 1.0))
    return (w * s, h * s)


def apply_dark_style(ax) -> None:
    ax.set_facecolor(CFG["BG_COLOR"])
    ax.tick_params(colors=CFG["TEXT_COLOR"], labelsize=9)
    for which in ("x", "y"):
        getattr(ax, f"{which}axis").label.set_color(CFG["TEXT_COLOR"])
    ax.title.set_color(CFG["TEXT_COLOR"])
    for spine in ax.spines.values():
        spine.set_color(CFG["GRID_COLOR"])
    ax.grid(True, color=CFG["GRID_COLOR"], linewidth=0.4, alpha=0.7)


def style_colorbar(cb) -> None:
    cb.set_label(cb.ax.get_ylabel(), color=CFG["TEXT_COLOR"])
    cb.ax.yaxis.set_tick_params(color=CFG["TEXT_COLOR"])
    plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color=CFG["TEXT_COLOR"])
    cb.outline.set_edgecolor(CFG["GRID_COLOR"])


def save_fig(fig, out_dir: Path, name: str = "figure") -> None:
    path = out_dir / f"{name}.png"
    fig.savefig(str(path), dpi=CFG["DPI"], bbox_inches="tight",
                facecolor=CFG["FIG_FACECOLOR"])
    plt.close(fig)
    # Print a path that's friendly to read but works regardless of depth.
    try:
        rel = path.relative_to(out_dir.parents[2])
    except (IndexError, ValueError):
        rel = path.name if not out_dir.name else Path(out_dir.name) / path.name
    print(f"    🖼   PNG → {rel}")


def downsample_for_plot(t: np.ndarray, y: np.ndarray,
                        max_pts: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """Min-max downsample for fast line plotting of long signals."""
    if max_pts is None:
        max_pts = CFG["WAVE_MAX_POINTS"]
    n = len(y)
    if n <= max_pts:
        return t, y
    chunk = max(1, n // (max_pts // 2))
    n_chunks = n // chunk
    t_ds, y_ds = [], []
    for i in range(n_chunks):
        a, b = i * chunk, (i + 1) * chunk
        seg = y[a:b]
        ts  = t[a:b]
        i_min, i_max = int(np.argmin(seg)), int(np.argmax(seg))
        if i_min < i_max:
            t_ds.extend([ts[i_min], ts[i_max]])
            y_ds.extend([seg[i_min], seg[i_max]])
        else:
            t_ds.extend([ts[i_max], ts[i_min]])
            y_ds.extend([seg[i_max], seg[i_min]])
    return np.asarray(t_ds), np.asarray(y_ds)


# ═════════════════════════════════════════════════════════════════════════════
# RAW SIGNAL EXPORT
# ═════════════════════════════════════════════════════════════════════════════

def export_raw_waveform(signal: np.ndarray, sr: int, base: Path,
                        label: str) -> None:
    """01_raw/waveform/  — raw time-domain signal."""
    out = setup_dir(base, "01_raw", "waveform")
    print("\n  ▸ 01_raw / waveform")
    t = np.arange(len(signal)) / sr

    fig, ax = plt.subplots(figsize=_fs(14, 4.5), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    t_ds, y_ds = downsample_for_plot(t, signal)
    ax.plot(t_ds, y_ds, color=CFG["WAVE_COLOR"], linewidth=0.4, alpha=0.85)
    ax.set_title(f"Raw Waveform [{label}]  —  sr={sr} Hz, "
                 f"{len(signal):,} samples, {len(signal)/sr:.2f} s")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    save_fig(fig, out, "figure")

    save_csv(out, "waveform", "time_s,amplitude",
             np.column_stack([t, signal]))


# ═════════════════════════════════════════════════════════════════════════════
# 02_FILTERING — DENOISING METHODS
# ═════════════════════════════════════════════════════════════════════════════

def _safe_high_cutoff(high: float, sr: int) -> float:
    """Clamp upper cutoff to slightly below Nyquist."""
    nyq = 0.5 * sr
    return min(high, 0.95 * nyq)


def _plot_filter_result(signal: np.ndarray, filtered: np.ndarray, sr: int,
                        title: str, out: Path,
                        freq_response: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> None:
    """Common filter-result figure: original (top) + filtered (middle) + freq response (bottom)."""
    t = np.arange(len(signal)) / sr
    fig = plt.figure(figsize=_fs(14, 9), facecolor=CFG["FIG_FACECOLOR"])
    if freq_response is not None:
        gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1.2, 1], hspace=0.45)
        ax1, ax2, ax3 = [fig.add_subplot(gs[i]) for i in range(3)]
    else:
        gs = fig.add_gridspec(2, 1, hspace=0.4)
        ax1, ax2 = [fig.add_subplot(gs[i]) for i in range(2)]
        ax3 = None

    for ax in (ax1, ax2):
        apply_dark_style(ax)

    t_ds_o, y_ds_o = downsample_for_plot(t, signal)
    t_ds_f, y_ds_f = downsample_for_plot(t, filtered)
    ax1.plot(t_ds_o, y_ds_o, color=CFG["ACCENT5"], linewidth=0.4, alpha=0.85)
    ax1.set_title("Original signal", color=CFG["TEXT_COLOR"], fontsize=10)
    ax1.set_ylabel("Amplitude")

    ax2.plot(t_ds_f, y_ds_f, color=CFG["WAVE_COLOR"], linewidth=0.4, alpha=0.9)
    ax2.set_title("Filtered signal", color=CFG["TEXT_COLOR"], fontsize=10)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Amplitude")

    if ax3 is not None and freq_response is not None:
        apply_dark_style(ax3)
        w, h = freq_response
        with np.errstate(divide="ignore"):
            mag_db = 20 * np.log10(np.abs(h) + 1e-12)
        ax3.plot(w, mag_db, color=CFG["ACCENT3"], linewidth=1.2)
        ax3.set_title("Filter frequency response", color=CFG["TEXT_COLOR"], fontsize=10)
        ax3.set_xlabel("Frequency (Hz)")
        ax3.set_ylabel("Magnitude (dB)")
        ax3.set_xlim(0, sr / 2)
        ax3.set_ylim(-80, 5)

    fig.suptitle(title, color=CFG["TEXT_COLOR"], fontsize=12, y=0.995)
    save_fig(fig, out, "figure")


def filter_butterworth_bandpass_needle(signal: np.ndarray, sr: int,
                                       base: Path, label: str) -> np.ndarray:
    """02_filtering/butterworth_bandpass_3_6kHz/ — papers [12], [13]."""
    out = setup_dir(base, "02_filtering", "butterworth_bandpass_3_6kHz")
    print("\n  ▸ 02_filtering / butterworth_bandpass_3_6kHz  (papers 12, 13)")

    low  = CFG["BPF_NEEDLE_LOW"]
    high = _safe_high_cutoff(CFG["BPF_NEEDLE_HIGH"], sr)
    order = CFG["BPF_NEEDLE_ORDER"]

    if low >= high:
        print(f"    ⚠️  sr={sr} too low for {low}–{CFG['BPF_NEEDLE_HIGH']} Hz BPF — skipped.")
        return signal

    sos = sig.butter(order, [low, high], btype="bandpass", fs=sr, output="sos")
    filtered = sig.sosfiltfilt(sos, signal)

    w, h = sig.sosfreqz(sos, worN=4096, fs=sr)
    _plot_filter_result(signal, filtered, sr,
                        f"Butterworth BPF {low:.0f}–{high:.0f} Hz, order {order}  [needle band]",
                        out, freq_response=(w, h))

    t = np.arange(len(filtered)) / sr
    save_csv(out, "filtered_signal", "time_s,amplitude",
             np.column_stack([t, filtered]))
    save_csv(out, "frequency_response", "freq_hz,magnitude_db",
             np.column_stack([w, 20 * np.log10(np.abs(h) + 1e-12)]))
    save_wav(out, "filtered_signal", filtered, sr)
    return filtered


def filter_butterworth_bandpass_wide(signal: np.ndarray, sr: int,
                                     base: Path, label: str) -> np.ndarray:
    """02_filtering/butterworth_bandpass_300_16000/ — paper [4]."""
    out = setup_dir(base, "02_filtering", "butterworth_bandpass_300_16000")
    print("\n  ▸ 02_filtering / butterworth_bandpass_300_16000  (paper 4)")

    low  = CFG["BPF_WIDE_LOW"]
    high = _safe_high_cutoff(CFG["BPF_WIDE_HIGH"], sr)
    order = CFG["BPF_WIDE_ORDER"]

    if low >= high:
        print(f"    ⚠️  sr={sr} too low — skipped.")
        return signal

    sos = sig.butter(order, [low, high], btype="bandpass", fs=sr, output="sos")
    filtered = sig.sosfiltfilt(sos, signal)

    w, h = sig.sosfreqz(sos, worN=4096, fs=sr)
    _plot_filter_result(signal, filtered, sr,
                        f"Butterworth BPF {low:.0f}–{high:.0f} Hz, order {order}  [wide band]",
                        out, freq_response=(w, h))

    t = np.arange(len(filtered)) / sr
    save_csv(out, "filtered_signal", "time_s,amplitude",
             np.column_stack([t, filtered]))
    save_wav(out, "filtered_signal", filtered, sr)
    return filtered


def filter_butterworth_highpass_dc(signal: np.ndarray, sr: int,
                                   base: Path, label: str) -> np.ndarray:
    """02_filtering/butterworth_highpass_75Hz/ — paper [21]."""
    out = setup_dir(base, "02_filtering", "butterworth_highpass_75Hz")
    print("\n  ▸ 02_filtering / butterworth_highpass_75Hz  (paper 21)")

    cutoff = CFG["HPF_DC_CUTOFF"]
    order  = CFG["HPF_DC_ORDER"]
    sos = sig.butter(order, cutoff, btype="highpass", fs=sr, output="sos")
    filtered = sig.sosfiltfilt(sos, signal)

    w, h = sig.sosfreqz(sos, worN=4096, fs=sr)
    _plot_filter_result(signal, filtered, sr,
                        f"Butterworth HPF {cutoff} Hz, order {order}  [DC-block]",
                        out, freq_response=(w, h))

    t = np.arange(len(filtered)) / sr
    save_csv(out, "filtered_signal", "time_s,amplitude",
             np.column_stack([t, filtered]))
    save_wav(out, "filtered_signal", filtered, sr)
    return filtered


def filter_spectral_gating(signal: np.ndarray, sr: int,
                           base: Path, label: str) -> np.ndarray:
    """02_filtering/spectral_gating/ — papers [6], [10], [22].

    Frequency-dependent noise-floor gating. Uses `noisereduce` if available,
    otherwise a basic implementation (estimate noise PSD from quietest frames,
    apply soft Wiener mask in STFT domain).
    """
    out = setup_dir(base, "02_filtering", "spectral_gating")
    print("\n  ▸ 02_filtering / spectral_gating  (papers 6, 10, 22)")

    if HAS_NOISEREDUCE:
        try:
            filtered = nr.reduce_noise(y=signal.astype(np.float32),
                                       sr=sr, stationary=False).astype(np.float64)
            print("    ✓ Used noisereduce.reduce_noise (non-stationary)")
        except Exception as e:
            print(f"    ⚠️  noisereduce failed ({e}); using fallback.")
            filtered = _spectral_gating_fallback(signal, sr)
    else:
        print("    ℹ  noisereduce not installed — using fallback implementation.")
        filtered = _spectral_gating_fallback(signal, sr)

    _plot_filter_result(signal, filtered, sr,
                        "Spectral gating (frequency-dependent noise floor)",
                        out)

    t = np.arange(len(filtered)) / sr
    save_csv(out, "filtered_signal", "time_s,amplitude",
             np.column_stack([t, filtered]))
    save_wav(out, "filtered_signal", filtered, sr)
    return filtered


def _spectral_gating_fallback(signal: np.ndarray, sr: int,
                              n_fft: int = 2048, hop: int = 512,
                              n_std: float = 1.5) -> np.ndarray:
    """Basic spectral gating: estimate noise floor from lowest-energy frames."""
    f, t_stft, Z = sig.stft(signal, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                            window="hann", padded=True, boundary="zeros")
    mag   = np.abs(Z)
    phase = np.angle(Z)
    # Estimate noise floor: take 20% lowest-energy frames per frequency bin
    n_frames = mag.shape[1]
    n_noise  = max(1, int(0.2 * n_frames))
    sorted_mag = np.sort(mag, axis=1)
    noise_mean = sorted_mag[:, :n_noise].mean(axis=1)
    noise_std  = sorted_mag[:, :n_noise].std(axis=1)
    threshold  = (noise_mean + n_std * noise_std)[:, None]
    # Soft mask
    mask = mag / (mag + threshold + 1e-12)
    Z_clean = mask * mag * np.exp(1j * phase)
    _, x_clean = sig.istft(Z_clean, fs=sr, nperseg=n_fft, noverlap=n_fft - hop,
                           window="hann")
    # Match length
    if len(x_clean) > len(signal):
        x_clean = x_clean[:len(signal)]
    elif len(x_clean) < len(signal):
        x_clean = np.pad(x_clean, (0, len(signal) - len(x_clean)))
    return x_clean


def filter_moving_average_envelope(signal: np.ndarray, sr: int,
                                   base: Path, label: str) -> np.ndarray:
    """02_filtering/moving_average_20tap/ — papers [9], [15]."""
    out = setup_dir(base, "02_filtering", "moving_average_20tap")
    print("\n  ▸ 02_filtering / moving_average_20tap  (papers 9, 15)")

    taps   = CFG["MA_TAPS"]
    passes = CFG["MA_PASSES"]
    rectified = np.abs(signal)
    smoothed  = rectified.copy()
    kernel = np.ones(taps) / taps
    for _ in range(passes):
        smoothed = np.convolve(smoothed, kernel, mode="same")

    t = np.arange(len(signal)) / sr
    fig, ax = plt.subplots(figsize=_fs(14, 5), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    t_ds, y_ds = downsample_for_plot(t, rectified)
    ax.plot(t_ds, y_ds, color=CFG["ACCENT5"], linewidth=0.3, alpha=0.5,
            label="|x[n]| (rectified)")
    t_ds2, y_ds2 = downsample_for_plot(t, smoothed)
    ax.plot(t_ds2, y_ds2, color=CFG["ENV_COLOR"], linewidth=1.2,
            label=f"Envelope ({taps}-tap × {passes})")
    ax.set_title(f"Moving-average envelope: {taps}-tap kernel applied {passes}× to |x[n]|",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
              edgecolor=CFG["GRID_COLOR"])
    save_fig(fig, out, "figure")

    save_csv(out, "envelope", "time_s,envelope",
             np.column_stack([t, smoothed]))
    save_wav(out, "envelope", smoothed, sr)
    return smoothed


def filter_baseline_removal(signal: np.ndarray, sr: int,
                            base: Path, label: str) -> np.ndarray:
    """02_filtering/baseline_removal_200tap/ — paper [17]."""
    out = setup_dir(base, "02_filtering", "baseline_removal_200tap")
    print("\n  ▸ 02_filtering / baseline_removal_200tap  (paper 17)")

    taps   = CFG["BASELINE_TAPS"]
    passes = CFG["BASELINE_PASSES"]
    baseline = signal.copy()
    kernel = np.ones(taps) / taps
    for _ in range(passes):
        baseline = np.convolve(baseline, kernel, mode="same")
    detrended = signal - baseline

    t = np.arange(len(signal)) / sr
    fig, axes = plt.subplots(3, 1, figsize=_fs(14, 9), facecolor=CFG["FIG_FACECOLOR"],
                             sharex=True)
    for ax in axes:
        apply_dark_style(ax)
    t_d, y_d = downsample_for_plot(t, signal)
    axes[0].plot(t_d, y_d, color=CFG["ACCENT5"], linewidth=0.4, alpha=0.85)
    axes[0].set_title("Original signal", color=CFG["TEXT_COLOR"], fontsize=10)
    axes[0].set_ylabel("Amplitude")

    t_d, y_d = downsample_for_plot(t, baseline)
    axes[1].plot(t_d, y_d, color=CFG["ACCENT3"], linewidth=1.0)
    axes[1].set_title(f"Estimated baseline (MA {taps}-tap × {passes})",
                      color=CFG["TEXT_COLOR"], fontsize=10)
    axes[1].set_ylabel("Amplitude")

    t_d, y_d = downsample_for_plot(t, detrended)
    axes[2].plot(t_d, y_d, color=CFG["WAVE_COLOR"], linewidth=0.4, alpha=0.9)
    axes[2].set_title("Detrended signal (original − baseline)",
                      color=CFG["TEXT_COLOR"], fontsize=10)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Amplitude")
    save_fig(fig, out, "figure")

    save_csv(out, "detrended_signal", "time_s,amplitude",
             np.column_stack([t, detrended]))
    save_csv(out, "baseline", "time_s,baseline",
             np.column_stack([t, baseline]))
    save_wav(out, "detrended_signal", detrended, sr)
    return detrended


def filter_dwt_daubechies(signal: np.ndarray, sr: int,
                          base: Path, label: str) -> np.ndarray:
    """02_filtering/dwt_daubechies_filter/ — papers [6], [12], [18], [19], [22].

    Decompose with Daubechies-4 wavelet, retain only the high-energy detail
    bands, and reconstruct.
    """
    out = setup_dir(base, "02_filtering", "dwt_daubechies_filter")
    print("\n  ▸ 02_filtering / dwt_daubechies_filter  (papers 6, 12, 18, 19, 22)")

    if not HAS_PYWT:
        print("    ⚠️  pywavelets not installed — skipping.")
        return signal

    wavelet = CFG["DWT_WAVELET"]
    max_lvl = pywt.dwt_max_level(len(signal), pywt.Wavelet(wavelet).dec_len)
    levels  = min(CFG["DWT_LEVELS"], max_lvl)

    coeffs = pywt.wavedec(signal, wavelet, level=levels)
    # cA_levels, cD_levels, ..., cD_1
    energies = [float(np.sum(c.astype(np.float64) ** 2)) for c in coeffs]
    total_energy = sum(energies)
    energy_frac = [e / total_energy for e in energies]

    # Keep bands whose energy fraction > 1% (drop the noisiest scales)
    keep = [ef > 0.01 for ef in energy_frac]
    new_coeffs = [c if k else np.zeros_like(c) for c, k in zip(coeffs, keep)]
    reconstructed = pywt.waverec(new_coeffs, wavelet)
    if len(reconstructed) > len(signal):
        reconstructed = reconstructed[:len(signal)]
    elif len(reconstructed) < len(signal):
        reconstructed = np.pad(reconstructed, (0, len(signal) - len(reconstructed)))

    # ── Figure: bar chart of band energies + filtered signal ─────────────
    band_labels = [f"cA{levels}"] + [f"cD{levels - i}" for i in range(levels)]
    band_freqs  = [f"≤{sr/2**(levels+1):.0f} Hz"] + \
                  [f"{sr/2**(levels+1-i):.0f}–{sr/2**(levels-i):.0f} Hz" for i in range(levels)]

    fig = plt.figure(figsize=_fs(14, 9), facecolor=CFG["FIG_FACECOLOR"])
    gs  = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.4)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    apply_dark_style(ax1)
    apply_dark_style(ax2)

    bar_colors = [CFG["WAVE_COLOR"] if k else CFG["GRID_COLOR"] for k in keep]
    x = np.arange(len(band_labels))
    ax1.bar(x, energy_frac, color=bar_colors, alpha=0.85, edgecolor=CFG["TEXT_COLOR"])
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{lbl}\n{frq}" for lbl, frq in zip(band_labels, band_freqs)],
                        color=CFG["TEXT_COLOR"], fontsize=7, rotation=30, ha="right")
    ax1.set_ylabel("Energy fraction")
    ax1.set_title(f"DWT band energies ({wavelet}, {levels} levels) — kept = blue, discarded = grey",
                  color=CFG["TEXT_COLOR"])

    t = np.arange(len(signal)) / sr
    t_d, y_d = downsample_for_plot(t, reconstructed)
    ax2.plot(t_d, y_d, color=CFG["WAVE_COLOR"], linewidth=0.4, alpha=0.9)
    ax2.set_title("Reconstructed signal (high-energy bands only)",
                  color=CFG["TEXT_COLOR"])
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Amplitude")
    save_fig(fig, out, "figure")

    save_csv(out, "filtered_signal", "time_s,amplitude",
             np.column_stack([t, reconstructed]))
    save_wav(out, "filtered_signal", reconstructed, sr)

    band_data = np.array([[i, energies[i], energy_frac[i], int(keep[i])]
                          for i in range(len(energies))])
    save_csv(out, "band_energies",
             "band_index,energy,energy_fraction,kept",
             band_data, fmt="%.6f")
    return reconstructed


def filter_periodic_noise_subtraction(signal: np.ndarray, sr: int,
                                      base: Path, label: str) -> np.ndarray:
    """02_filtering/periodic_noise_subtraction/ — paper [11].

    ECG-inspired: identify a periodic noise pattern of period P samples, build
    a median template across aligned segments, subtract from the time-domain
    signal.
    """
    out = setup_dir(base, "02_filtering", "periodic_noise_subtraction")
    print("\n  ▸ 02_filtering / periodic_noise_subtraction  (paper 11)")

    P = CFG["PERIODIC_PERIOD"]
    n = len(signal)
    n_periods = n // P
    if n_periods < 4:
        print(f"    ⚠️  Signal too short ({n} samples) for period {P} — skipped.")
        return signal

    segments = signal[:n_periods * P].reshape(n_periods, P)
    template = np.median(segments, axis=0)

    cleaned = signal.copy()
    for k in range(n_periods):
        cleaned[k * P:(k + 1) * P] -= template
    # Tail samples (< P) keep original or subtract template prefix
    tail = n - n_periods * P
    if tail > 0:
        cleaned[n_periods * P:] -= template[:tail]

    t = np.arange(n) / sr
    fig = plt.figure(figsize=_fs(14, 9), facecolor=CFG["FIG_FACECOLOR"])
    gs  = fig.add_gridspec(3, 1, height_ratios=[1, 0.8, 1], hspace=0.45)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])
    for ax in (ax1, ax2, ax3):
        apply_dark_style(ax)

    t_d, y_d = downsample_for_plot(t, signal)
    ax1.plot(t_d, y_d, color=CFG["ACCENT5"], linewidth=0.4, alpha=0.85)
    ax1.set_title("Original signal", color=CFG["TEXT_COLOR"], fontsize=10)
    ax1.set_ylabel("Amplitude")

    t_tmpl = np.arange(P) / sr
    ax2.plot(t_tmpl, template, color=CFG["ACCENT3"], linewidth=1.0)
    ax2.set_title(f"Periodic noise template (median across {n_periods} segments, "
                  f"period = {P} samples = {P/sr*1000:.1f} ms)",
                  color=CFG["TEXT_COLOR"], fontsize=10)
    ax2.set_xlabel("Time within period (s)")
    ax2.set_ylabel("Amplitude")

    t_d, y_d = downsample_for_plot(t, cleaned)
    ax3.plot(t_d, y_d, color=CFG["WAVE_COLOR"], linewidth=0.4, alpha=0.9)
    ax3.set_title("Cleaned signal (template subtracted)",
                  color=CFG["TEXT_COLOR"], fontsize=10)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Amplitude")
    save_fig(fig, out, "figure")

    save_csv(out, "cleaned_signal", "time_s,amplitude",
             np.column_stack([t, cleaned]))
    save_csv(out, "noise_template", "sample_idx,amplitude",
             np.column_stack([np.arange(P), template]))
    save_wav(out, "cleaned_signal", cleaned, sr)
    return cleaned


# ═════════════════════════════════════════════════════════════════════════════
# 03_ENVELOPE — ENVELOPE EXTRACTION METHODS
# ═════════════════════════════════════════════════════════════════════════════

def envelope_homomorphic(signal: np.ndarray, sr: int,
                         base: Path, label: str) -> np.ndarray:
    """03_envelope/homomorphic/ — papers [5], [8], [13].

    Hilbert-transform-based homomorphic envelope: log of analytic-signal
    magnitude, low-pass filtered in cepstral domain, exponentiated.
    """
    out = setup_dir(base, "03_envelope", "homomorphic")
    print("\n  ▸ 03_envelope / homomorphic  (papers 5, 8, 13)")

    analytic = sig.hilbert(signal)
    inst_mag = np.abs(analytic) + 1e-12
    log_mag  = np.log(inst_mag)
    # Low-pass smoothing in time domain on log-magnitude
    cutoff = max(1.0, min(50.0, sr / 200))
    sos = sig.butter(4, cutoff, btype="lowpass", fs=sr, output="sos")
    log_smooth = sig.sosfiltfilt(sos, log_mag)
    envelope   = np.exp(log_smooth)

    t = np.arange(len(signal)) / sr
    fig, axes = plt.subplots(2, 1, figsize=_fs(14, 7), facecolor=CFG["FIG_FACECOLOR"],
                             sharex=True)
    for ax in axes:
        apply_dark_style(ax)
    t_d, y_d = downsample_for_plot(t, signal)
    axes[0].plot(t_d, y_d, color=CFG["ACCENT5"], linewidth=0.35, alpha=0.7,
                 label="Signal")
    t_d, y_d = downsample_for_plot(t, envelope)
    axes[0].plot(t_d, y_d, color=CFG["ENV_COLOR"], linewidth=1.4,
                 label="Homomorphic envelope")
    axes[0].set_title("Homomorphic envelope (papers 5, 8, 13)",
                      color=CFG["TEXT_COLOR"])
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
                   edgecolor=CFG["GRID_COLOR"])

    axes[1].plot(t, log_mag, color=CFG["GRID_COLOR"], linewidth=0.3, alpha=0.6,
                 label="log |analytic(x)|")
    axes[1].plot(t, log_smooth, color=CFG["ACCENT3"], linewidth=1.0,
                 label=f"smoothed (LPF {cutoff:.1f} Hz)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("log magnitude")
    axes[1].set_title("Cepstral-domain log-magnitude smoothing",
                      color=CFG["TEXT_COLOR"], fontsize=10)
    axes[1].legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
                   edgecolor=CFG["GRID_COLOR"])
    save_fig(fig, out, "figure")

    save_csv(out, "envelope", "time_s,envelope",
             np.column_stack([t, envelope]))
    return envelope


def envelope_hilbert(signal: np.ndarray, sr: int,
                     base: Path, label: str) -> np.ndarray:
    """03_envelope/hilbert/ — paper [5]."""
    out = setup_dir(base, "03_envelope", "hilbert")
    print("\n  ▸ 03_envelope / hilbert  (paper 5)")

    analytic = sig.hilbert(signal)
    envelope = np.abs(analytic)
    inst_phase = np.unwrap(np.angle(analytic))
    inst_freq  = np.diff(inst_phase) / (2 * np.pi) * sr
    inst_freq  = np.concatenate([[inst_freq[0]], inst_freq])

    t = np.arange(len(signal)) / sr
    fig, axes = plt.subplots(2, 1, figsize=_fs(14, 7), facecolor=CFG["FIG_FACECOLOR"],
                             sharex=True)
    for ax in axes:
        apply_dark_style(ax)
    t_d, y_d = downsample_for_plot(t, signal)
    axes[0].plot(t_d, y_d, color=CFG["ACCENT5"], linewidth=0.35, alpha=0.7,
                 label="Signal")
    t_d, y_d = downsample_for_plot(t, envelope)
    axes[0].plot(t_d, y_d, color=CFG["ENV_COLOR"], linewidth=1.4,
                 label="|Hilbert(x)|")
    axes[0].set_title("Hilbert envelope (paper 5)", color=CFG["TEXT_COLOR"])
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
                   edgecolor=CFG["GRID_COLOR"])

    t_d, y_d = downsample_for_plot(t, inst_freq)
    # Clip to plausible range
    y_d = np.clip(y_d, 0, sr / 2)
    axes[1].plot(t_d, y_d, color=CFG["ACCENT3"], linewidth=0.5, alpha=0.85)
    axes[1].set_title("Instantaneous frequency", color=CFG["TEXT_COLOR"], fontsize=10)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_ylim(0, sr / 2)
    save_fig(fig, out, "figure")

    save_csv(out, "envelope", "time_s,envelope",
             np.column_stack([t, envelope]))
    save_csv(out, "instantaneous_frequency", "time_s,inst_freq_hz",
             np.column_stack([t, inst_freq]))
    return envelope


def envelope_rectification_averaging(signal: np.ndarray, sr: int,
                                     base: Path, label: str) -> np.ndarray:
    """03_envelope/rectification_averaging/ — papers [9], [15]."""
    out = setup_dir(base, "03_envelope", "rectification_averaging")
    print("\n  ▸ 03_envelope / rectification_averaging  (papers 9, 15)")

    taps   = CFG["MA_TAPS"]
    passes = CFG["MA_PASSES"]
    rectified = np.abs(signal)
    envelope = rectified.copy()
    kernel = np.ones(taps) / taps
    for _ in range(passes):
        envelope = np.convolve(envelope, kernel, mode="same")

    t = np.arange(len(signal)) / sr
    fig, ax = plt.subplots(figsize=_fs(14, 5), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    t_d, y_d = downsample_for_plot(t, signal)
    ax.plot(t_d, y_d, color=CFG["WAVE_COLOR"], linewidth=0.3, alpha=0.45,
            label="Signal")
    t_d, y_d = downsample_for_plot(t, rectified)
    ax.plot(t_d, y_d, color=CFG["ACCENT5"], linewidth=0.3, alpha=0.5,
            label="|x[n]|")
    t_d, y_d = downsample_for_plot(t, envelope)
    ax.plot(t_d, y_d, color=CFG["ENV_COLOR"], linewidth=1.4,
            label=f"Envelope (MA {taps}-tap × {passes})")
    ax.set_title("Rectification + averaging envelope (papers 9, 15)",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
              edgecolor=CFG["GRID_COLOR"])
    save_fig(fig, out, "figure")

    save_csv(out, "envelope", "time_s,envelope",
             np.column_stack([t, envelope]))
    return envelope


# ═════════════════════════════════════════════════════════════════════════════
# 04_SEGMENTATION
# ═════════════════════════════════════════════════════════════════════════════

def segment_peak_detection_adaptive(signal: np.ndarray, sr: int,
                                    base: Path, label: str,
                                    envelope: Optional[np.ndarray] = None) -> np.ndarray:
    """04_segmentation/peak_detection_adaptive/ — papers [9], [15].

    Adaptive threshold θ = μ + σ on envelope; each peak anchors a 100 ms chunk
    with ±25 % random displacement.
    """
    out = setup_dir(base, "04_segmentation", "peak_detection_adaptive")
    print("\n  ▸ 04_segmentation / peak_detection_adaptive  (papers 9, 15)")

    if envelope is None:
        # Fall back to rect+avg envelope if not supplied
        rectified = np.abs(signal)
        envelope = rectified
        kernel = np.ones(CFG["MA_TAPS"]) / CFG["MA_TAPS"]
        for _ in range(CFG["MA_PASSES"]):
            envelope = np.convolve(envelope, kernel, mode="same")

    mu = float(np.mean(envelope))
    sd = float(np.std(envelope))
    threshold = mu + sd

    min_dist = max(1, int(0.05 * sr))   # 50 ms minimum spacing
    peak_indices, _ = sig.find_peaks(envelope, height=threshold, distance=min_dist)

    chunk_ms = CFG["PEAK_CHUNK_MS"]
    chunk_n  = int(chunk_ms * sr / 1000)
    half_chunk = chunk_n // 2
    rng = np.random.default_rng(seed=42)

    segments = []
    seg_meta = []
    for pk in peak_indices:
        offset = int(rng.uniform(-CFG["PEAK_JITTER"], CFG["PEAK_JITTER"]) * chunk_n)
        center = int(np.clip(pk + offset, half_chunk, len(signal) - half_chunk))
        a, b = center - half_chunk, center + half_chunk
        seg = signal[a:b]
        if len(seg) == chunk_n:
            segments.append(seg)
            seg_meta.append((pk, center, a, b))

    print(f"    ✓ {len(peak_indices)} peaks  →  {len(segments)} segments "
          f"of {chunk_ms} ms")

    t = np.arange(len(signal)) / sr
    fig, axes = plt.subplots(2, 1, figsize=_fs(14, 7.5),
                             facecolor=CFG["FIG_FACECOLOR"], sharex=True)
    for ax in axes:
        apply_dark_style(ax)
    t_d, y_d = downsample_for_plot(t, signal)
    axes[0].plot(t_d, y_d, color=CFG["WAVE_COLOR"], linewidth=0.3, alpha=0.7)
    for pk, center, a, b in seg_meta:
        axes[0].axvspan(a / sr, b / sr, color=CFG["INSERT_COLOR"], alpha=0.15)
        axes[0].axvline(pk / sr, color=CFG["INSERT_COLOR"], linewidth=0.6,
                        alpha=0.7)
    axes[0].set_title(f"Detected peaks ({len(peak_indices)}) and {chunk_ms} ms windows "
                      f"(±{int(CFG['PEAK_JITTER']*100)} % jitter)",
                      color=CFG["TEXT_COLOR"])
    axes[0].set_ylabel("Amplitude")

    t_d, y_d = downsample_for_plot(t, envelope)
    axes[1].plot(t_d, y_d, color=CFG["ENV_COLOR"], linewidth=0.8)
    axes[1].axhline(threshold, color=CFG["INSERT_COLOR"], linestyle="--",
                    linewidth=1.0, label=f"θ = μ+σ = {threshold:.4f}")
    axes[1].plot(peak_indices / sr, envelope[peak_indices], "o",
                 color=CFG["ACCENT3"], markersize=4, label="peaks")
    axes[1].set_title("Envelope with adaptive threshold",
                      color=CFG["TEXT_COLOR"], fontsize=10)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Envelope")
    axes[1].legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
                   edgecolor=CFG["GRID_COLOR"])
    save_fig(fig, out, "figure")

    if seg_meta:
        meta_arr = np.array([[pk / sr, center / sr, a / sr, b / sr]
                             for pk, center, a, b in seg_meta])
        save_csv(out, "segment_metadata",
                 "peak_time_s,center_time_s,start_s,end_s",
                 meta_arr, fmt="%.6f")
        # Save segments as a 2-D matrix (one row per segment)
        seg_matrix = np.array(segments)
        if seg_matrix.size:
            t_seg = np.arange(chunk_n) / sr
            save_2d_csv(out, "segments_matrix", t_seg,
                        np.arange(len(segments)),
                        seg_matrix.T, row_label="time_s", col_prefix="seg")
    return peak_indices


def segment_fixed_window(signal: np.ndarray, sr: int,
                         base: Path, label: str) -> None:
    """04_segmentation/fixed_window_100ms/ — paper [17].

    100 ms windows with 75% overlap → new input every 25 ms.
    """
    out = setup_dir(base, "04_segmentation", "fixed_window_100ms")
    print("\n  ▸ 04_segmentation / fixed_window_100ms  (paper 17)")

    win_ms  = CFG["FIXED_WIN_MS"]
    overlap = CFG["FIXED_OVERLAP"]
    win_n   = int(win_ms * sr / 1000)
    hop_n   = int(win_n * (1 - overlap))
    hop_n   = max(1, hop_n)

    starts = np.arange(0, len(signal) - win_n + 1, hop_n)
    n_segs = len(starts)
    print(f"    ✓ {n_segs} windows of {win_ms} ms, hop = {hop_n/sr*1000:.1f} ms")

    t = np.arange(len(signal)) / sr
    fig, ax = plt.subplots(figsize=_fs(14, 5), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    t_d, y_d = downsample_for_plot(t, signal)
    ax.plot(t_d, y_d, color=CFG["WAVE_COLOR"], linewidth=0.3, alpha=0.85)

    # Draw a subset of windows (every Nth) to avoid clutter
    step = max(1, n_segs // 30)
    for i, s_idx in enumerate(starts[::step]):
        a = s_idx / sr
        b = (s_idx + win_n) / sr
        ax.axvspan(a, b, color=CFG["ACCENT3"], alpha=0.07)

    ax.set_title(f"Fixed-window segmentation: {win_ms} ms windows, "
                 f"{int(overlap*100)} % overlap → {n_segs} windows "
                 f"(showing every {step})",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    save_fig(fig, out, "figure")

    starts_t = starts / sr
    ends_t   = (starts + win_n) / sr
    save_csv(out, "window_starts",
             "window_index,start_s,end_s",
             np.column_stack([np.arange(n_segs), starts_t, ends_t]),
             fmt="%.6f")


def segment_cusum(signal: np.ndarray, sr: int,
                  base: Path, label: str) -> None:
    """04_segmentation/cusum/ — papers [12], [16].

    CUSUM detection of mean shifts in |signal|, identifying contact intervals.
    """
    out = setup_dir(base, "04_segmentation", "cusum")
    print("\n  ▸ 04_segmentation / cusum  (papers 12, 16)")

    # Use rectified signal for energy-based CUSUM
    x = np.abs(signal)
    mu0   = float(np.mean(x))
    sigma = float(np.std(x)) + 1e-12

    K = CFG["CUSUM_K"] * sigma
    H = CFG["CUSUM_H"] * sigma

    g_pos = np.zeros_like(x)
    g_neg = np.zeros_like(x)
    detections_pos = []
    detections_neg = []
    for i in range(1, len(x)):
        g_pos[i] = max(0.0, g_pos[i - 1] + (x[i] - mu0) - K)
        g_neg[i] = max(0.0, g_neg[i - 1] - (x[i] - mu0) - K)
        if g_pos[i] > H:
            detections_pos.append(i)
            g_pos[i] = 0.0
        if g_neg[i] > H:
            detections_neg.append(i)
            g_neg[i] = 0.0

    print(f"    ✓ {len(detections_pos)} upward + {len(detections_neg)} downward shifts")

    t = np.arange(len(signal)) / sr
    fig, axes = plt.subplots(2, 1, figsize=_fs(14, 7.5),
                             facecolor=CFG["FIG_FACECOLOR"], sharex=True)
    for ax in axes:
        apply_dark_style(ax)
    t_d, y_d = downsample_for_plot(t, signal)
    axes[0].plot(t_d, y_d, color=CFG["WAVE_COLOR"], linewidth=0.3, alpha=0.8)
    for d in detections_pos:
        axes[0].axvline(d / sr, color=CFG["INSERT_COLOR"], linewidth=0.5,
                        alpha=0.7)
    for d in detections_neg:
        axes[0].axvline(d / sr, color=CFG["WITHDRAW_COLOR"], linewidth=0.5,
                        alpha=0.7)
    axes[0].set_title("Signal with CUSUM detection points "
                      f"(red = upward shift, green = downward)",
                      color=CFG["TEXT_COLOR"])
    axes[0].set_ylabel("Amplitude")

    axes[1].plot(t, g_pos, color=CFG["INSERT_COLOR"], linewidth=0.6,
                 label="g+ (upward)")
    axes[1].plot(t, g_neg, color=CFG["WITHDRAW_COLOR"], linewidth=0.6,
                 label="g− (downward)")
    axes[1].axhline(H, color=CFG["ACCENT3"], linestyle="--",
                    linewidth=0.8, label=f"H = {H:.4f}")
    axes[1].set_title(f"CUSUM statistics  (K = {K:.4f}, H = {H:.4f}, "
                      f"μ₀ = {mu0:.4f}, σ = {sigma:.4f})",
                      color=CFG["TEXT_COLOR"], fontsize=10)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("CUSUM statistic")
    axes[1].legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
                   edgecolor=CFG["GRID_COLOR"])
    save_fig(fig, out, "figure")

    rows = [(d / sr, "+") for d in detections_pos] + \
           [(d / sr, "-") for d in detections_neg]
    if rows:
        path = out / "detections.csv"
        with open(path, "w") as fh:
            fh.write("time_s,direction\n")
            for t_d, dr in sorted(rows):
                fh.write(f"{t_d:.6f},{dr}\n")
        print(f"    💾  CSV → detections.csv ({len(rows)} events)")


# ═════════════════════════════════════════════════════════════════════════════
# 05_TIME_FREQUENCY
# ═════════════════════════════════════════════════════════════════════════════

def _plot_spectrogram(matrix_db: np.ndarray, t_axis: np.ndarray,
                      f_axis: np.ndarray, title: str, out: Path,
                      cmap: str = "magma", y_log: bool = False,
                      vmin: Optional[float] = None,
                      vmax: Optional[float] = None) -> None:
    # Downsample time axis for rendering only — pcolormesh is O(N×M) in
    # vertices; large matrices stall on modest hardware.
    plot_target = 1500
    if matrix_db.shape[1] > plot_target:
        step  = max(1, matrix_db.shape[1] // plot_target)
        m_plot = matrix_db[:, ::step]
        t_plot = t_axis[::step]
    else:
        m_plot = matrix_db
        t_plot = t_axis

    fig, ax = plt.subplots(figsize=_fs(14, 6), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    ax.grid(False)
    img = ax.pcolormesh(t_plot, f_axis, m_plot, cmap=cmap,
                        shading="auto", vmin=vmin, vmax=vmax)
    if y_log:
        ax.set_yscale("log")
    cb = fig.colorbar(img, ax=ax, pad=0.01)
    cb.ax.set_ylabel("Power (dB)", color=CFG["TEXT_COLOR"])
    style_colorbar(cb)
    ax.set_title(title, color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    save_fig(fig, out, "figure")


def tf_stft_hamming(signal: np.ndarray, sr: int,
                    base: Path, label: str) -> None:
    """05_time_frequency/stft_hamming_256/ — paper [2]."""
    out = setup_dir(base, "05_time_frequency", "stft_hamming_256")
    print("\n  ▸ 05_time_frequency / stft_hamming_256  (paper 2)")

    n_fft = CFG["STFT_HAMMING_WIN"]
    hop   = CFG["STFT_HAMMING_HOP"]
    f, tt, Z = sig.stft(signal, fs=sr, nperseg=n_fft,
                        noverlap=n_fft - hop, window="hamming")
    P = np.abs(Z) ** 2
    P_db = 10 * np.log10(P + 1e-12)
    P_db -= P_db.max()
    P_db = np.clip(P_db, -80.0, 0.0)

    _plot_spectrogram(P_db, tt, f,
                      f"STFT spectrogram — Hamming window {n_fft} samples (paper 2)",
                      out, cmap=CFG["CMAP_STFT"])

    save_2d_csv(out, "stft_db", f, tt, P_db, row_label="freq_hz", col_prefix="t")


def tf_stft_hann(signal: np.ndarray, sr: int,
                 base: Path, label: str) -> None:
    """05_time_frequency/stft_hann_2048/ — paper [3]."""
    out = setup_dir(base, "05_time_frequency", "stft_hann_2048")
    print("\n  ▸ 05_time_frequency / stft_hann_2048  (paper 3)")

    n_fft   = CFG["STFT_HANN_WIN"]
    overlap = CFG["STFT_HANN_OVERLAP"]
    n_overlap = int(n_fft * overlap)
    if n_fft >= len(signal):
        n_fft = max(64, len(signal) // 4)
        n_overlap = int(n_fft * overlap)

    f, tt, Z = sig.stft(signal, fs=sr, nperseg=n_fft,
                        noverlap=n_overlap, window="hann")
    P = np.abs(Z) ** 2
    P_db = 10 * np.log10(P + 1e-12)
    P_db -= P_db.max()
    P_db = np.clip(P_db, -80.0, 0.0)

    _plot_spectrogram(P_db, tt, f,
                      f"STFT spectrogram — Hann {n_fft} samples, "
                      f"{int(overlap*100)} % overlap (paper 3)",
                      out, cmap=CFG["CMAP_STFT"])

    save_2d_csv(out, "stft_db", f, tt, P_db)


def tf_mel_spectrogram(signal: np.ndarray, sr: int,
                       base: Path, label: str) -> None:
    """05_time_frequency/mel_spectrogram/ — papers [3], [9], [11], [15], [17], [24]."""
    out = setup_dir(base, "05_time_frequency", "mel_spectrogram")
    print("\n  ▸ 05_time_frequency / mel_spectrogram  (papers 3, 9, 11, 15, 17, 24)")

    if not HAS_LIBROSA:
        print("    ⚠️  librosa not installed — skipped.")
        return

    y = signal.astype(np.float32)
    pk = np.max(np.abs(y))
    if pk > 0:
        y /= pk

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=CFG["MEL_N_FFT"],
        hop_length=CFG["MEL_HOP"], n_mels=CFG["MEL_BINS"],
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    times  = librosa.frames_to_time(np.arange(mel_db.shape[1]),
                                    sr=sr, hop_length=CFG["MEL_HOP"])
    mel_freqs = librosa.mel_frequencies(n_mels=CFG["MEL_BINS"],
                                        fmin=0, fmax=sr // 2)

    fig, ax = plt.subplots(figsize=_fs(14, 6), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    ax.grid(False)
    img = ax.imshow(mel_db, aspect="auto", origin="lower",
                    extent=[times[0] if len(times) else 0,
                            times[-1] if len(times) else 1,
                            0, CFG["MEL_BINS"]],
                    cmap=CFG["CMAP_MEL"], interpolation="bilinear")
    cb = fig.colorbar(img, ax=ax, pad=0.01)
    cb.ax.set_ylabel("Power (dB)", color=CFG["TEXT_COLOR"])
    style_colorbar(cb)
    ax.set_title(f"Mel spectrogram — {CFG['MEL_BINS']} bins, "
                 f"FFT {CFG['MEL_N_FFT']}, hop {CFG['MEL_HOP']}",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel bin")
    save_fig(fig, out, "figure")

    save_2d_csv(out, "mel_spectrogram_db", mel_freqs, times, mel_db,
                row_label="mel_bin_hz")


def tf_cwt_morlet(signal: np.ndarray, sr: int,
                  base: Path, label: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """05_time_frequency/cwt_morlet/ — paper [20].

    Complex Morlet CWT.  Also returns (power_db, freqs, times) so IDF analysis
    can reuse it without recomputing.
    """
    out = setup_dir(base, "05_time_frequency", "cwt_morlet")
    print("\n  ▸ 05_time_frequency / cwt_morlet  (paper 20)")

    if not HAS_PYWT:
        print("    ⚠️  pywavelets not installed — skipped.")
        return None, None, None

    y = signal.astype(np.float64)
    pk = np.max(np.abs(y))
    if pk > 0:
        y /= pk

    # Cap CWT time resolution to keep memory under control.
    # Target ≈ 8 192 time samples -> 256 freqs × 8 192 complex128 ≈ 32 MB.
    target_samples = CFG.get("CWT_MAX_TIME_SAMPLES", 8192)
    factor = max(1, len(y) // target_samples)
    y_ds   = y[::factor].astype(np.float32)   # float32 halves the working memory
    sr_ds  = sr / factor
    t_ds   = np.arange(len(y_ds)) / sr_ds

    wavelet = CFG["CWT_WAVELET"]
    centre  = pywt.central_frequency(wavelet)
    n_freqs = CFG["CWT_N_FREQS"]
    f_min   = max(1.0, sr_ds / len(y_ds) * 4)
    f_max   = sr_ds / 2
    freqs   = np.geomspace(f_min, f_max, n_freqs)
    scales  = centre * sr_ds / freqs

    coeffs, _ = pywt.cwt(y_ds, scales, wavelet, sampling_period=1.0 / sr_ds)
    power_db = (np.abs(coeffs) ** 2).astype(np.float32)
    del coeffs                                # release complex working array
    with np.errstate(divide="ignore"):
        np.log10(power_db + 1e-12, out=power_db)
        power_db *= 10
    power_db -= power_db.max()
    np.clip(power_db, -60.0, 0.0, out=power_db)

    fig, ax = plt.subplots(figsize=_fs(14, 6), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    ax.grid(False)

    # Downsample time axis for rendering only (keep full-res data for return).
    plot_target = 1500
    if power_db.shape[1] > plot_target:
        plot_step = max(1, power_db.shape[1] // plot_target)
        t_plot   = t_ds[::plot_step]
        pdb_plot = power_db[:, ::plot_step]
    else:
        t_plot, pdb_plot = t_ds, power_db

    img = ax.pcolormesh(t_plot, freqs, pdb_plot, cmap=CFG["CMAP_CWT"],
                        shading="auto", vmin=-60, vmax=0)
    ax.set_yscale("log")
    ax.set_ylim(freqs[0], freqs[-1])
    cb = fig.colorbar(img, ax=ax, pad=0.01)
    cb.ax.set_ylabel("Power (dB re peak)", color=CFG["TEXT_COLOR"])
    style_colorbar(cb)
    ax.set_title(f"CWT scalogram — Complex Morlet ({wavelet}), "
                 f"{n_freqs} freqs, {f_min:.1f}–{f_max:.0f} Hz",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    save_fig(fig, out, "figure")

    # The full power-vs-time-vs-freq matrix is large (256×8k floats).
    # Save as a compressed .npz instead of CSV — much faster, ~50× smaller,
    # and friendlier to downstream ML code that prefers numpy.
    np.savez_compressed(out / "cwt_power_db.npz",
                        freqs=freqs.astype(np.float32),
                        times=t_ds.astype(np.float32),
                        power_db=power_db)
    print(f"    💾  NPZ → {(out / 'cwt_power_db.npz').name}")
    # Also save the marginal (time-averaged) frequency profile as a small CSV
    # for quick inspection without loading the full matrix.
    marginal = power_db.mean(axis=1)
    save_csv(out, "cwt_marginal_freq_profile",
             "freq_hz,mean_power_db",
             np.column_stack([freqs, marginal]))
    return power_db, freqs, t_ds


def tf_cepstrum(signal: np.ndarray, sr: int,
                base: Path, label: str) -> None:
    """05_time_frequency/cepstrum_transform/ — paper [7].

    Real cepstrum:  C(q) = IFFT( log |FFT(x)| ).
    Plots cepstrum vs quefrency.
    """
    out = setup_dir(base, "05_time_frequency", "cepstrum_transform")
    print("\n  ▸ 05_time_frequency / cepstrum_transform  (paper 7)")

    n_fft = min(CFG["CEPSTRUM_NFFT"], len(signal))
    n_fft = int(2 ** np.floor(np.log2(n_fft)))
    x = signal[:n_fft] * np.hanning(n_fft)
    spec = np.fft.fft(x)
    log_mag = np.log(np.abs(spec) + 1e-12)
    cepstrum = np.real(np.fft.ifft(log_mag))
    quefrency = np.arange(n_fft) / sr   # seconds

    half = n_fft // 2
    cepstrum = cepstrum[:half]
    quefrency = quefrency[:half]

    fig, axes = plt.subplots(2, 1, figsize=_fs(14, 8), facecolor=CFG["FIG_FACECOLOR"])
    for ax in axes:
        apply_dark_style(ax)
    freqs = np.fft.fftfreq(n_fft, d=1.0/sr)[:half]
    axes[0].plot(freqs, log_mag[:half], color=CFG["ACCENT1"], linewidth=0.5)
    axes[0].set_title("log |FFT(x)|  (input to IFFT)",
                      color=CFG["TEXT_COLOR"], fontsize=10)
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("log magnitude")
    axes[0].set_xlim(0, sr / 2)

    axes[1].plot(quefrency * 1000, cepstrum, color=CFG["ACCENT3"], linewidth=0.6)
    axes[1].set_title(f"Real cepstrum (NFFT = {n_fft}, paper 7)",
                      color=CFG["TEXT_COLOR"])
    axes[1].set_xlabel("Quefrency (ms)")
    axes[1].set_ylabel("Cepstrum amplitude")
    save_fig(fig, out, "figure")

    save_csv(out, "cepstrum", "quefrency_s,amplitude",
             np.column_stack([quefrency, cepstrum]))


# ═════════════════════════════════════════════════════════════════════════════
# 06_SPECTRAL — POWER SPECTRAL DENSITY & SUB-BAND ENERGIES
# ═════════════════════════════════════════════════════════════════════════════

def spec_fft_spectrum(signal: np.ndarray, sr: int,
                      base: Path, label: str) -> None:
    """06_spectral/fft_spectrum/."""
    out = setup_dir(base, "06_spectral", "fft_spectrum")
    print("\n  ▸ 06_spectral / fft_spectrum")

    n = len(signal)
    spec = np.abs(np.fft.rfft(signal * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec_db = 20 * np.log10(spec / (spec.max() + 1e-12) + 1e-12)

    fig, ax = plt.subplots(figsize=_fs(14, 5), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    ax.plot(freqs, spec_db, color=CFG["WAVE_COLOR"], linewidth=0.5)
    ax.set_title("FFT magnitude spectrum (Hann-windowed)",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB re peak)")
    ax.set_xlim(0, sr / 2)
    ax.set_ylim(-100, 5)
    save_fig(fig, out, "figure")

    save_csv(out, "fft_spectrum_db", "freq_hz,magnitude_db",
             np.column_stack([freqs, spec_db]))


def spec_welch_psd(signal: np.ndarray, sr: int,
                   base: Path, label: str) -> None:
    """06_spectral/welch_psd/."""
    out = setup_dir(base, "06_spectral", "welch_psd")
    print("\n  ▸ 06_spectral / welch_psd")

    nperseg = min(2048, max(64, len(signal) // 4))
    f, psd = sig.welch(signal, fs=sr, nperseg=nperseg)

    fig, ax = plt.subplots(figsize=_fs(14, 5), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    ax.semilogy(f, psd + 1e-12, color=CFG["ACCENT1"], linewidth=0.9)
    ax.set_title(f"Welch power spectral density (nperseg = {nperseg})",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD")
    ax.set_xlim(0, sr / 2)
    save_fig(fig, out, "figure")

    save_csv(out, "welch_psd", "freq_hz,psd",
             np.column_stack([f, psd]))


def _yule_walker_ar(x: np.ndarray, order: int) -> Tuple[np.ndarray, float]:
    """Estimate AR coefficients via Yule-Walker (autocorrelation method)."""
    x = x - np.mean(x)
    r = np.array([np.dot(x[:len(x) - k], x[k:len(x)]) / len(x)
                  for k in range(order + 1)])
    R = scipy.linalg.toeplitz(r[:order])
    try:
        a = np.linalg.solve(R, -r[1:])
    except np.linalg.LinAlgError:
        a = np.linalg.lstsq(R, -r[1:], rcond=None)[0]
    sigma2 = float(r[0] + np.sum(a * r[1:]))
    sigma2 = max(sigma2, 1e-12)
    return np.concatenate([[1.0], a]), sigma2


def _ar_psd_from_coeffs(a: np.ndarray, sigma2: float, sr: int,
                        n_freqs: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    freqs = np.linspace(0, sr / 2, n_freqs)
    w = 2 * np.pi * freqs / sr
    H = np.array([np.sum(a * np.exp(-1j * w_i * np.arange(len(a)))) for w_i in w])
    psd = sigma2 / (sr * np.abs(H) ** 2)
    return freqs, psd


def spec_ar_yule_walker(signal: np.ndarray, sr: int,
                        base: Path, label: str) -> None:
    """06_spectral/ar_yule_walker_psd/ — papers [12], [16]."""
    out = setup_dir(base, "06_spectral", "ar_yule_walker_psd")
    print("\n  ▸ 06_spectral / ar_yule_walker_psd  (papers 12, 16)")

    order = CFG["AR_ORDER"]
    a, sigma2 = _yule_walker_ar(signal, order)
    freqs, psd = _ar_psd_from_coeffs(a, sigma2, sr)

    # Welch overlay for comparison
    nperseg = min(2048, max(64, len(signal) // 4))
    f_w, psd_w = sig.welch(signal, fs=sr, nperseg=nperseg)

    # Pole locations
    poles = np.roots(a)

    fig = plt.figure(figsize=_fs(14, 6.5), facecolor=CFG["FIG_FACECOLOR"])
    gs  = fig.add_gridspec(1, 2, width_ratios=[2, 1], wspace=0.3)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    apply_dark_style(ax1)
    apply_dark_style(ax2)

    ax1.semilogy(f_w, psd_w + 1e-12, color=CFG["GRID_COLOR"], linewidth=0.7,
                 label="Welch", alpha=0.8)
    ax1.semilogy(freqs, psd + 1e-12, color=CFG["ACCENT3"], linewidth=1.2,
                 label=f"AR({order}) Yule-Walker")
    ax1.set_title(f"AR power spectral density, order {order}",
                  color=CFG["TEXT_COLOR"])
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("PSD")
    ax1.set_xlim(0, sr / 2)
    ax1.legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
               edgecolor=CFG["GRID_COLOR"])

    # Unit circle + poles
    theta = np.linspace(0, 2 * np.pi, 360)
    ax2.plot(np.cos(theta), np.sin(theta), color=CFG["GRID_COLOR"],
             linewidth=0.8, alpha=0.7)
    ax2.plot(poles.real, poles.imag, "x", color=CFG["INSERT_COLOR"],
             markersize=8, mew=1.5)
    ax2.axhline(0, color=CFG["GRID_COLOR"], linewidth=0.4)
    ax2.axvline(0, color=CFG["GRID_COLOR"], linewidth=0.4)
    ax2.set_xlim(-1.3, 1.3)
    ax2.set_ylim(-1.3, 1.3)
    ax2.set_aspect("equal")
    ax2.set_title("AR poles (z-plane)", color=CFG["TEXT_COLOR"], fontsize=10)
    ax2.set_xlabel("Real")
    ax2.set_ylabel("Imag")
    save_fig(fig, out, "figure")

    save_csv(out, "ar_psd", "freq_hz,psd",
             np.column_stack([freqs, psd]))
    save_csv(out, "ar_coefficients",
             "k,a_k_real,a_k_imag",
             np.column_stack([np.arange(len(a)), a.real, a.imag]))
    if len(poles):
        save_csv(out, "poles",
                 "pole_index,real,imag,magnitude,angle_rad,freq_hz",
                 np.column_stack([np.arange(len(poles)),
                                  poles.real, poles.imag,
                                  np.abs(poles),
                                  np.angle(poles),
                                  np.abs(np.angle(poles)) * sr / (2 * np.pi)]))


def _subband_energy_over_time(signal: np.ndarray, sr: int,
                              bands: List[Tuple[str, float, float, str]],
                              seg_ms: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    seg_n = max(1, int(seg_ms * sr / 1000))
    n_segs = len(signal) // seg_n
    if n_segs < 1:
        return np.array([]), np.zeros((0, len(bands)))
    t_segs = (np.arange(n_segs) + 0.5) * seg_n / sr
    energy = np.zeros((n_segs, len(bands)))
    for s_idx in range(n_segs):
        seg = signal[s_idx * seg_n:(s_idx + 1) * seg_n]
        seg_fft = np.abs(np.fft.rfft(seg)) ** 2
        seg_freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        for b_idx, (_, f_lo, f_hi, _) in enumerate(bands):
            f_hi_clamped = min(f_hi, sr / 2)
            mask = (seg_freqs >= f_lo) & (seg_freqs < f_hi_clamped)
            energy[s_idx, b_idx] = np.sum(seg_fft[mask])
    return t_segs, energy


def spec_subband_energy_4bands(signal: np.ndarray, sr: int,
                               base: Path, label: str) -> None:
    """06_spectral/subband_energy_4bands/ — papers [18], [19]
    (VLF / LF / MF / HF: 0–116 / 116–286 / 286–1300 / 1300–7000 Hz)."""
    out = setup_dir(base, "06_spectral", "subband_energy_4bands")
    print("\n  ▸ 06_spectral / subband_energy_4bands  (papers 18, 19)")

    bands = CFG["BANDS_4"]
    t_segs, energy = _subband_energy_over_time(signal, sr, bands, seg_ms=100)

    if len(t_segs) == 0:
        print("    ⚠️  Signal too short — skipped.")
        return

    total = energy.sum(axis=1, keepdims=True)
    norm  = energy / (total + 1e-12)

    # Stationary band energies = mean over time
    s_energy = energy.mean(axis=0)
    s_norm   = s_energy / (s_energy.sum() + 1e-12)

    fig = plt.figure(figsize=_fs(14, 8), facecolor=CFG["FIG_FACECOLOR"])
    gs  = fig.add_gridspec(2, 1, height_ratios=[1.2, 1], hspace=0.4)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    apply_dark_style(ax1)
    apply_dark_style(ax2)

    for i, (bname, f_lo, f_hi, bcol) in enumerate(bands):
        ax1.plot(t_segs, energy[:, i], color=bcol, linewidth=1.0,
                 label=f"{bname} ({f_lo:.0f}–{f_hi:.0f} Hz)", alpha=0.9)
    ax1.set_title("Sub-band energy over time (4 bands, papers 18 & 19)",
                  color=CFG["TEXT_COLOR"])
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Energy")
    ax1.legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
               edgecolor=CFG["GRID_COLOR"], fontsize=8)

    band_names = [b[0] for b in bands]
    band_cols  = [b[3] for b in bands]
    x = np.arange(len(bands))
    ax2.bar(x, s_norm, color=band_cols, alpha=0.85, edgecolor=CFG["TEXT_COLOR"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(band_names, color=CFG["TEXT_COLOR"])
    ax2.set_title("Stationary normalised band energies (S_VLF / S_LF / S_MF / S_HF)",
                  color=CFG["TEXT_COLOR"], fontsize=10)
    ax2.set_ylabel("Normalised energy")
    save_fig(fig, out, "figure")

    save_csv(out, "subband_energy",
             "time_s," + ",".join([b[0] for b in bands]),
             np.column_stack([t_segs, energy]))
    save_csv(out, "subband_energy_normalized",
             "time_s," + ",".join([f"{b[0]}_norm" for b in bands]),
             np.column_stack([t_segs, norm]))
    save_csv(out, "stationary_features",
             "band,raw_energy,normalized",
             np.column_stack([np.arange(len(bands)), s_energy, s_norm]))


def spec_subband_energy_10bands(signal: np.ndarray, sr: int,
                                base: Path, label: str) -> None:
    """06_spectral/subband_energy_10bands/ — paper [4] (1 kHz bins, 0–10 kHz)."""
    out = setup_dir(base, "06_spectral", "subband_energy_10bands")
    print("\n  ▸ 06_spectral / subband_energy_10bands  (paper 4)")

    bands = CFG["BANDS_10"]
    t_segs, energy = _subband_energy_over_time(signal, sr, bands, seg_ms=100)
    if len(t_segs) == 0:
        print("    ⚠️  Signal too short — skipped.")
        return

    total_energy = energy.sum(axis=1, keepdims=True)
    ratios = energy / (total_energy + 1e-12)
    mean_ratios = ratios.mean(axis=0)

    fig = plt.figure(figsize=_fs(14, 8), facecolor=CFG["FIG_FACECOLOR"])
    gs  = fig.add_gridspec(2, 1, height_ratios=[1.2, 1], hspace=0.4)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    apply_dark_style(ax1)
    apply_dark_style(ax2)

    band_names = [b[0] for b in bands]
    band_cols  = [b[3] for b in bands]
    for i, (bname, f_lo, f_hi, bcol) in enumerate(bands):
        if f_hi > sr / 2:
            continue
        ax1.plot(t_segs, ratios[:, i], color=bcol, linewidth=0.9,
                 label=f"{f_lo/1000:.0f}–{f_hi/1000:.0f} kHz", alpha=0.85)
    ax1.set_title("Sub-band energy ratios over time (10 bands, paper 4)",
                  color=CFG["TEXT_COLOR"])
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Energy ratio")
    ax1.legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
               edgecolor=CFG["GRID_COLOR"], fontsize=7, ncol=2)

    x = np.arange(len(bands))
    valid = np.array([b[2] <= sr / 2 for b in bands])
    ax2.bar(x, np.where(valid, mean_ratios, 0.0), color=band_cols, alpha=0.85,
            edgecolor=CFG["TEXT_COLOR"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{b[1]/1000:.0f}–{b[2]/1000:.0f}\nkHz" for b in bands],
                        color=CFG["TEXT_COLOR"], fontsize=7)
    ax2.set_title("Mean sub-band energy ratios (paper 4)",
                  color=CFG["TEXT_COLOR"], fontsize=10)
    ax2.set_ylabel("Mean energy ratio")
    save_fig(fig, out, "figure")

    save_csv(out, "energy_ratios",
             "time_s," + ",".join([f"{b[1]/1000:.0f}_{b[2]/1000:.0f}_kHz"
                                   for b in bands]),
             np.column_stack([t_segs, ratios]))


def spec_freq_band_power_2bands(signal: np.ndarray, sr: int,
                                base: Path, label: str) -> None:
    """06_spectral/freq_band_power_2bands/ — paper [2]
    (Low: 50–500 Hz, High: 500–1500 Hz)."""
    out = setup_dir(base, "06_spectral", "freq_band_power_2bands")
    print("\n  ▸ 06_spectral / freq_band_power_2bands  (paper 2)")

    bands = CFG["BANDS_2"]

    # STFT-derived band power over time, matching paper [2] approach
    n_fft = 256
    f, tt, Z = sig.stft(signal, fs=sr, nperseg=n_fft, noverlap=n_fft // 2,
                        window="hamming")
    P = np.abs(Z) ** 2
    band_power = []
    for bname, f_lo, f_hi, _ in bands:
        f_hi = min(f_hi, sr / 2)
        mask = (f >= f_lo) & (f < f_hi)
        band_power.append(P[mask].sum(axis=0))
    band_power = np.array(band_power)
    diff = band_power[1] - band_power[0]   # high − low (paper 2 discriminator)

    fig, axes = plt.subplots(2, 1, figsize=_fs(14, 7),
                             facecolor=CFG["FIG_FACECOLOR"], sharex=True)
    for ax in axes:
        apply_dark_style(ax)
    for i, (bname, f_lo, f_hi, bcol) in enumerate(bands):
        axes[0].plot(tt, band_power[i], color=bcol, linewidth=1.0, label=bname)
    axes[0].set_title("Band power over time (paper 2 — Hamming STFT, 256 samples)",
                      color=CFG["TEXT_COLOR"])
    axes[0].set_ylabel("Power")
    axes[0].legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
                   edgecolor=CFG["GRID_COLOR"])

    axes[1].plot(tt, diff, color=CFG["ACCENT3"], linewidth=1.0)
    axes[1].axhline(0, color=CFG["GRID_COLOR"], linewidth=0.5)
    axes[1].set_title("Power difference (High − Low) — paper 2 discriminator",
                      color=CFG["TEXT_COLOR"], fontsize=10)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("ΔPower")
    save_fig(fig, out, "figure")

    save_csv(out, "band_power",
             "time_s,low_50_500Hz,high_500_1500Hz,diff_high_minus_low",
             np.column_stack([tt, band_power[0], band_power[1], diff]))


# ═════════════════════════════════════════════════════════════════════════════
# 07_FEATURES — HANDCRAFTED FEATURE EXTRACTION
# ═════════════════════════════════════════════════════════════════════════════

def features_statistical(signal: np.ndarray, sr: int,
                         base: Path, label: str) -> np.ndarray:
    """07_features/statistical/ — RMS, kurtosis, skewness, ZCR, crest factor
    per 200 ms segment.  Useful baseline features for ML."""
    out = setup_dir(base, "07_features", "statistical")
    print("\n  ▸ 07_features / statistical")

    seg_ms = CFG["FEAT_SEG_MS"]
    seg_n  = max(2, int(seg_ms * sr / 1000))
    n_segs = len(signal) // seg_n
    if n_segs < 1:
        print("    ⚠️  Signal too short — skipped.")
        return np.zeros((0, 5))

    feats = np.zeros((n_segs, 5))
    for i in range(n_segs):
        s = signal[i * seg_n:(i + 1) * seg_n]
        rms  = float(np.sqrt(np.mean(s ** 2)))
        peak = float(np.max(np.abs(s)))
        feats[i] = [
            rms,
            float(stats.kurtosis(s)),
            float(stats.skew(s)),
            float(np.sum(np.diff(np.sign(s)) != 0) / len(s)),
            peak / (rms + 1e-12),
        ]
    t_seg = (np.arange(n_segs) + 0.5) * seg_n / sr
    feat_names = ["RMS", "Kurtosis", "Skewness", "ZCR", "Crest factor"]
    feat_colors = [CFG["WAVE_COLOR"], CFG["ACCENT4"], CFG["ACCENT2"],
                   CFG["ACCENT3"], CFG["ACCENT5"]]

    fig, axes = plt.subplots(5, 1, figsize=_fs(14, 12),
                             facecolor=CFG["FIG_FACECOLOR"], sharex=True)
    for ax, name, col, vals in zip(axes, feat_names, feat_colors, feats.T):
        apply_dark_style(ax)
        ax.plot(t_seg, vals, color=col, linewidth=1.0)
        ax.set_ylabel(name, color=col)
    axes[0].set_title(f"Statistical features per {seg_ms} ms segment",
                      color=CFG["TEXT_COLOR"])
    axes[-1].set_xlabel("Time (s)")
    save_fig(fig, out, "figure")

    save_csv(out, "statistical_features",
             "time_s," + ",".join(feat_names).replace(" ", "_"),
             np.column_stack([t_seg, feats]))
    return feats


def _spectral_centroid_std(signal: np.ndarray, sr: int) -> float:
    if not HAS_LIBROSA:
        # fallback: compute manually per frame
        n_fft = 1024
        f, tt, Z = sig.stft(signal, fs=sr, nperseg=n_fft, noverlap=n_fft // 2)
        mag = np.abs(Z)
        freqs = f[:, None]
        centroid = np.sum(freqs * mag, axis=0) / (mag.sum(axis=0) + 1e-12)
        return float(np.std(centroid))
    sc = librosa.feature.spectral_centroid(y=signal.astype(np.float32), sr=sr)[0]
    return float(np.std(sc))


def _spectral_rolloff(signal: np.ndarray, sr: int, pct: float = 0.95) -> float:
    if not HAS_LIBROSA:
        spec = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
        freqs = np.fft.rfftfreq(len(signal), 1.0 / sr)
        cum = np.cumsum(spec)
        idx = np.searchsorted(cum, pct * cum[-1])
        return float(freqs[min(idx, len(freqs) - 1)])
    return float(librosa.feature.spectral_rolloff(
        y=signal.astype(np.float32), sr=sr, roll_percent=pct).mean())


def _bandwidth_at_energy(signal: np.ndarray, sr: int,
                         pct: float = 0.99) -> Tuple[float, float, float]:
    """Return (lower, upper, width) in Hz for spectrum containing `pct` energy."""
    spec = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
    freqs = np.fft.rfftfreq(len(signal), 1.0 / sr)
    total = float(np.sum(spec))
    cum = np.cumsum(spec)
    half_excluded = (1.0 - pct) / 2.0
    lo_idx = int(np.searchsorted(cum, half_excluded * total))
    hi_idx = int(np.searchsorted(cum, (1 - half_excluded) * total))
    lo_idx = min(lo_idx, len(freqs) - 1)
    hi_idx = min(hi_idx, len(freqs) - 1)
    lower = float(freqs[lo_idx])
    upper = float(freqs[hi_idx])
    return lower, upper, upper - lower


def features_19_vector(signal: np.ndarray, sr: int,
                       base: Path, label: str) -> None:
    """07_features/feature_vector_19/ — paper [4]:

    1. Coefficient of variation
    2. Zero-crossing rate
    3. Spectral-centroid standard deviation
    4. Spectral rolloff
    5–14. Sub-band energy ratios (10 × 1 kHz bins, 0–10 kHz)
    15. Average signal power
    16. Signal-energy std-to-mean ratio
    17. Bandwidth width at 99 % energy
    18. Lower bandwidth bound
    19. Upper bandwidth bound
    """
    out = setup_dir(base, "07_features", "feature_vector_19")
    print("\n  ▸ 07_features / feature_vector_19  (paper 4)")

    rms  = float(np.sqrt(np.mean(signal ** 2)))
    mean = float(np.mean(np.abs(signal)))
    cv   = float(np.std(signal) / (np.abs(np.mean(signal)) + 1e-12))
    zcr  = float(np.sum(np.diff(np.sign(signal)) != 0) / max(len(signal), 1))
    sc_std = _spectral_centroid_std(signal, sr)
    roll95 = _spectral_rolloff(signal, sr, 0.95)

    bands = CFG["BANDS_10"]
    spec  = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) ** 2
    freqs = np.fft.rfftfreq(len(signal), 1.0 / sr)
    total_energy = float(np.sum(spec))
    band_ratios = []
    for _, f_lo, f_hi, _ in bands:
        f_hi = min(f_hi, sr / 2)
        mask = (freqs >= f_lo) & (freqs < f_hi)
        band_ratios.append(float(spec[mask].sum() / (total_energy + 1e-12)))

    avg_power = float(np.mean(signal ** 2))
    seg_n = max(1, int(0.1 * sr))
    n_segs = len(signal) // seg_n
    if n_segs > 1:
        seg_energies = np.array([np.sum(signal[i*seg_n:(i+1)*seg_n] ** 2)
                                 for i in range(n_segs)])
        en_std_mean_ratio = float(np.std(seg_energies) /
                                  (np.mean(seg_energies) + 1e-12))
    else:
        en_std_mean_ratio = 0.0

    bw_lo, bw_hi, bw_w = _bandwidth_at_energy(signal, sr, pct=0.99)

    feature_vector = np.array([
        cv, zcr, sc_std, roll95,
        *band_ratios,
        avg_power, en_std_mean_ratio, bw_w, bw_lo, bw_hi,
    ], dtype=np.float64)
    feat_names = [
        "coeff_of_variation", "zcr", "spectral_centroid_std", "spectral_rolloff_95",
        *[f"band_ratio_{b[1]/1000:.0f}_{b[2]/1000:.0f}_kHz" for b in bands],
        "avg_signal_power", "energy_std_mean_ratio",
        "bandwidth_99_width", "bandwidth_99_lower", "bandwidth_99_upper",
    ]

    fig, ax = plt.subplots(figsize=_fs(14, 7), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    x = np.arange(len(feature_vector))
    bar_colors = [CFG["WAVE_COLOR"]] * len(feature_vector)
    # Distinguish band-ratio bars (indices 4–13)
    for i in range(4, 14):
        bar_colors[i] = CFG["ACCENT2"]
    ax.bar(x, feature_vector, color=bar_colors, alpha=0.85,
           edgecolor=CFG["TEXT_COLOR"])
    ax.set_xticks(x)
    ax.set_xticklabels(feat_names, color=CFG["TEXT_COLOR"], fontsize=7,
                       rotation=70, ha="right")
    ax.set_title(f"19-feature vector (paper 4) — [{label}]",
                 color=CFG["TEXT_COLOR"])
    ax.set_ylabel("Feature value")
    save_fig(fig, out, "figure")

    # Save vertical (one row per feature) — easy to merge across files later
    path = out / "feature_vector.csv"
    with open(path, "w") as fh:
        fh.write("feature,value\n")
        for n, v in zip(feat_names, feature_vector):
            fh.write(f"{n},{v:.10f}\n")
    print(f"    💾  CSV → {path.name}")


def features_fft_3freq(signal: np.ndarray, sr: int,
                       base: Path, label: str) -> None:
    """07_features/fft_3freq/ — paper [23]: FFT amplitudes at 0.5, 1.0, 1.5 kHz
    per 100 ms frame of 1280 samples."""
    out = setup_dir(base, "07_features", "fft_3freq")
    print("\n  ▸ 07_features / fft_3freq  (paper 23)")

    targets = CFG["FFT_3FREQ_TARGETS"]
    frame_s = CFG["FFT_3FREQ_FRAME_S"]
    frame_n = max(8, int(frame_s * sr))
    n_frames = len(signal) // frame_n
    if n_frames < 1:
        print("    ⚠️  Signal too short — skipped.")
        return

    feats = np.zeros((n_frames, len(targets)))
    for i in range(n_frames):
        s = signal[i * frame_n:(i + 1) * frame_n]
        spec = np.abs(np.fft.rfft(s))
        freqs = np.fft.rfftfreq(len(s), 1.0 / sr)
        for j, ft in enumerate(targets):
            idx = int(np.argmin(np.abs(freqs - ft)))
            feats[i, j] = spec[idx]

    t_frame = (np.arange(n_frames) + 0.5) * frame_n / sr

    fig, ax = plt.subplots(figsize=_fs(14, 5), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    colors = [CFG["WAVE_COLOR"], CFG["ACCENT3"], CFG["ACCENT4"]]
    for j, (ft, col) in enumerate(zip(targets, colors)):
        ax.plot(t_frame, feats[:, j], color=col, linewidth=1.0,
                label=f"{ft:.0f} Hz")
    ax.set_title(f"FFT amplitude features at fixed frequencies — paper 23 "
                 f"({frame_s*1000:.0f} ms frames)",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("FFT magnitude")
    ax.legend(facecolor=CFG["BG_COLOR"], labelcolor=CFG["TEXT_COLOR"],
              edgecolor=CFG["GRID_COLOR"])
    save_fig(fig, out, "figure")

    save_csv(out, "fft_3freq_features",
             "time_s," + ",".join([f"f_{int(ft)}_Hz" for ft in targets]),
             np.column_stack([t_frame, feats]))


# ═════════════════════════════════════════════════════════════════════════════
# 08_IDF — INSTANTANEOUS DOMINANT FREQUENCY (papers 18, 19, 22)
# ═════════════════════════════════════════════════════════════════════════════

def idf_compute_and_histogram(cwt_power_db: Optional[np.ndarray],
                              cwt_freqs: Optional[np.ndarray],
                              cwt_times: Optional[np.ndarray],
                              base: Path, label: str) -> None:
    """08_idf/idf_timeseries/ + 08_idf/idf_histogram/ — papers [18], [19], [22].

    IDF(t) = freq with maximum CWT spectral energy at each time index.
    """
    if cwt_power_db is None or cwt_freqs is None or cwt_times is None:
        print("\n  ▸ 08_idf  ⚠️  CWT not computed — skipping IDF.")
        return

    # Convert dB → linear power for argmax (argmax is invariant, but be explicit)
    power_lin = 10 ** (cwt_power_db / 10.0)
    idx_max   = np.argmax(power_lin, axis=0)
    idf       = cwt_freqs[idx_max]

    # ── 08_idf/idf_timeseries ─────────────────────────────────────────
    out_ts = setup_dir(base, "08_idf", "idf_timeseries")
    print("\n  ▸ 08_idf / idf_timeseries  (papers 18, 19, 22)")

    fig, ax = plt.subplots(figsize=_fs(14, 5), facecolor=CFG["FIG_FACECOLOR"])
    apply_dark_style(ax)
    ax.plot(cwt_times, idf, color=CFG["ACCENT3"], linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylim(cwt_freqs[0], cwt_freqs[-1])
    ax.set_title("Instantaneous dominant frequency (IDF) over time",
                 color=CFG["TEXT_COLOR"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("IDF (Hz)")
    save_fig(fig, out_ts, "figure")

    save_csv(out_ts, "idf_timeseries",
             "time_s,idf_hz",
             np.column_stack([cwt_times, idf]))

    # ── 08_idf/idf_histogram ──────────────────────────────────────────
    out_h = setup_dir(base, "08_idf", "idf_histogram")
    print("\n  ▸ 08_idf / idf_histogram  (papers 18, 19)")

    bands = CFG["BANDS_4"]
    band_counts = np.zeros(len(bands))
    for i, (_, f_lo, f_hi, _) in enumerate(bands):
        f_hi = min(f_hi, cwt_freqs[-1])
        band_counts[i] = float(np.sum((idf >= f_lo) & (idf < f_hi)))
    hist_norm = band_counts / (band_counts.sum() + 1e-12)

    # Also compute fine-grained log-frequency histogram
    log_bins = np.geomspace(cwt_freqs[0], cwt_freqs[-1], 41)
    fine_hist, fine_edges = np.histogram(idf, bins=log_bins)
    fine_hist = fine_hist.astype(np.float64) / (fine_hist.sum() + 1e-12)

    fig = plt.figure(figsize=_fs(14, 8), facecolor=CFG["FIG_FACECOLOR"])
    gs  = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.4)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    apply_dark_style(ax1)
    apply_dark_style(ax2)

    bar_centers = (fine_edges[:-1] + fine_edges[1:]) / 2
    ax1.bar(bar_centers, fine_hist,
            width=np.diff(fine_edges), color=CFG["WAVE_COLOR"], alpha=0.8,
            edgecolor=CFG["TEXT_COLOR"])
    ax1.set_xscale("log")
    ax1.set_title("IDF histogram (fine, log-spaced bins)",
                  color=CFG["TEXT_COLOR"])
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Probability density")

    band_names = [b[0] for b in bands]
    band_cols  = [b[3] for b in bands]
    x = np.arange(len(bands))
    ax2.bar(x, hist_norm, color=band_cols, alpha=0.85,
            edgecolor=CFG["TEXT_COLOR"])
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{b[0]}\n({b[1]:.0f}–{b[2]:.0f} Hz)" for b in bands],
                        color=CFG["TEXT_COLOR"], fontsize=8)
    ax2.set_title("IDF histogram aggregated to VLF / LF / MF / HF "
                  "(H_VLF, H_LF, H_MF, H_HF — papers 18 & 19)",
                  color=CFG["TEXT_COLOR"], fontsize=10)
    ax2.set_ylabel("Normalised histogram")
    save_fig(fig, out_h, "figure")

    save_csv(out_h, "idf_histogram_fine",
             "freq_low_hz,freq_high_hz,probability",
             np.column_stack([fine_edges[:-1], fine_edges[1:], fine_hist]))
    save_csv(out_h, "idf_histogram_4bands",
             "band,count,normalized",
             np.column_stack([np.arange(len(bands)), band_counts, hist_norm]))


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                                                                          ║
# ║   PART 5 — PURE COMPUTE API FOR DOWNSTREAM CLUSTERING / ML PIPELINES     ║
# ║                                                                          ║
# ║   These functions return numeric arrays only — no figures, no folders,   ║
# ║   no I/O. They mirror the algorithms in Parts 1–4 so a classifier or     ║
# ║   clustering script can import the canonical implementation instead of   ║
# ║   duplicating it.  Parts 1–4 remain the figure-generating "audit trail"; ║
# ║   Part 5 is the "machine-readable" face of the same algorithms.          ║
# ║                                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝


# ── Windowing helpers ────────────────────────────────────────────────────────

def slice_windows_fixed(signal: np.ndarray, sr: int,
                        window_sec: float = 0.1,
                        hop_sec: float = 0.025
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Sliding-window slicing on a fixed time grid.

    Returns
    -------
    windows : (N, win_samples) ndarray
    centers : (N,) ndarray of window-centre times in seconds
    """
    win = int(round(window_sec * sr))
    hop = int(round(hop_sec * sr))
    if win <= 0 or hop <= 0:
        raise ValueError("window_sec and hop_sec must yield ≥ 1 sample.")
    n = len(signal)
    if n < win:
        return np.empty((0, win)), np.empty(0)
    starts  = np.arange(0, n - win + 1, hop)
    windows = np.stack([signal[s:s + win] for s in starts])
    centers = (starts + win / 2.0) / sr
    return windows, centers


def slice_windows_peak_anchored(signal: np.ndarray, sr: int,
                                window_sec: float = 0.1,
                                envelope: Optional[np.ndarray] = None,
                                ) -> Tuple[np.ndarray, np.ndarray]:
    """Anchor 100 ms windows on detected envelope peaks (papers [9], [15]).

    Adaptive threshold θ = μ + σ on the envelope.  If `envelope` is None,
    a rectified-and-averaged envelope is computed internally (20-tap × 4).
    """
    y = np.asarray(signal, dtype=np.float64)
    if envelope is None:
        env = np.abs(y)
        kernel = np.ones(20) / 20.0
        for _ in range(4):
            env = np.convolve(env, kernel, mode="same")
        envelope = env

    threshold = float(np.mean(envelope) + np.std(envelope))
    win  = int(round(window_sec * sr))
    half = win // 2
    peaks, _ = sig.find_peaks(envelope, height=threshold, distance=win)

    windows, centers = [], []
    for p in peaks:
        s, e = p - half, p - half + win
        if s >= 0 and e <= len(y):
            windows.append(y[s:e])
            centers.append(p / sr)
    if not windows:
        return np.empty((0, win)), np.empty(0)
    return np.stack(windows), np.asarray(centers)


# ── Per-window feature computations ──────────────────────────────────────────

def compute_handcrafted_19(window: np.ndarray, sr: int) -> np.ndarray:
    """Paper [4] — 19-element handcrafted feature vector.

    Layout
    ------
      [0]   coefficient of variation       [1]   zero-crossing rate
      [2]   spectral-centroid std-dev      [3]   spectral rolloff (95 %)
      [4..13]  10 sub-band energy ratios   (1 kHz bins, 0–10 kHz)
      [14]  average signal power           [15]  energy std/mean ratio
      [16]  bandwidth (99 % energy)        [17]  bw99 lower bound
      [18]  bw99 upper bound
    """
    w = np.asarray(window, dtype=np.float64).ravel()
    if len(w) < 4:
        return np.zeros(19)

    cv  = float(np.std(w) / (np.abs(np.mean(w)) + 1e-12))
    zcr = float(np.sum(np.diff(np.sign(w)) != 0) / max(1, len(w) - 1))

    psd   = np.abs(np.fft.rfft(w)) ** 2
    freqs = np.fft.rfftfreq(len(w), 1.0 / sr)
    s_psd = float(np.sum(psd) + 1e-12)
    sc    = float(np.sum(freqs * psd) / s_psd)
    sc_std = float(np.sqrt(np.sum(((freqs - sc) ** 2) * psd) / s_psd))

    cum   = np.cumsum(psd)
    s_cum = float(cum[-1] + 1e-12)
    rolloff_idx = min(int(np.searchsorted(cum, 0.95 * s_cum)), len(freqs) - 1)
    rolloff = float(freqs[rolloff_idx])

    edges = np.linspace(0.0, min(10000.0, sr / 2.0), 11)
    ratios = []
    for i in range(10):
        m = (freqs >= edges[i]) & (freqs < edges[i + 1])
        ratios.append(float(np.sum(psd[m]) / s_psd))

    e2  = w ** 2
    ap  = float(np.mean(e2))
    esm = float(np.std(e2) / (np.mean(e2) + 1e-12))

    li = min(int(np.searchsorted(cum, 0.005 * s_cum)), len(freqs) - 1)
    hi = min(int(np.searchsorted(cum, 0.995 * s_cum)), len(freqs) - 1)
    bw_lo = float(freqs[li])
    bw_hi = float(freqs[hi])

    return np.array([cv, zcr, sc_std, rolloff,
                     *ratios,
                     ap, esm, bw_hi - bw_lo, bw_lo, bw_hi],
                    dtype=np.float64)


def compute_fft_3freq(window: np.ndarray, sr: int,
                      target_freqs: Tuple[float, ...] = (500.0, 1000.0, 1500.0)
                      ) -> np.ndarray:
    """Paper [23] — FFT magnitudes at 0.5, 1.0, 1.5 kHz."""
    w = np.asarray(window, dtype=np.float64).ravel()
    if len(w) == 0:
        return np.zeros(len(target_freqs))
    spec = np.abs(np.fft.rfft(w))
    freqs = np.fft.rfftfreq(len(w), 1.0 / sr)
    return np.array([float(spec[np.argmin(np.abs(freqs - tf))])
                     for tf in target_freqs], dtype=np.float64)


def compute_cepstrum_coeffs(window: np.ndarray, sr: int,
                            n_coeffs: int = 256,
                            nfft: int = 1 << 14) -> np.ndarray:
    """Paper [7] — real cepstrum, truncated to first `n_coeffs` quefrencies.

    FFT → log|·| → IFFT, with a Hann window pre-multiplication to suppress
    edge artifacts (matches `tf_cepstrum` in Part 5_time_frequency).
    """
    w = np.asarray(window, dtype=np.float64).ravel()
    if len(w) == 0:
        return np.zeros(n_coeffs)
    win = np.hanning(len(w))
    spec = np.fft.fft(w * win, n=nfft)
    log_spec = np.log(np.abs(spec) + 1e-12)
    cep = np.fft.ifft(log_spec).real
    return cep[:n_coeffs].astype(np.float64)


def compute_cepstrum_lifted(window: np.ndarray, sr: int,
                            quefrency_low: int = 3,
                            quefrency_high: int = 64,
                            lifter: str = "sine",
                            nfft: int = 1 << 14) -> np.ndarray:
    """Improved cepstrum (paper [7]) — liftering + medium-band truncation.

    The cepstrum's deep theoretical appeal is that it *separates source
    from medium*: convolutional contributions to the signal become
    *additive* in the cepstral domain.  Source/excitation contributions
    (hand motion, friction, instrument self-noise) concentrate near the
    origin (quefrencies 0–~3); medium / resonance information lives in
    the mid-quefrency range; very high quefrencies are dominated by FFT
    noise and harmonic detail of little discriminative value.

    Improvements over `compute_cepstrum_coeffs`
    -------------------------------------------
    1. **Drop the lowest quefrencies** (default ≤ 2).  These contain the
       overall log-amplitude (gain) and the very-low-quefrency component
       common to all media — i.e. exactly the bits *not* informative for
       material discrimination.
    2. **Truncate to a medium-relevant band** (default 3–64).  Reduces
       dimensionality from 256 to 61 and removes high-quefrency FFT
       noise that has been hurting clustering.
    3. **Apply a sine lifter**  L[n] = 1 + (L/2)·sin(πn/L) — the
       standard MFCC raised-sine lifter — emphasising the centre of the
       kept range, where medium-resonance information is densest.

    Parameters
    ----------
    quefrency_low, quefrency_high : int
        Quefrency-index range to keep, [low, high).  Default (3, 64).
    lifter : {"sine", "none"}
        "sine" applies the raised-sine lifter; "none" keeps raw
        coefficients (still truncated).
    nfft : int
        FFT length for the spectrum step (default 2¹⁴ = 16 384).
    """
    n_kept = int(quefrency_high - quefrency_low)
    if n_kept <= 0:
        return np.zeros(0)
    w = np.asarray(window, dtype=np.float64).ravel()
    if len(w) == 0:
        return np.zeros(n_kept)

    win = np.hanning(len(w))
    spec = np.fft.fft(w * win, n=nfft)
    log_spec = np.log(np.abs(spec) + 1e-12)
    cep = np.fft.ifft(log_spec).real

    cep_t = cep[quefrency_low:quefrency_high].astype(np.float64)
    if len(cep_t) == 0:
        return np.zeros(n_kept)

    if lifter == "sine":
        L = float(n_kept)
        n = np.arange(1, n_kept + 1, dtype=np.float64)
        w_lift = 1.0 + (L / 2.0) * np.sin(np.pi * n / L)
        cep_t = cep_t * w_lift

    return cep_t


def compute_cwt_9feat(window: np.ndarray, sr: int,
                      n_scales: int = 128) -> np.ndarray:
    """Papers [18], [19] — 9-element CWT feature vector.

    Layout: [TE, S_VLF, S_LF, S_MF, S_HF, H_VLF, H_LF, H_MF, H_HF]

    where S_* are stationary (time-averaged) sub-band energy fractions and
    H_* are Instantaneous-Dominant-Frequency histogram fractions over the
    same four bands  (VLF: 0–116, LF: 116–286, MF: 286–1300,
    HF: 1300–min(7000, fnyq) Hz).
    """
    if not HAS_PYWT:
        return np.zeros(9)
    w = np.asarray(window, dtype=np.float32).ravel()
    if len(w) < 8:
        return np.zeros(9)

    nyq    = sr / 2.0
    scales = np.arange(1, n_scales + 1)
    coef, freqs = pywt.cwt(w, scales,
                           CFG.get("CWT_WAVELET", "cmor1.5-1.0"),
                           sampling_period=1.0 / sr)
    power = np.abs(coef) ** 2

    stationary = np.mean(power, axis=1)
    te = float(np.sum(stationary))

    bands = [(0.0, 116.0), (116.0, 286.0), (286.0, 1300.0),
             (1300.0, min(7000.0, nyq))]
    s_bands = [float(np.sum(stationary[(freqs >= lo) & (freqs < hi)])
                     / (te + 1e-12)) for lo, hi in bands]

    idf = freqs[np.argmax(power, axis=0)]
    h_bands = [float(np.sum((idf >= lo) & (idf < hi)) / max(1, len(idf)))
               for lo, hi in bands]

    return np.array([te] + s_bands + h_bands, dtype=np.float64)


def compute_cwt_13feat(window: np.ndarray, sr: int,
                       n_scales: int = 128,
                       idf_power_threshold: float = 0.10,
                       custom_bands: Optional[List[Tuple[float, float]]] = None
                       ) -> np.ndarray:
    """Improved CWT feature vector (extends papers [18], [19] with non-stationarity).

    Layout (13 elements)
    --------------------
        [0]      TE                       — total CWT energy
        [1..4]   S_VLF, S_LF, S_MF, S_HF  — stationary band-energy fractions
        [5..8]   H_VLF, H_LF, H_MF, H_HF  — IDF histogram fractions  *(gated)*
        [9..12]  V_VLF, V_LF, V_MF, V_HF  — temporal volatility per band  *(new)*

    Improvements over `compute_cwt_9feat`
    -------------------------------------
    1. **Power-gated IDF**.  The original IDF computes
       ``argmax(power, axis=0)`` at *every* time sample, including silent
       stretches where argmax is just noise.  The gated version keeps
       only timestamps where the dominant-pole power exceeds
       ``idf_power_threshold * max(peak_power)``, suppressing histogram
       contamination in low-SNR regions.
    2. **Temporal volatility per band** (new 4-element block).  The
       coefficient of variation of each band's *normalised* energy
       across time captures non-stationarity within the window — i.e.
       whether the energy distribution stays put (stable medium) or
       swings around (boundary, transient, mixed contact).  Papers
       [18], [19] used static palpation so they had no reason for this;
       for moving needle insertion it carries a lot of information.

    Parameters
    ----------
    n_scales : int
        Number of CWT scales (default 128).
    idf_power_threshold : float in [0, 1]
        Fraction of the peak power below which IDF samples are ignored.
        Default 0.10 — keeps IDF samples whose dominant pole has at
        least 10 % of the loudest pole's power.
    custom_bands : optional list of (lo_hz, hi_hz)
        Override the default VLF/LF/MF/HF bands from papers [18], [19].
    """
    if not HAS_PYWT:
        return np.zeros(13)
    w = np.asarray(window, dtype=np.float32).ravel()
    if len(w) < 8:
        return np.zeros(13)

    nyq = sr / 2.0
    scales = np.arange(1, n_scales + 1)
    coef, freqs = pywt.cwt(w, scales,
                           CFG.get("CWT_WAVELET", "cmor1.5-1.0"),
                           sampling_period=1.0 / sr)
    power = np.abs(coef) ** 2                         # (n_scales, T)

    # Bands — paper defaults unless overridden
    if custom_bands is None:
        bands = [(0.0, 116.0), (116.0, 286.0), (286.0, 1300.0),
                 (1300.0, min(7000.0, nyq))]
    else:
        bands = list(custom_bands)
    n_bands = len(bands)

    # ── 1. Stationary spectrum (time-averaged) ─────────────────────────
    stationary = np.mean(power, axis=1)
    te = float(np.sum(stationary))
    s_bands = [float(np.sum(stationary[(freqs >= lo) & (freqs < hi)])
                     / (te + 1e-12)) for lo, hi in bands]

    # ── 2. IDF with power gating ───────────────────────────────────────
    idf = freqs[np.argmax(power, axis=0)]
    peak_pow = np.max(power, axis=0)
    if len(peak_pow) > 0 and float(np.max(peak_pow)) > 0:
        thresh = float(idf_power_threshold) * float(np.max(peak_pow))
        keep = peak_pow >= thresh
        idf_g = idf[keep] if np.any(keep) else idf
    else:
        idf_g = idf
    h_bands = [float(np.sum((idf_g >= lo) & (idf_g < hi)) / max(1, len(idf_g)))
               for lo, hi in bands]

    # ── 3. Temporal volatility per band (new) ──────────────────────────
    if power.shape[1] > 1:
        band_E_t = np.zeros((n_bands, power.shape[1]), dtype=np.float64)
        for i, (lo, hi) in enumerate(bands):
            m = (freqs >= lo) & (freqs < hi)
            if np.any(m):
                band_E_t[i] = np.sum(power[m, :], axis=0)
        total_t = np.sum(band_E_t, axis=0) + 1e-12
        band_frac_t = band_E_t / total_t[None, :]
        mean_frac = np.mean(band_frac_t, axis=1) + 1e-12
        std_frac  = np.std(band_frac_t,  axis=1)
        v_bands   = (std_frac / mean_frac).tolist()
    else:
        v_bands = [0.0] * n_bands

    return np.array([te] + s_bands + h_bands + v_bands, dtype=np.float64)




# ─── CWT-Enhanced feature-group catalogue ──────────────────────────────────
# Maps group name → list of feature names (for documentation / inspection).
# The order here defines the canonical ordering inside the output vector.
CWT_ENHANCED_GROUPS: Dict[str, List[str]] = {
    "energy":      ["TE", "log_TE"],
    "bands":       ["S_VLF", "S_LF", "S_MF", "S_HF"],
    "ridge":       ["ridge_log_mean", "ridge_log_std", "ridge_persist"],
    "entropy":     ["wavelet_entropy"],
    "volatility":  ["V_VLF", "V_LF", "V_MF", "V_HF"],
    "com":         ["com_std", "com_trend"],
    "singularity": ["sing_slope"],
    "phase":       ["phase_coherence"],
    "coherence":   ["ac_decay_ratio", "dom_scale_entropy"],
    "shape":       ["peak_concentration", "stationary_cv"],
}

CWT_ENHANCED_GROUPS_DEFAULT: List[str] = list(CWT_ENHANCED_GROUPS.keys())


def cwt_enhanced_dim(feat_groups: Optional[List[str]] = None) -> int:
    """Number of features produced for a given group selection.

    Useful for downstream code that needs to pre-allocate or sanity-check.
    Raises ValueError on unknown group names.
    """
    groups = CWT_ENHANCED_GROUPS_DEFAULT if feat_groups is None else feat_groups
    bad = [g for g in groups if g not in CWT_ENHANCED_GROUPS]
    if bad:
        raise ValueError(f"Unknown CWT feature group(s): {bad}. "
                         f"Available: {list(CWT_ENHANCED_GROUPS.keys())}")
    return sum(len(CWT_ENHANCED_GROUPS[g]) for g in groups)


def cwt_enhanced_feature_names(feat_groups: Optional[List[str]] = None
                               ) -> List[str]:
    """Ordered list of feature names for the chosen groups."""
    groups = CWT_ENHANCED_GROUPS_DEFAULT if feat_groups is None else feat_groups
    bad = [g for g in groups if g not in CWT_ENHANCED_GROUPS]
    if bad:
        raise ValueError(f"Unknown CWT feature group(s): {bad}. "
                         f"Available: {list(CWT_ENHANCED_GROUPS.keys())}")
    out: List[str] = []
    for g in groups:
        out.extend(CWT_ENHANCED_GROUPS[g])
    return out




# ═══════════════════════════════════════════════════════════════════════════
# CWT-Enhanced — modular feature extractor with user-selectable groups
# ═══════════════════════════════════════════════════════════════════════════

# ── Group definitions and feature ordering ──────────────────────────────────
# Each entry: ordered list of feature names this group contributes.
# Groups can be turned on/off via the `groups` argument.

CWT_FEATURE_GROUPS: Dict[str, List[str]] = {
    "energy":       ["te", "log_te", "peak_concentration", "stationary_cv"],
    "bands":        ["S_VLF", "S_LF", "S_MF", "S_HF"],
    "ridge":        ["ridge_log_mean", "ridge_log_std", "ridge_persist",
                     "ridge_log_skew", "ridge_log_kurt", "ridge_log_trend"],
    "entropy":      ["wavelet_entropy",
                     "band_entropy_VLF", "band_entropy_LF",
                     "band_entropy_MF",  "band_entropy_HF",
                     "dom_scale_entropy"],
    "volatility":   ["V_VLF", "V_LF", "V_MF", "V_HF"],
    "dynamics":     ["com_std", "com_trend",
                     "ac_decay_ratio",
                     "cross_band_coupling",
                     "modulation_peak_freq", "modulation_peak_strength"],
    "multifractal": ["singularity_slope", "multifractal_width",
                     "log_l1_peak"],
    "phase":        ["phase_coherence", "phase_trend"],
}

CWT_GROUP_ORDER: List[str] = [
    "energy", "bands", "ridge", "entropy",
    "volatility", "dynamics", "multifractal", "phase",
]


def cwt_feature_names(groups: Optional[List[str]] = None) -> List[str]:
    """Return the ordered list of feature names for the given groups.

    `groups` defaults to all groups in canonical order.  Each name in the
    returned list corresponds 1:1 to a column in the output of
    `compute_cwt_enhanced` / `_cwt_features_from_slice` for the same
    `groups` argument.
    """
    g = groups if groups is not None else list(CWT_GROUP_ORDER)
    out: List[str] = []
    for grp in g:
        if grp in CWT_FEATURE_GROUPS:
            out.extend(CWT_FEATURE_GROUPS[grp])
    return out


def cwt_feature_dim(groups: Optional[List[str]] = None) -> int:
    """Total dimensionality of the feature vector for the given groups."""
    return len(cwt_feature_names(groups))


def resolve_cwt_groups(spec: Optional[object]) -> List[str]:
    """Parse a user spec for CWT feature groups.

    Accepted forms:
      None or "all" or "default"   → every group, in canonical order
      ["energy", "bands"]          → just those, in given order
      "energy,bands,phase"         → CSV form
      "all,-multifractal"          → all except listed exclusions
      "default,-volatility"        → same; "default" is alias for "all"

    Unknown group names produce a clear ValueError listing valid options.
    """
    valid = list(CWT_GROUP_ORDER)
    if spec is None:
        return list(valid)

    # Normalise to list of tokens
    if isinstance(spec, str):
        tokens = [t.strip().lower() for t in spec.split(",") if t.strip()]
    else:
        tokens = [str(t).strip().lower() for t in spec if str(t).strip()]

    if not tokens:
        return list(valid)

    # Detect "all" / "default" + optional exclusions
    has_all = any(t in ("all", "default") for t in tokens)
    if has_all:
        out = list(valid)
        for tok in tokens:
            if tok in ("all", "default"):
                continue
            if tok.startswith("-"):
                drop = tok[1:]
                if drop not in valid:
                    raise ValueError(
                        f"Unknown CWT feature group {drop!r}. "
                        f"Valid groups: {valid}")
                if drop in out:
                    out.remove(drop)
            else:
                # Allow positive tokens alongside "all" silently — a no-op
                # since "all" already includes everything.
                if tok not in valid:
                    raise ValueError(
                        f"Unknown CWT feature group {tok!r}. "
                        f"Valid groups: {valid}")
        return out

    # Pure positive list
    out: List[str] = []
    for tok in tokens:
        if tok in ("all", "default"):
            continue          # already handled
        if tok.startswith("-"):
            raise ValueError(
                f"Cannot use exclusion {tok!r} without 'all' or 'default'. "
                f"Try 'all,{tok}' or just list the groups you want.")
        if tok not in valid:
            raise ValueError(
                f"Unknown CWT feature group {tok!r}. "
                f"Valid groups: {valid}")
        if tok not in out:
            out.append(tok)
    return out if out else list(valid)


# ── Feature-group computations ──────────────────────────────────────────────

def _energy_features(stationary: np.ndarray, te: float) -> List[float]:
    """4 energy descriptors: total / log / peak-concentration / CV."""
    log_te = float(np.log(te + 1e-12))
    peak_conc = float(np.max(stationary) / (te + 1e-12))
    cv = float(np.std(stationary) / (np.mean(stationary) + 1e-12))
    return [te, log_te, peak_conc, cv]


def _band_features(stationary: np.ndarray, freqs: np.ndarray,
                   bands: List[Tuple[float, float]]) -> List[float]:
    """4 stationary band-energy fractions."""
    te = float(np.sum(stationary)) + 1e-12
    out: List[float] = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        out.append(float(np.sum(stationary[m]) / te) if np.any(m) else 0.0)
    return out


def _ridge_features(idf_g: np.ndarray, ridge_persist: float, T: int
                    ) -> List[float]:
    """6 ridge descriptors on the log-Hz axis: mean / std / persist /
    skew / kurt / trend.  All zeros if the ridge wasn't usable."""
    if len(idf_g) < 4:
        return [0.0] * 6
    log_idf = np.log(np.clip(idf_g, 1e-3, None))
    m = float(np.mean(log_idf))
    s = float(np.std(log_idf))
    if s > 1e-9:
        z = (log_idf - m) / s
        sk = float(np.mean(z ** 3))
        ku = float(np.mean(z ** 4) - 3.0)        # excess kurtosis
    else:
        sk = 0.0
        ku = 0.0
    # Trend: linear slope of log-IDF vs time-index of kept samples
    # (we don't know the original timestamps, but order is preserved)
    if len(log_idf) >= 4:
        try:
            slope = float(np.polyfit(np.arange(len(log_idf)), log_idf, 1)[0])
        except Exception:
            slope = 0.0
    else:
        slope = 0.0
    return [m, s, ridge_persist, sk, ku, slope]


def _entropy_features(stationary: np.ndarray, freqs: np.ndarray,
                      bands: List[Tuple[float, float]],
                      dom_idx: np.ndarray, n_scales: int) -> List[float]:
    """6 entropy descriptors: total + 4 per-band + dominant-scale."""
    p_full = stationary / (np.sum(stationary) + 1e-12)
    p_pos  = p_full[p_full > 0]
    if len(p_pos) > 1:
        w_entropy = float(-np.sum(p_pos * np.log(p_pos)) / np.log(len(p_pos)))
    else:
        w_entropy = 0.0

    band_entropies: List[float] = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        if np.sum(m) < 2:
            band_entropies.append(0.0)
            continue
        p_b = stationary[m] / (np.sum(stationary[m]) + 1e-12)
        p_b = p_b[p_b > 0]
        if len(p_b) > 1:
            band_entropies.append(
                float(-np.sum(p_b * np.log(p_b)) / np.log(len(p_b))))
        else:
            band_entropies.append(0.0)

    counts = np.bincount(dom_idx, minlength=n_scales).astype(np.float64)
    p_dom  = counts / (np.sum(counts) + 1e-12)
    p_dom_p = p_dom[p_dom > 0]
    if len(p_dom_p) > 1 and n_scales > 1:
        dom_entropy = float(-np.sum(p_dom_p * np.log(p_dom_p))
                             / np.log(n_scales))
    else:
        dom_entropy = 0.0

    return [w_entropy] + band_entropies + [dom_entropy]


def _volatility_features(power_m: np.ndarray, freqs: np.ndarray,
                         bands: List[Tuple[float, float]]) -> List[float]:
    """4 per-band temporal volatility (CV of normalised band fraction over t)."""
    T = power_m.shape[1]
    if T < 2:
        return [0.0] * len(bands)
    band_E_t = np.zeros((len(bands), T), dtype=np.float64)
    for i, (lo, hi) in enumerate(bands):
        m = (freqs >= lo) & (freqs < hi)
        if np.any(m):
            band_E_t[i] = np.sum(power_m[m, :], axis=0)
    total_t = np.sum(band_E_t, axis=0) + 1e-12
    band_frac = band_E_t / total_t[None, :]
    mean_frac = np.mean(band_frac, axis=1) + 1e-12
    std_frac  = np.std(band_frac,  axis=1)
    return (std_frac / mean_frac).tolist()


def _dynamics_features(power_m: np.ndarray, freqs: np.ndarray,
                       total_pow_t: np.ndarray,
                       bands: List[Tuple[float, float]],
                       sr: int) -> List[float]:
    """6 dynamics features.

    com_std, com_trend  : log-frequency centre-of-mass std-dev and slope
    ac_decay_ratio      : 1/e decay point of total-power autocorrelation
    cross_band_coupling : mean off-diagonal of band-energy correlation matrix
    modulation_peak_freq, modulation_peak_strength
        : dominant amplitude-modulation frequency and its normalised power,
          extracted from FFT of the total-power time series. Captures slow
          envelope rhythms typical of viscoelastic media.
    """
    T = power_m.shape[1]
    log_freqs = np.log(np.clip(freqs, 1e-3, None))
    com_t = np.sum(log_freqs[:, None] * power_m, axis=0) / (total_pow_t + 1e-12)
    com_std = float(np.std(com_t))
    com_trend = float(np.polyfit(np.arange(T), com_t, 1)[0]) if T > 1 else 0.0

    tp = total_pow_t
    if T > 4 and np.std(tp) > 1e-12:
        tp_z = tp - np.mean(tp)
        ac = np.correlate(tp_z, tp_z, mode="full")
        ac = ac[len(ac) // 2:]
        ac = ac / (ac[0] + 1e-12)
        below = np.where(ac < 1.0 / np.e)[0]
        ac_decay = float(below[0] / len(ac)) if len(below) else 1.0
    else:
        ac_decay = 0.0

    # Cross-band coupling: mean off-diagonal Pearson correlation across the
    # 4 band-energy time-series.  Coupled medium ⇒ all bands rise/fall
    # together (high coupling); air ⇒ near-independent bands (low coupling).
    n_bands = len(bands)
    if T > 4 and n_bands >= 2:
        be_t = np.zeros((n_bands, T), dtype=np.float64)
        for i, (lo, hi) in enumerate(bands):
            m = (freqs >= lo) & (freqs < hi)
            if np.any(m):
                be_t[i] = np.sum(power_m[m, :], axis=0)
        # Z-score each row, then correlation matrix
        row_std = np.std(be_t, axis=1, keepdims=True)
        row_std[row_std < 1e-12] = 1.0
        be_z = (be_t - np.mean(be_t, axis=1, keepdims=True)) / row_std
        C = (be_z @ be_z.T) / T
        offdiag = C[np.triu_indices(n_bands, k=1)]
        cross_coupling = float(np.mean(offdiag)) if len(offdiag) else 0.0
    else:
        cross_coupling = 0.0

    # Modulation spectrum: FFT of the total-power envelope, find peak in
    # the slow-rhythm range (1–80 Hz) which captures contact rhythm.
    if T > 8:
        # Time between consecutive scalogram columns equals the input
        # sample period (CWT preserves time resolution).
        mod_dt = 1.0 / sr
        env = total_pow_t - np.mean(total_pow_t)
        env_norm = float(np.std(env) + 1e-12)
        if env_norm > 1e-9:
            spec = np.abs(np.fft.rfft(env)) ** 2
            mod_freqs = np.fft.rfftfreq(T, mod_dt)
            valid = (mod_freqs >= 1.0) & (mod_freqs <= 80.0)
            if np.any(valid):
                idx = np.argmax(spec[valid])
                peak_f = float(mod_freqs[valid][idx])
                # normalize by total spectral energy in the band
                peak_strength = float(spec[valid][idx]
                                      / (np.sum(spec[valid]) + 1e-12))
            else:
                peak_f, peak_strength = 0.0, 0.0
        else:
            peak_f, peak_strength = 0.0, 0.0
    else:
        peak_f, peak_strength = 0.0, 0.0

    return [com_std, com_trend, ac_decay, cross_coupling,
            peak_f, peak_strength]


def _multifractal_features(power_m: np.ndarray, scales: np.ndarray,
                           valid_T: np.ndarray) -> List[float]:
    """3 multifractal descriptors: log-log slope of L¹, peak L¹, log-L¹ width.

    The log-log slope of ‖coef‖₁ vs scale (the "scaling exponent") encodes
    persistence of the medium's response.  The width of log-L¹ across
    scales is a proxy for the multifractal width — a measure of how
    heterogeneous the singularity spectrum is.
    """
    n_scales = power_m.shape[0]
    if n_scales < 3:
        return [0.0, 0.0, 0.0]
    l1 = np.sum(np.sqrt(np.maximum(power_m, 0)), axis=1) / (valid_T + 1e-12) + 1e-12
    log_s  = np.log(scales)
    log_l1 = np.log(l1)
    try:
        slope = float(np.polyfit(log_s, log_l1, 1)[0])
    except Exception:
        slope = 0.0
    log_peak = float(np.max(log_l1))
    mf_width = float(np.max(log_l1) - np.min(log_l1))
    return [slope, mf_width, log_peak]


def _phase_features(coef: Optional[np.ndarray], dom_idx: np.ndarray,
                    keep: np.ndarray) -> List[float]:
    """2 phase descriptors: coherence and trend.

    coherence: |⟨exp(i·Δφ)⟩| of unwrapped phase increments at the
               dominant scale ⇒ resonance stability  (∈ [0, 1]).
    trend    : mean of those phase increments ⇒ how fast the phase
               progresses (frequency offset from the wavelet centre).
    """
    if coef is None or np.sum(keep) < 3:
        return [0.0, 0.0]
    T = coef.shape[1]
    phases   = np.angle(coef[dom_idx, np.arange(T)])
    phases_g = phases[keep]
    if len(phases_g) < 3:
        return [0.0, 0.0]
    dphi = np.diff(np.unwrap(phases_g))
    coh   = float(np.abs(np.mean(np.exp(1j * dphi))))
    trend = float(np.mean(dphi))
    return [coh, trend]


# ── Slice-level + per-window entry points ───────────────────────────────────

def _cwt_features_from_slice(power: np.ndarray,
                             coef: Optional[np.ndarray],
                             freqs: np.ndarray,
                             scales: np.ndarray,
                             sr: int,
                             idf_power_threshold: float = 0.10,
                             custom_bands: Optional[List[Tuple[float, float]]] = None,
                             groups: Optional[List[str]] = None,
                             ) -> np.ndarray:
    """Compute the modular CWT-Enhanced feature vector from a precomputed
    scalogram slice.

    Used both by `compute_cwt_enhanced` (per-window) and by the classifier's
    fast path (one CWT on the full signal, then slice per window).

    Parameters
    ----------
    power : (n_scales, T) real ndarray
        |coef|² for one window (mandatory).
    coef : (n_scales, T) complex ndarray, optional
        Original complex CWT coefficients.  Required if the `phase` group
        is enabled; otherwise ignored.
    freqs : (n_scales,) ndarray   — scale-corresponding frequencies (Hz).
    scales : (n_scales,) ndarray  — matching pywt scales.
    sr : int                      — sample rate of the original signal.
    idf_power_threshold : float in [0, 1]
        Reject IDF samples whose dominant pole has < threshold·max(peak).
    custom_bands : optional list of (lo_hz, hi_hz)
        Override the default 4-band split (papers [18], [19]).
    groups : optional list of group names
        Which feature groups to compute.  Defaults to all 8 groups.
        See `CWT_FEATURE_GROUPS` for valid names.

    Returns
    -------
    feature vector with length = `cwt_feature_dim(groups)`.
    """
    groups = groups if groups is not None else list(CWT_GROUP_ORDER)
    expected_dim = cwt_feature_dim(groups)

    n_scales, T = power.shape
    if T < 2 or n_scales < 4:
        return np.zeros(expected_dim)

    # Sort by frequency (low → high) for consistent band masks
    order = np.argsort(freqs)
    if not np.array_equal(order, np.arange(len(freqs))):
        freqs  = freqs[order]
        scales = scales[order]
        power  = power[order, :]
        if coef is not None:
            coef = coef[order, :]
    nyq = sr / 2.0

    # Cone-of-influence masking
    coi_mask = np.ones_like(power, dtype=bool)
    for i in range(n_scales):
        edge = int(min(scales[i] / 2, T // 3))
        if edge > 0:
            coi_mask[i, :edge]  = False
            coi_mask[i, -edge:] = False
    power_m = power * coi_mask
    valid_T = np.sum(coi_mask, axis=1).astype(np.float64) + 1e-12

    # Stationary spectrum (COI-masked time average)
    stationary = np.sum(power_m, axis=1) / valid_T
    te = float(np.sum(stationary))
    if te <= 0:
        return np.zeros(expected_dim)

    # Band split
    if custom_bands is None:
        bands = [(0.0, 116.0), (116.0, 286.0), (286.0, 1300.0),
                 (1300.0, min(7000.0, nyq))]
    else:
        bands = list(custom_bands)

    # Ridge: dominant frequency per timestamp + power gating
    dom_idx     = np.argmax(power, axis=0)
    peak_pow    = power[dom_idx, np.arange(T)]
    total_pow_t = np.sum(power, axis=0) + 1e-12
    quality     = peak_pow / total_pow_t
    keep        = quality >= idf_power_threshold
    if np.sum(keep) < 3:
        keep = np.ones(T, dtype=bool)
    idf_g = freqs[dom_idx[keep]]
    ridge_persist = float(np.mean(keep))

    # Compose vector group-by-group, in canonical order
    parts: List[List[float]] = []
    requested = set(groups)
    for grp in CWT_GROUP_ORDER:
        if grp not in requested:
            continue
        if grp == "energy":
            parts.append(_energy_features(stationary, te))
        elif grp == "bands":
            parts.append(_band_features(stationary, freqs, bands))
        elif grp == "ridge":
            parts.append(_ridge_features(idf_g, ridge_persist, T))
        elif grp == "entropy":
            parts.append(_entropy_features(stationary, freqs, bands,
                                           dom_idx, n_scales))
        elif grp == "volatility":
            parts.append(_volatility_features(power_m, freqs, bands))
        elif grp == "dynamics":
            parts.append(_dynamics_features(power_m, freqs, total_pow_t,
                                            bands, sr))
        elif grp == "multifractal":
            parts.append(_multifractal_features(power_m, scales, valid_T))
        elif grp == "phase":
            parts.append(_phase_features(coef, dom_idx, keep))

    return np.concatenate([np.asarray(p, dtype=np.float64) for p in parts])


def compute_cwt_enhanced(window: np.ndarray, sr: int,
                         n_scales: int = 64,
                         f_min: float = 80.0,
                         f_max: Optional[float] = None,
                         idf_power_threshold: float = 0.10,
                         custom_bands: Optional[List[Tuple[float, float]]] = None,
                         groups: Optional[List[str]] = None,
                         ) -> np.ndarray:
    """Modular CWT feature vector — best-of-class for tissue discrimination.

    By default returns a 33-element vector covering 8 feature groups; the
    `groups` argument lets the user select any subset.  See
    `cwt_feature_names(groups)` for the column order.

    Available groups
    ----------------
    energy        — total energy, log-energy, peak concentration, CV         (4)
    bands         — 4 stationary sub-band energy fractions                   (4)
    ridge         — log-mean / log-std / persistence / skew / kurt / trend   (6)
    entropy       — wavelet + 4 per-band + dominant-scale entropies          (6)
    volatility    — temporal CV of each band fraction                        (4)
    dynamics      — log-Hz CoM std / trend / AC-decay / cross-band coupling
                    / modulation peak freq + strength                        (6)
    multifractal  — singularity slope / multifractal width / log-L¹ peak     (3)
    phase         — phase coherence + phase trend                            (2)

    Parameters
    ----------
    n_scales : int   — number of log-spaced scales (default 64)
    f_min, f_max : float — frequency range (default [80, 0.98·Nyquist] Hz)
    idf_power_threshold : float in [0, 1]
        Reject IDF samples whose dominant pole has < threshold · peak.
    custom_bands : optional list of (lo_hz, hi_hz)
        Override the default VLF/LF/MF/HF splits.
    groups : optional list of group names (or None for all)

    Notes
    -----
    For long recordings, prefer the classifier's pre-compute fast path:
    run a single CWT on the full signal, then call
    `_cwt_features_from_slice` per window.
    """
    groups = groups if groups is not None else list(CWT_GROUP_ORDER)
    expected_dim = cwt_feature_dim(groups)

    if not HAS_PYWT:
        return np.zeros(expected_dim)
    w = np.asarray(window, dtype=np.float32).ravel()
    if len(w) < 8:
        return np.zeros(expected_dim)

    nyq = sr / 2.0
    if f_max is None or f_max > nyq:
        f_max = nyq * 0.98
    f_min = max(f_min, 2.0 * sr / max(2, len(w)))

    wavelet = CFG.get("CWT_WAVELET", "cmor1.5-1.0")
    try:
        fc = pywt.central_frequency(wavelet)
    except Exception:
        fc = 1.0

    target_freqs = np.geomspace(f_min, f_max, n_scales)
    scales = (fc * sr) / target_freqs

    coef, freqs = pywt.cwt(w, scales, wavelet, sampling_period=1.0 / sr)
    power = np.abs(coef) ** 2
    return _cwt_features_from_slice(
        power, coef, freqs, scales, sr,
        idf_power_threshold=idf_power_threshold,
        custom_bands=custom_bands,
        groups=groups,
    )


def compute_cwt_summary(window: np.ndarray, sr: int,
                        n_scales: int = 64) -> np.ndarray:
    """5-element scalogram summary statistics (mean / std / max / Δ² / hi-ratio)."""
    if not HAS_PYWT:
        return np.zeros(5)
    w = np.asarray(window, dtype=np.float32).ravel()
    if len(w) < 4:
        return np.zeros(5)
    scales = np.arange(1, n_scales + 1)
    coef, _ = pywt.cwt(w, scales,
                       CFG.get("CWT_WAVELET", "cmor1.5-1.0"),
                       sampling_period=1.0 / sr)
    power = np.abs(coef) ** 2
    return np.array([
        float(np.mean(power)),
        float(np.std(power)),
        float(np.max(power)),
        float(np.mean(np.diff(power, axis=1) ** 2)) if power.shape[1] > 1 else 0.0,
        float(np.sum(power > np.max(power) * 0.5) / power.size),
    ], dtype=np.float64)


def compute_ar_dominant_pole(window: np.ndarray, sr: int,
                             order: int = 8) -> np.ndarray:
    """Paper [12] — dominant AR pole as a 2-element feature.

    Fits a Yule–Walker AR model, picks the pole closest to the unit circle
    (sharpest resonance) and returns [pole_freq_hz, pole_magnitude].  When
    computed over a sequence of windows, the pole-frequency timeseries is
    the TV-MEP (Time-Varying Maximal Energy Pole) used for vessel-perforation
    detection in paper [12].
    """
    w = np.asarray(window, dtype=np.float64).ravel()
    if len(w) < order + 2:
        return np.zeros(2)
    try:
        a, _ = _yule_walker_ar(w - np.mean(w), order=order)
    except Exception:
        return np.zeros(2)

    poles  = np.roots(a)          # FIX: `a` already starts with 1.0 (was [1, 1, a1..] -> wrong poles)
    if len(poles) == 0:
        return np.zeros(2)
    mags   = np.abs(poles)
    angles = np.angle(poles)
    valid  = (mags < 1.0) & (angles > 0)
    if not np.any(valid):
        return np.zeros(2)

    poles_v = poles[valid]
    dom = poles_v[np.argmax(np.abs(poles_v))]   # closest to |z|=1 ⇒ sharpest
    return np.array([float(np.angle(dom) * sr / (2 * np.pi)),
                     float(np.abs(dom))], dtype=np.float64)


# ── Sequence-level smoothing & multivariate change-point detection ──────────

def viterbi_label_smooth(labels: np.ndarray,
                         n_states: int,
                         emit_match_logp: float = 0.0,
                         emit_mismatch_logp: float = -3.0,
                         stay_logp: float = 0.0,
                         switch_logp: float = -5.0) -> np.ndarray:
    """HMM-style smoothing of a noisy label sequence — replaces mode filter.

    The clusterer's labels are treated as noisy emissions of a slow-changing
    latent state.  A strong self-transition prior (low `switch_logp`)
    produces long contiguous runs (tissue layers) and suppresses spurious
    flips.  No external dependencies — pure dynamic programming.

    Lower `switch_logp` ⇒ stickier states ⇒ fewer, longer segments.
    """
    labels = np.asarray(labels, dtype=int).ravel()
    T = len(labels)
    if T == 0:
        return labels.copy()
    K = int(n_states)

    dp = np.full((T, K), -np.inf)
    bp = np.zeros((T, K), dtype=int)

    for k in range(K):
        dp[0, k] = emit_match_logp if labels[0] == k else emit_mismatch_logp

    for t in range(1, T):
        for k in range(K):
            emit = emit_match_logp if labels[t] == k else emit_mismatch_logp
            scores = np.array([
                dp[t - 1, j] + (stay_logp if j == k else switch_logp)
                for j in range(K)
            ])
            best = int(np.argmax(scores))
            dp[t, k] = scores[best] + emit
            bp[t, k] = best

    seq = np.zeros(T, dtype=int)
    seq[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 2, -1, -1):
        seq[t] = bp[t + 1, seq[t + 1]]
    return seq


def detect_changepoints_cusum(feature_matrix: np.ndarray,
                              k_factor: float = 0.5,
                              h_factor: float = 5.0,
                              min_distance: int = 10) -> List[int]:
    """Multivariate CUSUM change-point detection on per-window features.

    Algorithm
    ---------
    1. Z-score every column of `feature_matrix` so all features have
       comparable weight.
    2. Compute the Euclidean distance between consecutive feature vectors
       — a 1-D series whose mean ≈ 0 in stationary segments and spikes at
       boundaries.
    3. Run two-sided CUSUM (papers 12, 16) on this distance series with
       drift K = k_factor·σ and threshold H = h_factor·σ.
    4. Whenever |g| crosses H, declare a change point and reset.

    Returns indices of detected boundary windows.
    """
    X = np.asarray(feature_matrix, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3:
        return []

    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True) + 1e-12
    Xz = (X - mu) / sd

    diffs = np.linalg.norm(np.diff(Xz, axis=0), axis=1)
    if len(diffs) < 2:
        return []

    mu_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs) + 1e-12)
    K = k_factor * sd_d
    H = h_factor * sd_d

    g_pos, g_neg = 0.0, 0.0
    boundaries: List[int] = []
    last = -min_distance
    for i, d in enumerate(diffs):
        g_pos = max(0.0, g_pos + (d - mu_d) - K)
        g_neg = min(0.0, g_neg + (d - mu_d) + K)
        if (g_pos > H or g_neg < -H) and (i - last) >= min_distance:
            boundaries.append(i + 1)         # diffs[i] = gap between i and i+1
            last = i
            g_pos, g_neg = 0.0, 0.0
    return boundaries


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║                                                                          ║
# ║   PART 6 — PIPELINE ORCHESTRATOR, COMPARISON MODE, CLI ENTRY POINT       ║
# ║                                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝


# ── Pretty printing helpers ──────────────────────────────────────────────────

def _section(title: str) -> None:
    """Print a major section header."""
    bar = "═" * 74
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def _subsection(title: str) -> None:
    """Print a sub-section header."""
    print(f"\n  ── {title} " + "─" * max(0, 68 - len(title)))


# ── Full pipeline orchestrator ───────────────────────────────────────────────

def run_full_pipeline(file_path: Path,
                      output_root: Optional[Path] = None,
                      skip: Optional[List[str]] = None) -> Path:
    """Run every DSP method from the literature review on a single audio file.

    Parameters
    ----------
    file_path : Path
        Path to the input audio file (.wav, .npy, .txt, .csv).
    output_root : Path, optional
        Parent directory under which `{stem}_dsp/` will be created. Defaults
        to the input file's parent.
    skip : list of str, optional
        Category names to skip ("filtering", "envelope", "segmentation",
        "time_frequency", "spectral", "features", "idf").

    Returns
    -------
    Path
        Path to the per-file output folder `{stem}_dsp/`.
    """
    skip = set(s.lower() for s in (skip or []))

    # ── Load input ────────────────────────────────────────────────────────
    _section(f"🔬  needle_tissue_dsp — {file_path.name}")
    print(f"\n  📥  Loading: {file_path}")
    signal, sr, metadata = load_audio_file(file_path)
    label = metadata.get("tissue_type", file_path.stem)
    n     = len(signal)
    dur   = n / sr
    print(f"  ✅  {n:,} samples @ {sr} Hz  ({dur:.3f} s)  —  label: {label}")

    # ── Setup output folder ──────────────────────────────────────────────
    if output_root is None:
        output_root = file_path.parent if file_path.parent.exists() else Path(".")
    base = output_root / f"{file_path.stem}_dsp"
    base.mkdir(parents=True, exist_ok=True)
    print(f"  📂  Output root: {base.resolve()}")

    # ── 01: Raw waveform ─────────────────────────────────────────────────
    _section("01  RAW SIGNAL")
    export_raw_waveform(signal, sr, base, label)

    # ── 02: Filtering & denoising (8 methods) ────────────────────────────
    if "filtering" not in skip:
        _section("02  FILTERING & DENOISING  (8 methods)")
        for fn in (
            filter_butterworth_bandpass_needle,    # papers 12, 13
            filter_butterworth_bandpass_wide,      # paper 4
            filter_butterworth_highpass_dc,        # paper 21
            filter_spectral_gating,                # papers 6, 10, 22
            filter_moving_average_envelope,        # papers 9, 15
            filter_baseline_removal,               # paper 17
            filter_dwt_daubechies,                 # papers 6, 12, 18, 19, 22
            filter_periodic_noise_subtraction,     # paper 11
        ):
            try:
                fn(signal, sr, base, label)
            except Exception as e:
                print(f"  ⚠️  {fn.__name__} failed: {e}")

    # ── 03: Envelope extraction (3 methods) ──────────────────────────────
    rect_env: Optional[np.ndarray] = None
    if "envelope" not in skip:
        _section("03  ENVELOPE EXTRACTION  (3 methods)")
        try:
            envelope_homomorphic(signal, sr, base, label)              # papers 5, 8, 13
        except Exception as e:
            print(f"  ⚠️  envelope_homomorphic failed: {e}")
        try:
            envelope_hilbert(signal, sr, base, label)                  # paper 5
        except Exception as e:
            print(f"  ⚠️  envelope_hilbert failed: {e}")
        try:
            rect_env = envelope_rectification_averaging(signal, sr,
                                                        base, label)   # papers 9, 15
        except Exception as e:
            print(f"  ⚠️  envelope_rectification_averaging failed: {e}")

    # ── 04: Segmentation (3 methods) ─────────────────────────────────────
    if "segmentation" not in skip:
        _section("04  SEGMENTATION  (3 methods)")
        try:
            segment_peak_detection_adaptive(signal, sr, base, label,
                                            envelope=rect_env)         # papers 9, 15
        except Exception as e:
            print(f"  ⚠️  segment_peak_detection_adaptive failed: {e}")
        try:
            segment_fixed_window(signal, sr, base, label)              # paper 17
        except Exception as e:
            print(f"  ⚠️  segment_fixed_window failed: {e}")
        try:
            segment_cusum(signal, sr, base, label)                     # papers 12, 16
        except Exception as e:
            print(f"  ⚠️  segment_cusum failed: {e}")

    # ── 05: Time-frequency representations (5 methods) ───────────────────
    cwt_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    if "time_frequency" not in skip:
        _section("05  TIME-FREQUENCY REPRESENTATIONS  (5 methods)")
        try:
            tf_stft_hamming(signal, sr, base, label)                   # paper 2
        except Exception as e:
            print(f"  ⚠️  tf_stft_hamming failed: {e}")
        try:
            tf_stft_hann(signal, sr, base, label)                      # paper 3
        except Exception as e:
            print(f"  ⚠️  tf_stft_hann failed: {e}")
        try:
            tf_mel_spectrogram(signal, sr, base, label)                # papers 3, 9, 11, 15, 17, 24
        except Exception as e:
            print(f"  ⚠️  tf_mel_spectrogram failed: {e}")
        try:
            cwt_data = tf_cwt_morlet(signal, sr, base, label)          # paper 20 (+ feeds IDF)
        except Exception as e:
            print(f"  ⚠️  tf_cwt_morlet failed: {e}")
        try:
            tf_cepstrum(signal, sr, base, label)                       # paper 7
        except Exception as e:
            print(f"  ⚠️  tf_cepstrum failed: {e}")

    # ── 06: Spectral analysis (6 methods) ────────────────────────────────
    if "spectral" not in skip:
        _section("06  SPECTRAL ANALYSIS  (6 methods)")
        for fn in (
            spec_fft_spectrum,
            spec_welch_psd,
            spec_ar_yule_walker,            # papers 12, 16
            spec_subband_energy_4bands,     # papers 18, 19
            spec_subband_energy_10bands,    # paper 4
            spec_freq_band_power_2bands,    # paper 2
        ):
            try:
                fn(signal, sr, base, label)
            except Exception as e:
                print(f"  ⚠️  {fn.__name__} failed: {e}")

    # ── 07: Handcrafted features (3 methods) ─────────────────────────────
    if "features" not in skip:
        _section("07  HANDCRAFTED FEATURES  (3 methods)")
        try:
            features_statistical(signal, sr, base, label)
        except Exception as e:
            print(f"  ⚠️  features_statistical failed: {e}")
        try:
            features_19_vector(signal, sr, base, label)                # paper 4
        except Exception as e:
            print(f"  ⚠️  features_19_vector failed: {e}")
        try:
            features_fft_3freq(signal, sr, base, label)                # paper 23
        except Exception as e:
            print(f"  ⚠️  features_fft_3freq failed: {e}")

    # ── 08: Instantaneous Dominant Frequency (1 combined method) ─────────
    if "idf" not in skip:
        _section("08  INSTANTANEOUS DOMINANT FREQUENCY  (papers 18, 19, 22)")
        if cwt_data is None:
            print("  ⚠️  IDF analysis skipped — CWT was not computed.")
        else:
            try:
                cwt_power_db, cwt_freqs, cwt_times = cwt_data
                idf_compute_and_histogram(cwt_power_db, cwt_freqs, cwt_times,
                                          base, label)
            except Exception as e:
                print(f"  ⚠️  idf_compute_and_histogram failed: {e}")

    # ── Summary ──────────────────────────────────────────────────────────
    _section("✨  PIPELINE COMPLETE")
    print(f"\n  All outputs saved under:\n    {base.resolve()}\n")
    print("  Layout:  {category}/{method}/figure.png + *.csv")
    print(f"  Tip:     run with multiple files via --compare to overlay results.\n")
    return base


# ── File comparison mode (multi-file overlay) ────────────────────────────────

def compare_files(file_paths: List[Path],
                  output_dir: Optional[Path] = None) -> Path:
    """Overlay PSDs, sub-band energies, and 19-feature vectors across files.

    Designed for comparing different mediums (air vs silicon vs future
    tissue layers).  Produces a single PNG comparison figure plus a CSV
    of mean feature vectors keyed by file label.
    """
    if not file_paths:
        raise ValueError("No files provided for comparison.")

    if output_dir is None:
        output_dir = (file_paths[0].parent
                      if file_paths[0].exists() else Path(".")) / "comparison_dsp"
    output_dir.mkdir(parents=True, exist_ok=True)

    _section(f"🔀  COMPARING {len(file_paths)} FILES")

    # Collect data ------------------------------------------------------------
    records = []  # list of dicts: label, sr, signal, psd_f, psd, band_energies, feat19

    palette = [CFG["WAVE_COLOR"], CFG["ENV_COLOR"], CFG["ACCENT2"],
               CFG["ACCENT3"], CFG["ACCENT4"], CFG["ACCENT5"], CFG["ACCENT1"]]

    bands_4 = CFG["BANDS_4"]   # VLF / LF / MF / HF

    for fp in file_paths:
        try:
            sig_arr, sr, meta = load_audio_file(fp)
        except Exception as e:
            print(f"  ⚠️  Cannot load {fp}: {e}")
            continue
        label = meta.get("tissue_type", fp.stem)
        print(f"  • {label:<24}  sr={sr} Hz  N={len(sig_arr):,}")

        # Welch PSD
        nperseg = min(2048, max(64, len(sig_arr) // 4))
        f_w, psd = sig.welch(sig_arr, fs=sr, nperseg=nperseg)

        # 4-band energies (paper 18/19)
        seg_fft   = np.abs(np.fft.rfft(sig_arr)) ** 2
        seg_freqs = np.fft.rfftfreq(len(sig_arr), 1.0 / sr)
        band_energies = []
        for _, lo, hi, _ in bands_4:
            mask = (seg_freqs >= lo) & (seg_freqs < hi)
            band_energies.append(float(np.sum(seg_fft[mask])))
        total = sum(band_energies) + 1e-12
        band_energies_norm = [b / total for b in band_energies]

        # Mean RMS / Kurtosis / ZCR for an at-a-glance feature row
        yf  = sig_arr.astype(np.float64)
        rms = float(np.sqrt(np.mean(yf ** 2)))
        try:
            kurt = float(stats.kurtosis(yf))
            skew = float(stats.skew(yf))
        except Exception:
            kurt = 0.0
            skew = 0.0
        zcr = float(np.sum(np.diff(np.sign(yf)) != 0) / max(1, len(yf) - 1))

        records.append({
            "label": label,
            "sr": sr,
            "psd_f": f_w,
            "psd":   psd,
            "bands_abs":  band_energies,
            "bands_norm": band_energies_norm,
            "rms":  rms,
            "kurt": kurt,
            "skew": skew,
            "zcr":  zcr,
        })

    if not records:
        print("\n  ❌  No files could be loaded — comparison aborted.")
        return output_dir

    # Build figure ------------------------------------------------------------
    fig = plt.figure(figsize=_fs(20, 12), facecolor=CFG["FIG_FACECOLOR"])
    fig.suptitle(f"Multi-file comparison — {len(records)} signals",
                 color=CFG["TEXT_COLOR"], fontsize=14, y=0.995)

    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.30,
                          left=0.06, right=0.97, top=0.94, bottom=0.06)

    ax_psd  = fig.add_subplot(gs[0, :])
    ax_band_abs  = fig.add_subplot(gs[1, 0])
    ax_band_norm = fig.add_subplot(gs[1, 1])
    for ax in (ax_psd, ax_band_abs, ax_band_norm):
        apply_dark_style(ax)

    # ---- Welch PSD overlay -----
    for i, r in enumerate(records):
        c = palette[i % len(palette)]
        ax_psd.semilogy(r["psd_f"], r["psd"] + 1e-18,
                        color=c, linewidth=1.2, alpha=0.9, label=r["label"])
    ax_psd.set_title("Welch PSD overlay  (log scale)",
                     color=CFG["TEXT_COLOR"], fontsize=11)
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("PSD  (V² / Hz)")
    sr_max = max(r["sr"] for r in records)
    ax_psd.set_xlim(0, sr_max / 2)
    ax_psd.legend(fontsize=9, facecolor=CFG["BG_COLOR"],
                  labelcolor=CFG["TEXT_COLOR"], edgecolor=CFG["GRID_COLOR"])

    # ---- 4-band energies (absolute + normalized) -----
    band_labels = [f"{b[0]}\n({b[1]:.0f}–{b[2]:.0f} Hz)" for b in bands_4]
    n_records = len(records)
    n_bands   = len(bands_4)
    bar_w = 0.8 / max(1, n_records)
    x_base = np.arange(n_bands)

    for i, r in enumerate(records):
        c = palette[i % len(palette)]
        offsets = x_base + (i - n_records / 2 + 0.5) * bar_w
        ax_band_abs.bar(offsets, r["bands_abs"], width=bar_w * 0.92,
                        color=c, alpha=0.9, label=r["label"],
                        edgecolor=CFG["TEXT_COLOR"])
        ax_band_norm.bar(offsets, r["bands_norm"], width=bar_w * 0.92,
                         color=c, alpha=0.9, label=r["label"],
                         edgecolor=CFG["TEXT_COLOR"])

    for ax, title in (
        (ax_band_abs,  "Absolute sub-band energy  (papers 18, 19)"),
        (ax_band_norm, "Normalised sub-band energy  (S_VLF / S_LF / S_MF / S_HF)"),
    ):
        ax.set_xticks(x_base)
        ax.set_xticklabels(band_labels, color=CFG["TEXT_COLOR"], fontsize=8)
        ax.set_title(title, color=CFG["TEXT_COLOR"], fontsize=11)
        ax.set_xlabel("Frequency band")
        ax.legend(fontsize=9, facecolor=CFG["BG_COLOR"],
                  labelcolor=CFG["TEXT_COLOR"], edgecolor=CFG["GRID_COLOR"])
    ax_band_abs.set_ylabel("Energy")
    ax_band_norm.set_ylabel("Energy fraction")
    ax_band_abs.set_yscale("log")

    save_fig(fig, output_dir, "comparison")

    # CSV of summary rows -----------------------------------------------------
    header = ("label,sr_hz,rms,kurtosis,skewness,zcr,"
              "E_VLF,E_LF,E_MF,E_HF,S_VLF,S_LF,S_MF,S_HF")
    rows = []
    for r in records:
        rows.append([
            r["label"], r["sr"], r["rms"], r["kurt"], r["skew"], r["zcr"],
            *r["bands_abs"], *r["bands_norm"],
        ])
    csv_path = output_dir / "comparison_summary.csv"
    with open(csv_path, "w") as f:
        f.write(header + "\n")
        for row in rows:
            f.write(",".join(str(v) if isinstance(v, str) else f"{v:.6g}"
                             for v in row) + "\n")
    print(f"  💾  CSV → {csv_path.name}")

    print(f"\n  ✨  Comparison saved to: {output_dir.resolve()}\n")
    return output_dir


# ── Method catalogue ─────────────────────────────────────────────────────────

def list_methods() -> None:
    """Print every DSP method this pipeline implements, with paper attribution."""
    catalogue = [
        ("01  Raw signal", [
            ("waveform",                              "raw export with figure"),
        ]),
        ("02  Filtering & denoising", [
            ("butterworth_bandpass_3_6kHz",           "papers 12, 13  (order 7)"),
            ("butterworth_bandpass_300_16000",        "paper 4       (order 4)"),
            ("butterworth_highpass_75Hz",             "paper 21      (DC-block)"),
            ("spectral_gating",                       "papers 6, 10, 22"),
            ("moving_average_20tap",                  "papers 9, 15  (envelope smoother)"),
            ("baseline_removal_200tap",               "paper 17"),
            ("dwt_daubechies_filter",                 "papers 6, 12, 18, 19, 22"),
            ("periodic_noise_subtraction",            "paper 11      (ECG-inspired)"),
        ]),
        ("03  Envelope extraction", [
            ("homomorphic",                           "papers 5, 8, 13"),
            ("hilbert",                               "paper 5"),
            ("rectification_averaging",               "papers 9, 15"),
        ]),
        ("04  Segmentation", [
            ("peak_detection_adaptive",               "papers 9, 15  (θ = μ + σ)"),
            ("fixed_window_100ms",                    "paper 17      (75 % overlap)"),
            ("cusum",                                 "papers 12, 16"),
        ]),
        ("05  Time-frequency representations", [
            ("stft_hamming_256",                      "paper 2"),
            ("stft_hann_2048",                        "paper 3"),
            ("mel_spectrogram",                       "papers 3, 9, 11, 15, 17, 24"),
            ("cwt_morlet",                            "paper 20      (Morse approximated)"),
            ("cepstrum_transform",                    "paper 7       (NFFT 2¹⁴)"),
        ]),
        ("06  Spectral analysis", [
            ("fft_spectrum",                          "magnitude in dB"),
            ("welch_psd",                             "PSD baseline"),
            ("ar_yule_walker_psd",                    "papers 12, 16  (order 40)"),
            ("subband_energy_4bands",                 "papers 18, 19  (VLF/LF/MF/HF)"),
            ("subband_energy_10bands",                "paper 4       (1 kHz bins)"),
            ("freq_band_power_2bands",                "paper 2       (50–500 / 500–1500 Hz)"),
        ]),
        ("07  Handcrafted features", [
            ("statistical",                           "RMS / kurtosis / skew / ZCR / crest"),
            ("feature_vector_19",                     "paper 4       (full 19-element vector)"),
            ("fft_3freq",                             "paper 23      (0.5 / 1.0 / 1.5 kHz)"),
        ]),
        ("08  Instantaneous Dominant Frequency", [
            ("idf_timeseries",                        "papers 18, 19, 22"),
            ("idf_histogram",                         "papers 18, 19  (H_VLF / H_LF / H_MF / H_HF)"),
        ]),
    ]

    print()
    print("═" * 74)
    print("  DSP METHODS IMPLEMENTED  (one figure per method, isolated subfolder)")
    print("═" * 74)
    total = 0
    for category, methods in catalogue:
        print(f"\n  {category}")
        for method, attribution in methods:
            print(f"     • {method:<38}  — {attribution}")
            total += 1
    print(f"\n  Total methods: {total}")
    print("═" * 74)
    print()


# ── CLI entry point ──────────────────────────────────────────────────────────

def _interactive_file_prompt() -> Path:
    print("\n  📂  Please enter the full path to your audio file.")
    print("       Supported: .wav  |  .npy  |  .txt / .csv")
    user_input = input("\n  File path: ").strip().strip('"').strip("'")
    if not user_input:
        print("\n  ❌  No path provided. Exiting.")
        sys.exit(1)
    return Path(user_input)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="needle_tissue_dsp",
        description=(
            "Comprehensive needle-tissue vibroacoustic DSP pipeline.  "
            "For every input file, creates {stem}_dsp/ containing 8 category "
            "folders, each holding one subfolder per DSP method with a single "
            "figure and the relevant CSV(s)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python needle_tissue_dsp.py                       # interactive prompt\n"
            "  python needle_tissue_dsp.py air.wav               # one-shot pipeline\n"
            "  python needle_tissue_dsp.py --list-methods        # catalogue only\n"
            "  python needle_tissue_dsp.py --compare air.wav silicon.wav\n"
            "  python needle_tissue_dsp.py sig.wav --skip features idf\n"
        ),
    )
    parser.add_argument("file", nargs="?", default=None,
                        help="Input audio file (.wav, .npy, .txt, .csv).")
    parser.add_argument("--compare", nargs="+", metavar="FILE", default=None,
                        help="Run multi-file comparison overlay across the listed files.")
    parser.add_argument("--output-dir", "-o", default=None,
                        help="Parent output directory (default: input file's folder).")
    parser.add_argument("--skip", nargs="+", metavar="CATEGORY", default=None,
                        choices=["filtering", "envelope", "segmentation",
                                 "time_frequency", "spectral", "features", "idf"],
                        help="Categories to skip from the pipeline.")
    parser.add_argument("--list-methods", action="store_true",
                        help="Print the full method catalogue and exit.")
    args = parser.parse_args()

    print("═" * 74)
    print("  🔬  needle_tissue_dsp — Vibroacoustic DSP Pipeline")
    print("       implements every method from the literature review")
    print("═" * 74)

    if args.list_methods:
        list_methods()
        return

    # ── Multi-file comparison mode ──────────────────────────────────────
    if args.compare:
        paths = [Path(p) for p in args.compare]
        out = Path(args.output_dir) if args.output_dir else None
        try:
            compare_files(paths, output_dir=out)
        except Exception as e:
            print(f"\n  ❌  Comparison failed: {e}")
            sys.exit(1)
        return

    # ── Single-file pipeline ────────────────────────────────────────────
    file_path = Path(args.file) if args.file else _interactive_file_prompt()
    if not file_path.exists():
        print(f"\n  ❌  File not found: {file_path}")
        sys.exit(1)

    out_root = Path(args.output_dir) if args.output_dir else None
    try:
        run_full_pipeline(file_path, output_root=out_root, skip=args.skip)
    except KeyboardInterrupt:
        print("\n\n  ⚠️  Interrupted by user.")
        sys.exit(130)
    except Exception as e:
        print(f"\n  ❌  Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
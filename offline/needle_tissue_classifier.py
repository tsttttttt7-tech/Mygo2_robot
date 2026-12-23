#!/usr/bin/env python3
"""
needle_tissue_classifier.py — Single-Method Tissue-Layer Segmentation
══════════════════════════════════════════════════════════════════════════════

Unsupervised vibroacoustic tissue-layer segmentation using ONE chosen
feature method, with HMM-smoothed cluster labels and CUSUM change-point
detection.

Pipeline
────────
    1. Load signal               — WAV / NPY / TXT  via DSP.load_audio_file
                                    or  CSV column (interactive prompt).

    2. Filtering chain           — all from the DSP module:
         · DC-block HPF          (paper [21])
         · DWT Daubechies        (papers [12], [18], [19])
         · optional periodic
           noise subtraction     (paper [11])

    3. Window slicing            — fixed grid OR peak-anchored
                                    (papers [9], [15]).

    4. ONE feature method        — chosen by the user, e.g.:
         · CWT-Enhanced          (22-feat: ridges + bands + entropy +
                                  singularity + phase + coherence)
         · CWT-13feat            (papers [18], [19] + non-stationarity)
         · Cepstrum-Lifted       (paper [7])
         · Handcrafted-19        (paper [4])
         · FFT-Harmonics         (paper [23])
         · CWT-Scalogram-5       (5-stat summary)
         · AR-Pole-2             (paper [12])

    5. Clustering                — KMeans, GMM, Agglomerative.
                                    k swept across [k_min … k_max] (or fixed)
                                    and chosen by silhouette score.

    6. HMM smoothing             — Viterbi-style label smoothing produces
                                    long contiguous tissue regions.

    7. CUSUM change-points       — multivariate change-point detection on
                                    the feature matrix gives an independent
                                    second opinion on boundary timing.

    8. Outputs (per recording):
         · timeline.png
         · pca_projection.png
         · changepoints.png
         · segmentation.csv
         · master_report.json

For CWT-Enhanced, the classifier uses a fast path: ONE CWT computed on the
full filtered signal, then sliced per window.  This is dramatically faster
than recomputing the CWT for every window when recordings are long.

Usage
─────
    python needle_tissue_classifier.py                # interactive
    python needle_tissue_classifier.py rec.wav        # one-shot, prompts for method+k
    python needle_tissue_classifier.py rec.wav --method CWT-Enhanced --k 2
    python needle_tissue_classifier.py --list-methods
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")
np.random.seed(42)

# ---------------------------------------------------------------------------
# Import the canonical DSP module
# ---------------------------------------------------------------------------
try:
    import needle_tissue_dsp as dsp
except ImportError as exc:
    print("[FATAL] needle_tissue_dsp.py must be on the Python path.\n"
          f"        ImportError: {exc}")
    sys.exit(1)

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

CFG = {
    # Acquisition
    "DEFAULT_SR":        16000,

    # Filtering chain (papers 21, 12/18/19, 11)
    "APPLY_HPF_DC":          True,
    "APPLY_DWT_DENOISE":     False,   # FIX: zeroing every band <1 % of the energy deleted the weak
                                      #      high-frequency texture bands (paper vs leather lives there)
    "APPLY_PERIODIC_DENOISE": False,

    # Windowing
    "WINDOW_SEC":            0.10,
    "HOP_SEC":               0.025,
    "WINDOWING":             "fixed",   # "fixed" or "peak"

    # k-sweep
    "K_RANGE":               (2, 5),
    "K_FIXED":               None,

    # Method-specific knobs
    "CEPSTRUM_QUEF_LOW":       3,
    "CEPSTRUM_QUEF_HIGH":      64,
    "CEPSTRUM_LIFTER":         "sine",

    # CWT (for both CWT-13feat and CWT-Enhanced)
    "CWT_IDF_POWER_THRESHOLD": 0.10,
    "CWT_CUSTOM_BANDS":        None,
    # CWT-Enhanced fast-path scale grid
    "CWT_ENHANCED_N_SCALES":   64,
    "CWT_ENHANCED_F_MIN":      80.0,    # Hz; raised to f_max if too low for window
    "CWT_ENHANCED_F_MAX":      None,    # None ⇒ 0.98·sr/2
    # CWT-Enhanced feature-group selection
    # None ⇒ all 8 groups (35 features). Override by CLI: --cwt-features.
    # Examples:
    #   "energy,bands,phase"           → just those 3 groups
    #   "all,-multifractal"            → everything except multifractal
    #   ["ridge", "phase"]             → list form also accepted
    "CWT_ENHANCED_GROUPS":     None,

    # Contact gate (FIX): windows with no needle contact (still needle, lifts between strokes) are
    # not a tissue.  Before, they always became an extra cluster and cut every tissue into pieces.
    "CONTACT_GATE":          True,
    "CONTACT_MARGIN_DB":     8.0,     # contact = louder than the quiet floor by this much
    "MIN_SEG_SEC":           0.30,    # tissue pieces shorter than this are merged into a neighbour

    # HMM smoothing
    "VITERBI_SWITCH_LOGP":   -3.0,

    # CUSUM
    "CUSUM_K_FACTOR":        0.5,
    "CUSUM_H_FACTOR":        5.0,
    "CUSUM_MIN_DIST":        10,
}


# ═══════════════════════════════════════════════════════════════════════════
# Method registry — every method points to a DSP-module function
# ═══════════════════════════════════════════════════════════════════════════

def _get_method_registry() -> Dict[str, Dict]:
    """Available feature methods.  Each entry: {fn, description, requires}.

    The ``fn`` for CWT-Enhanced is a placeholder that should never be called
    directly — the classifier uses a fast pre-compute path instead.  The
    placeholder lets `--list-methods` and the interactive menu work.
    """
    reg: Dict[str, Dict] = {}

    reg["CWT-Enhanced"] = {
        # Per-window function (slow path).  The classifier prefers the fast
        # pre-compute path that uses dsp._cwt_features_from_slice instead.
        "fn": lambda w, sr: dsp.compute_cwt_enhanced(
            w, sr,
            n_scales=CFG.get("CWT_ENHANCED_N_SCALES", 64),
            f_min=CFG.get("CWT_ENHANCED_F_MIN", 80.0),
            f_max=CFG.get("CWT_ENHANCED_F_MAX"),
            idf_power_threshold=CFG.get("CWT_IDF_POWER_THRESHOLD", 0.10),
            custom_bands=CFG.get("CWT_CUSTOM_BANDS"),
            groups=dsp.resolve_cwt_groups(CFG.get("CWT_ENHANCED_GROUPS")),
        ),
        "description": "modular: 8 toggleable groups, up to 35 features",
        "requires_pywt": True,
        "fast_path": True,
    }
    reg["CWT-13feat"] = {
        "fn": lambda w, sr: dsp.compute_cwt_13feat(
            w, sr,
            idf_power_threshold=CFG.get("CWT_IDF_POWER_THRESHOLD", 0.10),
            custom_bands=CFG.get("CWT_CUSTOM_BANDS"),
        ),
        "description": "papers [18][19] + non-stationarity volatility",
        "requires_pywt": True,
    }
    reg["CWT-9feat"] = {
        "fn": lambda w, sr: dsp.compute_cwt_9feat(w, sr),
        "description": "papers [18][19]  (legacy 9-feature CWT)",
        "requires_pywt": True,
    }
    reg["Cepstrum-Lifted"] = {
        "fn": lambda w, sr: dsp.compute_cepstrum_lifted(
            w, sr,
            quefrency_low=CFG.get("CEPSTRUM_QUEF_LOW", 3),
            quefrency_high=CFG.get("CEPSTRUM_QUEF_HIGH", 64),
            lifter=CFG.get("CEPSTRUM_LIFTER", "sine"),
        ),
        "description": "paper [7]   — quef 3–64 + sine lifter (improved)",
        "requires_pywt": False,
    }
    reg["Cepstrum-256"] = {
        "fn": lambda w, sr: dsp.compute_cepstrum_coeffs(w, sr),
        "description": "paper [7]   — first 256 quefrencies (legacy)",
        "requires_pywt": False,
    }
    reg["Handcrafted-19"] = {
        "fn": lambda w, sr: dsp.compute_handcrafted_19(w, sr),
        "description": "paper [4]   — 19-element statistical/spectral vector",
        "requires_pywt": False,
    }
    reg["FFT-Harmonics"] = {
        "fn": lambda w, sr: dsp.compute_fft_3freq(w, sr),
        "description": "paper [23]  — magnitudes at 0.5/1.0/1.5 kHz",
        "requires_pywt": False,
    }
    reg["CWT-Scalogram-5"] = {
        "fn": lambda w, sr: dsp.compute_cwt_summary(w, sr),
        "description": "5-stat scalogram summary (mean/std/max/Δ²/hi-ratio)",
        "requires_pywt": True,
    }
    reg["AR-Pole-2"] = {
        "fn": lambda w, sr: dsp.compute_ar_dominant_pole(w, sr),
        "description": "paper [12]  — TV-MEP dominant resonance pole",
        "requires_pywt": False,
    }
    return reg


def _resolve_method_name(user_input: str,
                         registry: Dict[str, Dict]) -> Optional[str]:
    """Match a user string to a method name (case-insensitive substring)."""
    if not user_input:
        return None
    s = user_input.strip().lower()
    if not s:
        return None
    for name in registry:
        if name.lower() == s:
            return name
    matches = [n for n in registry if s in n.lower()]
    if len(matches) == 1:
        return matches[0]
    return None


# ═══════════════════════════════════════════════════════════════════════════
# Fast-path feature extraction for CWT-Enhanced
# ═══════════════════════════════════════════════════════════════════════════

def _extract_cwt_enhanced_fast(signal: np.ndarray, sr: int,
                               centers: np.ndarray,
                               window_sec: float) -> np.ndarray:
    """Compute a 22-D CWT-Enhanced feature for every window using ONE CWT.

    Strategy
    --------
    1. Compute log-spaced scales over [f_min, f_max] using the proper
       PyWavelets scale formula: ``scale = fc · sr / target_freq``.
    2. Run one CWT on the entire filtered signal — much faster than N CWTs
       per recording.
    3. For every window, slice ``power[:, start:end]`` (and ``coef`` for
       phase coherence) and call ``dsp._cwt_features_from_slice`` — the
       canonical implementation of the 22-D feature set.

    Edge windows (whose extent falls outside the signal) are dropped, not
    clipped — clipping silently distorts feature values for boundary
    samples.

    Returns
    -------
    X : (n_kept_windows, 22) feature matrix
    keep_mask : (n_centers,) boolean — which centres survived edge filtering
    """
    if not dsp.HAS_PYWT:
        raise RuntimeError("CWT-Enhanced needs pywt; pywt is not available.")
    import pywt

    n = len(signal)
    win_len = int(round(window_sec * sr))
    half = win_len // 2

    nyq = sr / 2.0
    f_max = CFG.get("CWT_ENHANCED_F_MAX")
    if f_max is None or f_max > nyq:
        f_max = nyq * 0.98
    f_min = max(CFG.get("CWT_ENHANCED_F_MIN", 80.0), 2.0 * sr / max(2, win_len))
    n_scales = int(CFG.get("CWT_ENHANCED_N_SCALES", 64))

    wavelet = "cmor1.5-1.0"
    fc = pywt.central_frequency(wavelet)

    target_freqs = np.geomspace(f_min, f_max, n_scales)
    # PyWavelets scale ↔ frequency relationship
    scales = (fc * sr) / target_freqs

    print(f"    CWT pre-compute: {n_scales} log-spaced scales over "
          f"[{f_min:.1f}, {f_max:.1f}] Hz")
    coef, freqs = pywt.cwt(signal, scales, wavelet, sampling_period=1.0 / sr)
    power = np.abs(coef) ** 2
    print(f"    scalogram shape: {power.shape}")

    # Resolve feature-group selection
    groups = dsp.resolve_cwt_groups(CFG.get("CWT_ENHANCED_GROUPS"))
    n_feats = dsp.cwt_feature_dim(groups)
    print(f"    feature groups: {groups}  ({n_feats} features)")

    # Build window indices, dropping edge windows that don't fully fit.
    center_samples = np.round(centers * sr).astype(int)
    starts = center_samples - half
    ends   = starts + win_len
    keep   = (starts >= 0) & (ends <= n)
    if not np.all(keep):
        n_dropped = int(np.sum(~keep))
        print(f"    dropping {n_dropped} edge window(s) that don't fully fit "
              f"(out of {len(centers)})")

    feats: List[np.ndarray] = []
    for s, e, ok in zip(starts, ends, keep):
        if not ok:
            continue
        feats.append(dsp._cwt_features_from_slice(
            power[:, s:e], coef[:, s:e], freqs, scales, sr,
            idf_power_threshold=CFG.get("CWT_IDF_POWER_THRESHOLD", 0.10),
            custom_bands=CFG.get("CWT_CUSTOM_BANDS"),
            groups=groups,
        ))

    # Free the large matrices ASAP — they can be 100s of MB on long recordings.
    del coef, power
    if not feats:
        raise RuntimeError("All windows were dropped by edge filtering.")
    return np.stack(feats), keep


# ═══════════════════════════════════════════════════════════════════════════
# Palette
# ═══════════════════════════════════════════════════════════════════════════

def _palette(n: int) -> List[str]:
    base = ["#4e79a7", "#f28e2c", "#e15759", "#76b7b2",
            "#59a14f", "#edc949", "#af7aa1", "#ff9da7"]
    if n <= len(base):
        return base[:n]
    cmap = cm.get_cmap("tab10", n)
    return [cmap(i) for i in range(n)]


# ═══════════════════════════════════════════════════════════════════════════
# I/O — supports WAV/NPY/TXT (via DSP) and CSV
# ═══════════════════════════════════════════════════════════════════════════

def _strip_quotes(s: str) -> str:
    s = s.strip()
    if s.startswith(('"', "'")) and s.endswith(('"', "'")):
        return s[1:-1]
    return s


def _ask_column(prompt: str, available: List[str],
                allow_none: bool = False) -> Optional[str]:
    while True:
        try:
            ans = _strip_quotes(input(prompt))
        except EOFError:
            ans = ""
        if not ans or ans.lower() == "none":
            if allow_none:
                return None
            print("  Must provide a column. Try again.")
            continue
        if ans.isdigit():
            idx = int(ans)
            if 0 <= idx < len(available):
                return available[idx]
            print(f"  Index {idx} out of range. Try again.")
            continue
        if ans in available:
            return ans
        lower = {c.lower(): c for c in available}
        if ans.lower() in lower:
            return lower[ans.lower()]
        print(f"  Column {ans!r} not found. Try a name from the list "
              f"or its index.")


def load_recording(path: Path,
                   default_sr: int = 16000,
                   csv_signal_col: Optional[str] = None,
                   csv_time_col: Optional[str] = None
                   ) -> Tuple[np.ndarray, int, np.ndarray, str]:
    """Load a recording from any supported file type."""
    suffix = path.suffix.lower()

    if suffix in {".wav", ".npy", ".txt"}:
        sig_arr, sr, _meta = dsp.load_audio_file(path)
        t = np.arange(len(sig_arr)) / sr
        return sig_arr, sr, t, path.stem

    if suffix != ".csv":
        raise ValueError(f"Unsupported file type: {suffix}. "
                         "Expected .wav, .npy, .txt, or .csv")

    df = pd.read_csv(path, nrows=5)
    cols = list(df.columns)

    if csv_signal_col is None:
        print("\nColumns found in CSV:")
        for i, c in enumerate(cols):
            print(f"  [{i:>2}]  {c:<25} (dtype: {df[c].dtype})")
        print()
        csv_signal_col = _ask_column("Signal column (name or index): ",
                                      cols, allow_none=False)
        csv_time_col = _ask_column(
            "Time column (name or index, or 'none' to use sample rate): ",
            cols, allow_none=True)

    df = pd.read_csv(path)
    if not np.issubdtype(df[csv_signal_col].dtype, np.number):
        df[csv_signal_col] = pd.to_numeric(df[csv_signal_col], errors="coerce")
        df = df.dropna(subset=[csv_signal_col])

    sig_arr = df[csv_signal_col].values.astype(np.float64)

    if csv_time_col is not None:
        if not np.issubdtype(df[csv_time_col].dtype, np.number):
            df[csv_time_col] = pd.to_numeric(df[csv_time_col], errors="coerce")
        t = df[csv_time_col].values.astype(np.float64)
        valid = ~np.isnan(t) & ~np.isnan(sig_arr)
        t = t[valid]
        sig_arr = sig_arr[valid]
        order = np.argsort(t)
        t = t[order]
        sig_arr = sig_arr[order]
        if len(t) > 1:
            sr = int(round(1.0 / np.median(np.diff(t))))
        else:
            sr = default_sr
    else:
        sr = default_sr
        t = np.arange(len(sig_arr)) / sr

    if len(sig_arr) == 0:
        raise ValueError("No usable rows after CSV column validation.")

    return sig_arr, sr, t, path.stem


# ═══════════════════════════════════════════════════════════════════════════
# Filtering chain
# ═══════════════════════════════════════════════════════════════════════════

def apply_filtering_chain(signal: np.ndarray, sr: int,
                          apply_hpf: bool = True,
                          apply_dwt: bool = True,
                          apply_periodic: bool = False) -> np.ndarray:
    import scipy.signal as ssig
    y = np.asarray(signal, dtype=np.float64).copy()

    if apply_hpf:
        cutoff = 75.0
        if cutoff < sr / 2:
            sos = ssig.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
            y = ssig.sosfiltfilt(sos, y)
            print(f"    ✓ HPF {cutoff} Hz applied  (paper 21)")

    if apply_dwt and dsp.HAS_PYWT:
        try:
            import pywt
            wavelet = "db4"
            max_level = pywt.dwt_max_level(len(y), pywt.Wavelet(wavelet).dec_len)
            level = min(10, max_level)
            coeffs = pywt.wavedec(y, wavelet, level=level)
            energies = np.array([float(np.sum(c.astype(np.float64) ** 2))
                                 for c in coeffs])
            total = float(np.sum(energies)) + 1e-12
            keep = energies / total >= 0.01
            cleaned = [c if keep[i] else np.zeros_like(c)
                       for i, c in enumerate(coeffs)]
            y_rec = pywt.waverec(cleaned, wavelet)[:len(y)]
            y = y_rec
            kept = int(np.sum(keep))
            print(f"    ✓ DWT denoise (db4, {level} levels, kept {kept}/{len(coeffs)} bands)  "
                  f"(papers 12, 18, 19)")
        except Exception as e:
            print(f"    ⚠ DWT denoise skipped: {e}")

    if apply_periodic:
        period = 2048
        if len(y) >= 2 * period:
            n_seg = len(y) // period
            stack = y[:n_seg * period].reshape(n_seg, period)
            template = np.median(stack, axis=0)
            tile = np.tile(template, n_seg + 1)[:len(y)]
            y = y - tile
            print(f"    ✓ Periodic noise subtraction (period {period})  (paper 11)")

    return y


# ═══════════════════════════════════════════════════════════════════════════
# Clustering with k-sweep
# ═══════════════════════════════════════════════════════════════════════════

def cluster_with_sweep(X: np.ndarray,
                       k_range: Tuple[int, int] = (2, 5),
                       k_fixed: Optional[int] = None) -> Dict:
    """Run KMeans / GMM / Agglomerative for each k; pick best by silhouette."""
    Xs = StandardScaler().fit_transform(X)

    if k_fixed is not None:
        k_values = [int(k_fixed)]
    else:
        k_lo, k_hi = int(k_range[0]), int(k_range[1])
        k_values = list(range(max(2, k_lo), max(2, k_hi) + 1))

    all_results: List[Dict] = []
    best = None

    for k in k_values:
        for algo_name, ctor in [
            ("KMeans", lambda: KMeans(n_clusters=k, random_state=42, n_init=10)),
            ("GMM",    lambda: GaussianMixture(n_components=k, random_state=42)),
            ("Agg",    lambda: AgglomerativeClustering(n_clusters=k)),
        ]:
            try:
                labels = ctor().fit_predict(Xs)
            except Exception:
                continue
            if len(set(labels)) < k:
                continue
            try:
                sil = float(silhouette_score(Xs, labels))
                db  = float(davies_bouldin_score(Xs, labels))
                ch  = float(calinski_harabasz_score(Xs, labels))
            except Exception:
                continue
            entry = {"k": k, "algo": algo_name, "silhouette": sil,
                     "davies_bouldin": db, "calinski_harabasz": ch,
                     "labels": labels}
            all_results.append(entry)
            if best is None or sil > best["silhouette"]:
                best = entry

    return {"best": best, "all": all_results}


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

def plot_timeline(t: np.ndarray, sig: np.ndarray,
                  centers: np.ndarray, labels: np.ndarray,
                  transitions: List[Tuple[int, float]],
                  cusum_times: List[float],
                  k: int, label: str, method: str,
                  out_path: Path) -> None:
    has_nc = bool(np.any(labels == k))
    palette = _palette(k) + ["#d9d9d9"]
    win_dur = float(centers[1] - centers[0]) if len(centers) > 1 else 0.1

    fig, ax = plt.subplots(figsize=(18, 6))
    for c, lbl in zip(centers, labels):
        ax.axvspan(c - win_dur / 2, c + win_dur / 2,
                   color=palette[lbl if 0 <= lbl <= k else 0], alpha=0.30)
    plot_step = max(1, len(sig) // 50_000)
    ax.plot(t[::plot_step], sig[::plot_step],
            color="black", linewidth=0.5, alpha=0.7, label="Signal")

    for _, tt in transitions:
        ax.axvline(tt, color="red", linestyle="--", linewidth=1.2, alpha=0.85)
    for tt in cusum_times:
        ax.axvline(tt, color="#0066ff", linestyle=":", linewidth=1.6, alpha=0.85)

    legend = [Patch(facecolor=palette[i], alpha=0.5,
                    label=f"Tissue_{i+1}") for i in range(k)]
    if has_nc:
        legend.append(Patch(facecolor=palette[k], alpha=0.5, label="No contact"))
    legend += [
        plt.Line2D([0], [0], color="red", linestyle="--",
                   label="HMM transition"),
        plt.Line2D([0], [0], color="#0066ff", linestyle=":",
                   label="CUSUM change-point"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=9, ncol=2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Tissue segmentation — {method} | k={k} | {label}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"    🖼  {out_path.name}")


def plot_pca_projection(X: np.ndarray, labels: np.ndarray,
                        k: int, label: str, method: str,
                        sil: float, out_path: Path) -> None:
    palette = _palette(k)
    Xs = StandardScaler().fit_transform(X)
    n_comp = min(2, Xs.shape[1])
    cmap = matplotlib.colors.ListedColormap(palette[:k])

    fig, ax = plt.subplots(figsize=(8, 7))
    if n_comp < 2:
        ax.scatter(np.zeros(len(Xs)), Xs[:, 0], c=labels, cmap=cmap,
                   s=22, alpha=0.8, edgecolors="k", linewidth=0.3,
                   vmin=0, vmax=k - 1)
        ax.set_xlabel("(1-D feature)")
        ax.set_ylabel("Feature value")
    else:
        X2 = PCA(n_components=2).fit_transform(Xs)
        ax.scatter(X2[:, 0], X2[:, 1], c=labels, cmap=cmap,
                   s=22, alpha=0.8, edgecolors="k", linewidth=0.3,
                   vmin=0, vmax=k - 1)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")

    ax.set_title(f"PCA projection — {method} | k={k} | sil={sil:.3f} | {label}")
    legend = [Patch(facecolor=palette[i], alpha=0.7, edgecolor="k",
                    label=f"Tissue_{i+1}") for i in range(k)]
    ax.legend(handles=legend, loc="best", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"    🖼  {out_path.name}")


def plot_changepoints(centers: np.ndarray, X: np.ndarray,
                      cusum_idx: List[int],
                      hmm_transitions: List[Tuple[int, float]],
                      label: str, method: str, out_path: Path) -> None:
    if len(centers) < 3 or X.size == 0:
        return
    Xz = StandardScaler().fit_transform(X)
    diffs = np.linalg.norm(np.diff(Xz, axis=0), axis=1)
    diff_t = centers[1:]

    fig, ax = plt.subplots(figsize=(18, 5))
    ax.plot(diff_t, diffs, color="#444444", linewidth=1.0, label="‖Δfeature‖")
    mu = float(np.mean(diffs))
    sd = float(np.std(diffs) + 1e-12)
    ax.axhline(mu + CFG["CUSUM_H_FACTOR"] * sd,
               color="orange", linestyle="--", linewidth=1.0,
               label=f"H = μ+{CFG['CUSUM_H_FACTOR']}σ")

    for i in cusum_idx:
        if i < len(centers):
            ax.axvline(centers[i], color="#0066ff", linestyle=":",
                       linewidth=1.6, alpha=0.85)
    for _, tt in hmm_transitions:
        ax.axvline(tt, color="red", linestyle="--", linewidth=1.0, alpha=0.7)

    legend = [
        plt.Line2D([0], [0], color="#444444", label="‖Δfeature‖"),
        plt.Line2D([0], [0], color="orange", linestyle="--", label="CUSUM threshold"),
        plt.Line2D([0], [0], color="#0066ff", linestyle=":", label="CUSUM boundary"),
        plt.Line2D([0], [0], color="red", linestyle="--", label="HMM transition"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=9)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Inter-window feature distance")
    ax.set_title(f"Change-point detection — {method} | {label}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"    🖼  {out_path.name}")


# ═══════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════

def find_output_root() -> Path:
    base_prefix = getattr(sys, "base_prefix", sys.prefix)
    if sys.prefix != base_prefix:
        root = Path(sys.prefix)
    else:
        try:
            root = Path(__file__).resolve().parent
        except NameError:
            root = Path.cwd()
    return root / "classifier"


def run_classifier(file_path: Path,
                   method: str,
                   csv_signal_col: Optional[str] = None,
                   csv_time_col: Optional[str] = None,
                   k_range: Optional[Tuple[int, int]] = None,
                   k_fixed: Optional[int] = None,
                   apply_filter: bool = True,
                   windowing: str = "fixed",
                   output_root: Optional[Path] = None) -> Path:
    """End-to-end single-method tissue segmentation."""

    print("═" * 78)
    print("  needle_tissue_classifier — single-method segmentation")
    print("═" * 78)

    registry = _get_method_registry()
    if method not in registry:
        raise ValueError(f"Unknown method: {method!r}. "
                         f"Available: {list(registry.keys())}")
    if registry[method].get("requires_pywt") and not dsp.HAS_PYWT:
        raise RuntimeError(f"Method {method} requires pywt, but it's not available.")

    # ── 1. Load ─────────────────────────────────────────────────────────
    print(f"\n[1] Loading: {file_path}")
    signal, sr, t, label = load_recording(
        file_path,
        default_sr=CFG["DEFAULT_SR"],
        csv_signal_col=csv_signal_col,
        csv_time_col=csv_time_col,
    )
    print(f"    sr = {sr} Hz | N = {len(signal):,} | duration = {len(signal)/sr:.3f} s")

    # ── 2. Filtering ────────────────────────────────────────────────────
    if apply_filter:
        print("\n[2] Filtering chain  (DSP module — papers 21, 12, 18, 19, 11)")
        signal = apply_filtering_chain(
            signal, sr,
            apply_hpf=CFG["APPLY_HPF_DC"],
            apply_dwt=CFG["APPLY_DWT_DENOISE"],
            apply_periodic=CFG["APPLY_PERIODIC_DENOISE"],
        )
    else:
        print("\n[2] Filtering chain  →  SKIPPED  (--no-filter)")

    # ── 3. Windowing ────────────────────────────────────────────────────
    print(f"\n[3] Windowing  ({windowing})")
    if windowing == "peak":
        windows, centers = dsp.slice_windows_peak_anchored(
            signal, sr, window_sec=CFG["WINDOW_SEC"])
        print(f"    {len(windows)} peak-anchored windows of "
              f"{CFG['WINDOW_SEC']*1000:.0f} ms  (papers 9, 15)")
    else:
        windows, centers = dsp.slice_windows_fixed(
            signal, sr,
            window_sec=CFG["WINDOW_SEC"],
            hop_sec=CFG["HOP_SEC"])
        print(f"    {len(windows)} fixed windows of "
              f"{CFG['WINDOW_SEC']*1000:.0f} ms, hop "
              f"{CFG['HOP_SEC']*1000:.0f} ms")

    if len(windows) < 6:
        print("[FATAL] Too few windows for clustering. "
              "Use a longer recording or smaller window.")
        sys.exit(1)

    # ── 4. Feature extraction (single method) ──────────────────────────
    print(f"\n[4] Feature extraction  →  {method}")
    print(f"    {registry[method]['description']}")

    if registry[method].get("fast_path") and method == "CWT-Enhanced":
        # ONE CWT on the full signal, then slice per window — much faster
        # than recomputing the CWT for every window on long recordings.
        X, edge_keep = _extract_cwt_enhanced_fast(
            signal, sr, centers, window_sec=CFG["WINDOW_SEC"]
        )
        if not np.all(edge_keep):
            # Drop matching entries from windows / centers / t-aligned arrays.
            centers = centers[edge_keep]
            windows = windows[edge_keep]
    else:
        feature_fn = registry[method]["fn"]
        X = np.stack([feature_fn(w, sr) for w in windows])

    print(f"    feature matrix: {X.shape}")

    # ── 4b. Contact gate ───────────────────────────────────────────────
    all_centers = centers
    level_db = np.array([20 * np.log10(np.std(w) + 1e-12) for w in windows])
    contact = np.ones(len(windows), bool)
    if CFG["CONTACT_GATE"]:
        floor = float(np.percentile(level_db, 5))
        if np.median(level_db) - floor > 2 * CFG["CONTACT_MARGIN_DB"]:   # only if the file has real silence
            contact = level_db > floor + CFG["CONTACT_MARGIN_DB"]
        print(f"\n[4b] Contact gate: floor {floor:.1f} dB, contact > {floor + CFG['CONTACT_MARGIN_DB']:.1f} dB "
              f"→ {int(contact.sum())} contact / {int((~contact).sum())} no-contact windows")
    if contact.sum() < 6:
        print("[FATAL] Too few contact windows for clustering.")
        sys.exit(1)
    X = X[contact]
    centers = all_centers[contact]

    # ── 5. Clustering ───────────────────────────────────────────────────
    k_range_used = k_range or CFG["K_RANGE"]
    k_fixed_used = k_fixed if k_fixed is not None else CFG["K_FIXED"]

    if k_fixed_used is not None:
        print(f"\n[5] Clustering  (k FIXED = {k_fixed_used}; algorithms = KMeans/GMM/Agg)")
    else:
        print(f"\n[5] Clustering  (k swept ∈ {k_range_used}; algorithms = KMeans/GMM/Agg)")

    cluster_res = cluster_with_sweep(X, k_range=k_range_used, k_fixed=k_fixed_used)
    if cluster_res["best"] is None:
        print("[FATAL] Clustering failed for all (k, algo) combinations.")
        sys.exit(1)

    best = cluster_res["best"]
    raw_labels = best["labels"]
    k_used     = best["k"]
    sil        = best["silhouette"]
    print(f"    best: k={k_used} | {best['algo']} | sil={sil:.3f}  "
          f"(db={best['davies_bouldin']:.3f}, ch={best['calinski_harabasz']:.1f})")

    raw_occ = np.bincount(raw_labels, minlength=k_used)
    print(f"    raw cluster occupancy: "
          f"{'/'.join(str(int(c)) for c in raw_occ)}")

    # ── 6. HMM smoothing ────────────────────────────────────────────────
    print("\n[6] HMM (Viterbi) label smoothing")
    smoothed_labels = dsp.viterbi_label_smooth(
        raw_labels, n_states=k_used,
        switch_logp=CFG["VITERBI_SWITCH_LOGP"])

    smoothed_occ = np.bincount(smoothed_labels, minlength=k_used)
    raw_balance      = float(np.min(raw_occ)      / max(1, raw_occ.sum()))
    smoothed_balance = float(np.min(smoothed_occ) / max(1, smoothed_occ.sum()))

    if raw_balance >= 0.05 and smoothed_balance < 0.01:
        print(f"    ⚠ Viterbi collapsed a balanced ({'/'.join(str(int(c)) for c in raw_occ)}) "
              f"input to a degenerate ({'/'.join(str(int(c)) for c in smoothed_occ)}) output. "
              f"Falling back to raw labels — try --switch-logp -1.5 or -1.0.")
        smoothed_labels = raw_labels.copy()
        smoothed_occ    = raw_occ

    # FIX: merge pieces shorter than MIN_SEG_SEC into the longer neighbour
    min_len = max(1, int(round(CFG["MIN_SEG_SEC"] / CFG["HOP_SEC"])))
    for _ in range(50):
        cuts = np.r_[0, np.where(np.diff(smoothed_labels) != 0)[0] + 1, len(smoothed_labels)]
        runs = [(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        short = [i for i, (a, b) in enumerate(runs) if b - a < min_len]
        if not short or len(runs) == 1:
            break
        i = min(short, key=lambda i: runs[i][1] - runs[i][0])
        a, b = runs[i]
        left = runs[i - 1] if i > 0 else None
        right = runs[i + 1] if i + 1 < len(runs) else None
        nb = max([r for r in (left, right) if r is not None], key=lambda r: r[1] - r[0])
        smoothed_labels[a:b] = smoothed_labels[nb[0]]
    # tissue numbers in order of first appearance
    order = list(dict.fromkeys(smoothed_labels.tolist()))
    remap = {old: new for new, old in enumerate(order + [c for c in range(k_used) if c not in order])}
    smoothed_labels = np.array([remap[c] for c in smoothed_labels])
    raw_labels = np.array([remap[c] for c in raw_labels])
    smoothed_occ = np.bincount(smoothed_labels, minlength=k_used)

    hmm_changes = np.where(np.diff(smoothed_labels) != 0)[0]
    hmm_transitions: List[Tuple[int, float]] = [
        (int(c), float(centers[c])) for c in hmm_changes]
    print(f"    HMM transitions: {len(hmm_transitions)}")
    for idx, tt in hmm_transitions:
        print(f"      · window {idx} @ t = {tt:.3f} s")

    print(f"\n    Final cluster occupancy:")
    for i, c in enumerate(smoothed_occ):
        pct = 100.0 * c / max(1, len(smoothed_labels))
        print(f"      · Tissue_{i+1}: {c:>5} windows ({pct:5.1f}%)")

    # ── 7. CUSUM change-point detection ────────────────────────────────
    print("\n[7] CUSUM change-point detection (multivariate)")
    cusum_idx = dsp.detect_changepoints_cusum(
        StandardScaler().fit_transform(X),
        k_factor=CFG["CUSUM_K_FACTOR"],
        h_factor=CFG["CUSUM_H_FACTOR"],
        min_distance=CFG["CUSUM_MIN_DIST"])
    cusum_times = [float(centers[i]) for i in cusum_idx
                   if 0 <= i < len(centers)]
    print(f"    CUSUM change-points: {len(cusum_idx)}")
    for i, tt in zip(cusum_idx, cusum_times):
        print(f"      · window {i} @ t = {tt:.3f} s")

    # back to every window: no-contact windows get state k ("No contact")
    contact_centers, X_contact, contact_labels = centers, X, smoothed_labels
    full = np.full(len(all_centers), k_used); full[contact] = smoothed_labels
    full_raw = np.full(len(all_centers), k_used); full_raw[contact] = raw_labels
    centers, smoothed_labels, raw_labels = all_centers, full, full_raw

    # ── 8. Output folder ───────────────────────────────────────────────
    if output_root is None:
        output_root = find_output_root()
    safe_label  = "".join(c if (c.isalnum() or c == "_") else "_" for c in label)
    safe_method = "".join(c if (c.isalnum() or c == "_") else "_" for c in method)
    out_dir = output_root / f"{safe_label}__{safe_method}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[8] Writing outputs → {out_dir.resolve()}")

    # ── 9. Plots ────────────────────────────────────────────────────────
    plot_timeline(t, signal, centers, smoothed_labels,
                  hmm_transitions, cusum_times,
                  k_used, label, method,
                  out_dir / "timeline.png")
    plot_pca_projection(X_contact, contact_labels, k_used, label, method, sil,
                        out_dir / "pca_projection.png")
    plot_changepoints(contact_centers, X_contact, cusum_idx, hmm_transitions,
                      label, method, out_dir / "changepoints.png")

    # ── 10. CSV ────────────────────────────────────────────────────────
    df_out = pd.DataFrame({
        "window_idx":    np.arange(len(centers)),
        "center_time_s": centers,
        "raw_cluster":   raw_labels,
        "cluster":       smoothed_labels,
        "tissue_name":   [f"Tissue_{c+1}" if c < k_used else "No_contact" for c in smoothed_labels],
        "contact":       contact,
        "level_db":      level_db,
    })
    csv_path = out_dir / "segmentation.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"    💾 {csv_path.name}")

    # ── 11. JSON report ────────────────────────────────────────────────
    report = {
        "timestamp":          datetime.now().isoformat(),
        "input_file":         str(file_path),
        "label":              label,
        "method":             method,
        "method_description": registry[method]["description"],
        "sr_hz":              sr,
        "n_samples":          int(len(signal)),
        "duration_s":         float(len(signal) / sr),
        "windowing":          windowing,
        "window_sec":         CFG["WINDOW_SEC"],
        "hop_sec":            CFG["HOP_SEC"],
        "n_windows":          int(len(centers)),
        "filtering_applied":  bool(apply_filter),
        "filter_steps": {
            "hpf_75hz":          apply_filter and CFG["APPLY_HPF_DC"],
            "dwt_denoise":       apply_filter and CFG["APPLY_DWT_DENOISE"],
            "periodic_subtract": apply_filter and CFG["APPLY_PERIODIC_DENOISE"],
        },
        "k_used":            int(k_used),
        "best_algorithm":    best["algo"],
        "silhouette":        float(sil),
        "davies_bouldin":    float(best["davies_bouldin"]),
        "calinski_harabasz": float(best["calinski_harabasz"]),
        "all_k_scores": [
            {"k": e["k"], "algo": e["algo"],
             "silhouette":      e["silhouette"],
             "davies_bouldin":  e["davies_bouldin"],
             "calinski_harabasz": e["calinski_harabasz"]}
            for e in cluster_res["all"]
        ],
        "cluster_occupancy":  {f"Tissue_{i+1}": int(smoothed_occ[i])
                                for i in range(k_used)},
        "hmm_transitions":    [{"window_idx": idx, "time_s": tt}
                                for idx, tt in hmm_transitions],
        "cusum_changepoints": [{"window_idx": int(i),
                                "time_s": float(contact_centers[i])}
                                for i in cusum_idx
                                if 0 <= i < len(contact_centers)],
        "cwt_groups_resolved": (
            dsp.resolve_cwt_groups(CFG.get("CWT_ENHANCED_GROUPS"))
            if method == "CWT-Enhanced" else None
        ),
        "cwt_feature_names": (
            dsp.cwt_feature_names(
                dsp.resolve_cwt_groups(CFG.get("CWT_ENHANCED_GROUPS")))
            if method == "CWT-Enhanced" else None
        ),
        "config":             {k: (list(v) if isinstance(v, tuple) else v)
                                for k, v in CFG.items()},
    }
    json_path = out_dir / "master_report.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"    💾 {json_path.name}")

    print("\n" + "═" * 78)
    print(f"  ✓ DONE — {method} | k={k_used} | sil={sil:.3f} | {label}")
    print("═" * 78)
    return out_dir


# ═══════════════════════════════════════════════════════════════════════════
# Interactive prompts
# ═══════════════════════════════════════════════════════════════════════════

def _interactive_cwt_groups_prompt() -> Optional[str]:
    """Ask the user which CWT-Enhanced feature groups to use.

    Returns a string spec (suitable for `dsp.resolve_cwt_groups`) or None
    to mean 'all groups, default'.
    """
    groups = list(dsp.CWT_GROUP_ORDER)

    print("\n┌──────────────────────────────────────────────────────────────────┐")
    print("│  CWT-Enhanced — which feature groups to use?                     │")
    print("├──────────────────────────────────────────────────────────────────┤")
    for i, g in enumerate(groups):
        n = len(dsp.CWT_FEATURE_GROUPS[g])
        print(f"│  [{i}] {g:<14} ({n:>2} features)")
    print("├──────────────────────────────────────────────────────────────────┤")
    print( "│  · Press Enter        → default (ALL groups, 35 features)        │")
    print( "│  · 'energy,bands'     → CSV of group names                       │")
    print( "│  · '0,1,7'            → CSV of indices                           │")
    print( "│  · 'all,-3'           → exclude by index (here group 3 = entropy)│")
    print( "│  · 'all,-multifrac'   → exclude by name prefix                   │")
    print("└──────────────────────────────────────────────────────────────────┘")

    while True:
        try:
            ans = input("\n  Groups = ").strip()
        except EOFError:
            ans = ""
        if not ans:
            print("  → using all 8 groups (35 features)")
            return None

        # Normalise: convert any numeric tokens to group names
        tokens_in = [t.strip() for t in ans.split(",") if t.strip()]
        tokens_out: List[str] = []
        ok = True
        for tok in tokens_in:
            t = tok.lower()
            sign = ""
            if t.startswith("-"):
                sign = "-"
                t = t[1:]
            if t in ("all", "default"):
                tokens_out.append(("-" if sign else "") + t)
            elif t.isdigit():
                idx = int(t)
                if 0 <= idx < len(groups):
                    tokens_out.append(sign + groups[idx])
                else:
                    print(f"  Index {idx} out of range. Try again.")
                    ok = False
                    break
            else:
                # Allow prefix match for convenience
                matches = [g for g in groups if g.lower().startswith(t)]
                if len(matches) == 1:
                    tokens_out.append(sign + matches[0])
                elif t in groups:
                    tokens_out.append(sign + t)
                else:
                    print(f"  Couldn't resolve {tok!r}. Try again.")
                    ok = False
                    break
        if not ok:
            continue

        spec = ",".join(tokens_out)
        try:
            resolved = dsp.resolve_cwt_groups(spec)
        except ValueError as e:
            print(f"  {e}")
            continue
        n = dsp.cwt_feature_dim(resolved)
        print(f"  → {resolved} ({n} features)")
        return spec


def _interactive_path() -> Path:
    print("\nEnter the path to your recording.")
    print(" Supported: .wav  |  .npy  |  .txt  |  .csv")
    raw = input("\n  File path: ").strip()
    raw = _strip_quotes(raw)
    if not raw:
        print("[FATAL] No path provided.")
        sys.exit(1)
    return Path(os.path.abspath(os.path.expanduser(raw)))


def _interactive_method_prompt(default: str = "CWT-Enhanced") -> str:
    """Ask the user which feature method to use."""
    registry = _get_method_registry()
    methods = list(registry.keys())

    print("\n┌──────────────────────────────────────────────────────────────────┐")
    print("│  Which feature method?                                           │")
    print("├──────────────────────────────────────────────────────────────────┤")
    for i, m in enumerate(methods):
        marker = " ←" if m == default else ""
        avail  = "" if (not registry[m].get("requires_pywt") or dsp.HAS_PYWT) else "  [unavailable: needs pywt]"
        print(f"│  [{i}] {m:<18} {registry[m]['description'][:34]:<34}{marker}{avail}")
    print("├──────────────────────────────────────────────────────────────────┤")
    print(f"│  · Press Enter           → default ({default})")
    print( "│  · Number or name        → e.g. '1', 'CWT-13feat', 'cepstrum'    │")
    print("└──────────────────────────────────────────────────────────────────┘")

    while True:
        try:
            ans = input("\n  Method = ").strip()
        except EOFError:
            ans = ""
        if not ans:
            print(f"  → using default: {default}")
            return default
        if ans.isdigit():
            idx = int(ans)
            if 0 <= idx < len(methods):
                m = methods[idx]
                if registry[m].get("requires_pywt") and not dsp.HAS_PYWT:
                    print(f"  {m} requires pywt (not installed). Try another.")
                    continue
                print(f"  → {m}")
                return m
            print(f"  Index {idx} out of range. Try again.")
            continue
        m = _resolve_method_name(ans, registry)
        if m is None:
            print(f"  Couldn't resolve {ans!r}. Try a number or part of a name.")
            continue
        if registry[m].get("requires_pywt") and not dsp.HAS_PYWT:
            print(f"  {m} requires pywt (not installed). Try another.")
            continue
        print(f"  → {m}")
        return m


def _interactive_k_prompt(default_range: Tuple[int, int] = (2, 5)
                           ) -> Tuple[Optional[int], Optional[Tuple[int, int]]]:
    lo_d, hi_d = default_range
    print("\n┌──────────────────────────────────────────────────────────────────┐")
    print("│  How many tissue clusters / classes do you want?                 │")
    print("├──────────────────────────────────────────────────────────────────┤")
    print("│  · Enter a NUMBER       e.g.  2  3  4  5  …                      │")
    print(f"│  · Enter 'auto'         → sweep [{lo_d}..{hi_d}] and pick by silhouette  │")
    print("│  · Enter 'auto N M'     → custom sweep range, e.g. 'auto 2 7'    │")
    print(f"│  · Press Enter          → default (auto sweep [{lo_d}..{hi_d}])           │")
    print("└──────────────────────────────────────────────────────────────────┘")

    while True:
        try:
            ans = input("\n  k = ").strip().lower()
        except EOFError:
            ans = ""
        if not ans or ans == "auto":
            print(f"  → auto-sweeping k ∈ [{lo_d}, {hi_d}]")
            return None, default_range
        if ans.startswith("auto"):
            parts = ans.split()
            if len(parts) == 3:
                try:
                    a, b = int(parts[1]), int(parts[2])
                    if 2 <= a <= b <= 20:
                        print(f"  → auto-sweeping k ∈ [{a}, {b}]")
                        return None, (a, b)
                except ValueError:
                    pass
            print("  Couldn't parse that range. Try 'auto 2 6' or just a number.")
            continue
        if ans.isdigit():
            k = int(ans)
            if 2 <= k <= 20:
                print(f"  → fixed k = {k}")
                return k, None
            print("  k must be between 2 and 20. Try again.")
            continue
        print("  Couldn't parse that. Enter a number, 'auto', or 'auto N M'.")


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="needle_tissue_classifier",
        description="Single-method unsupervised vibroacoustic tissue-layer "
                    "segmentation. All feature extraction is delegated to "
                    "needle_tissue_dsp.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python needle_tissue_classifier.py                              # full interactive\n"
            "  python needle_tissue_classifier.py rec.wav                      # asks for method + k\n"
            "  python needle_tissue_classifier.py rec.wav --method CWT-Enhanced --k 2\n"
            "  python needle_tissue_classifier.py rec.wav --method Cepstrum-Lifted --k 2\n"
            "  python needle_tissue_classifier.py rec.wav --method CWT-Enhanced --k-range 2 5\n"
            "  python needle_tissue_classifier.py --list-methods\n"
            "  python needle_tissue_classifier.py --list-cwt-groups\n"
            "  python needle_tissue_classifier.py rec.wav --method CWT-Enhanced --k 2 \\\n"
            "      --switch-logp -1.5\n"
            "  python needle_tissue_classifier.py rec.wav --method CWT-Enhanced --k 2 \\\n"
            "      --cwt-features energy,bands,phase     # only those 3 groups\n"
            "  python needle_tissue_classifier.py rec.wav --method CWT-Enhanced --k 2 \\\n"
            "      --cwt-features all,-multifractal      # all except multifractal\n"
        ),
    )
    parser.add_argument("file", nargs="?", default=None,
                        help="Input recording (.wav, .npy, .txt, .csv).")
    parser.add_argument("--method", "-m", default=None,
                        help="Feature method (case-insensitive, substring OK). "
                             "Default: prompts interactively.  Examples: "
                             "CWT-Enhanced, CWT-13feat, Cepstrum-Lifted.")
    parser.add_argument("--list-methods", action="store_true",
                        help="List available feature methods and exit.")

    parser.add_argument("--signal-col", default=None,
                        help="(CSV) name or index of signal column.")
    parser.add_argument("--time-col", default=None,
                        help="(CSV) name or index of time column "
                             "(or 'none' for sample-rate fallback).")

    parser.add_argument("--k", type=int, default=None,
                        help="Fix number of tissue clusters (skip k-sweep).")
    parser.add_argument("--k-range", nargs=2, type=int,
                        metavar=("KMIN", "KMAX"), default=None,
                        help="k-sweep range (default 2 5).")

    parser.add_argument("--windowing", choices=["fixed", "peak"], default="fixed",
                        help="fixed grid (default) or envelope-peak-anchored.")
    parser.add_argument("--no-filter", action="store_true",
                        help="Skip the HPF + DWT preprocessing chain.")
    parser.add_argument("--periodic-denoise", action="store_true",
                        help="Enable paper [11] periodic noise subtraction.")

    parser.add_argument("--switch-logp", type=float, default=None,
                        help="Viterbi log-probability for state changes "
                             "(default -3.0). Lower (e.g. -6) ⇒ stickier "
                             "states; higher (e.g. -1) ⇒ more transitions.")

    parser.add_argument("--cwt-features", default=None,
                        help="Feature groups for CWT-Enhanced.  Comma-separated. "
                             "Examples: 'energy,bands,phase' (only those 3), "
                             "'all,-multifractal' (all except multifractal), "
                             "'default' (all 8 groups, 35 features). "
                             "Use --list-cwt-groups to see options.")
    parser.add_argument("--list-cwt-groups", action="store_true",
                        help="List CWT-Enhanced feature groups and the "
                             "specific features each contains.")

    parser.add_argument("--output-dir", default=None,
                        help="Override output root (default: <script>/classifier/).")
    args = parser.parse_args()

    # ── --list-methods short-circuit ─────────────────────────────────────
    if args.list_methods:
        registry = _get_method_registry()
        print("\nAvailable feature methods (use with --method):\n")
        for name, info in registry.items():
            avail = "" if (not info.get("requires_pywt") or dsp.HAS_PYWT) else "  [needs pywt]"
            print(f"  {name:<20} {info['description']}{avail}")
        print("\nMatching is case-insensitive and substring-based, e.g. "
              "--method cwt-enh works.\n")
        return

    # ── --list-cwt-groups short-circuit ─────────────────────────────────
    if args.list_cwt_groups:
        print("\nCWT-Enhanced feature groups (toggle with --cwt-features):\n")
        total = 0
        for g in dsp.CWT_GROUP_ORDER:
            feats = dsp.CWT_FEATURE_GROUPS[g]
            total += len(feats)
            print(f"  {g:<14} ({len(feats):>2} features)")
            for f in feats:
                print(f"      · {f}")
        print(f"\n  Total when all groups enabled: {total} features\n")
        print("Examples:")
        print("  --cwt-features default                # all 8 groups (default)")
        print("  --cwt-features energy,bands,phase     # only these 3 groups")
        print("  --cwt-features all,-multifractal      # all except multifractal\n")
        return

    # ── Apply CFG overrides from CLI ─────────────────────────────────────
    if args.periodic_denoise:
        CFG["APPLY_PERIODIC_DENOISE"] = True
    if args.switch_logp is not None:
        CFG["VITERBI_SWITCH_LOGP"] = float(args.switch_logp)
    if args.cwt_features is not None:
        # Validate eagerly so the user gets a clean error before pipeline starts.
        try:
            dsp.resolve_cwt_groups(args.cwt_features)
        except ValueError as e:
            print(f"[FATAL] Bad --cwt-features: {e}")
            sys.exit(1)
        CFG["CWT_ENHANCED_GROUPS"] = args.cwt_features

    # ── Resolve file ─────────────────────────────────────────────────────
    file_path = Path(args.file) if args.file else _interactive_path()
    if not file_path.exists():
        print(f"[FATAL] File not found: {file_path}")
        sys.exit(1)

    # ── Resolve method ───────────────────────────────────────────────────
    registry = _get_method_registry()
    if args.method:
        resolved = _resolve_method_name(args.method, registry)
        if resolved is None:
            print(f"[FATAL] Couldn't resolve --method {args.method!r}. "
                  f"Try --list-methods to see options.")
            sys.exit(1)
        method = resolved
    else:
        method = _interactive_method_prompt()

    # ── Resolve CWT feature groups (only if method is CWT-Enhanced) ──────
    if method == "CWT-Enhanced" and args.cwt_features is None \
            and CFG.get("CWT_ENHANCED_GROUPS") is None:
        # No CLI override and no in-script default → ask the user.
        chosen_spec = _interactive_cwt_groups_prompt()
        if chosen_spec is not None:
            CFG["CWT_ENHANCED_GROUPS"] = chosen_spec

    # ── Resolve k ────────────────────────────────────────────────────────
    k_fixed = args.k
    k_range = tuple(args.k_range) if args.k_range else None
    if k_fixed is None and k_range is None:
        k_fixed, k_range = _interactive_k_prompt()

    out_root = Path(args.output_dir) if args.output_dir else None

    try:
        run_classifier(
            file_path,
            method=method,
            csv_signal_col=args.signal_col,
            csv_time_col=args.time_col,
            k_range=k_range,
            k_fixed=k_fixed,
            apply_filter=not args.no_filter,
            windowing=args.windowing,
            output_root=out_root,
        )
    except KeyboardInterrupt:
        print("\n[!] Interrupted by user.")
        sys.exit(130)
    except Exception as e:
        print(f"\n[FATAL] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
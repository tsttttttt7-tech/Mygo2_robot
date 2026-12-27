"""Record and Save.

`save_all()` writes one recording into a folder and needs no GUI, so it can be
called from a script as well. `SavePanel` is the row of buttons in the window.

Files written:
    signal.wav, signal.npy        the signal (WAV: play it, or replay it in the app)
    signal_clean.wav, .npy        the same after the denoiser chosen in the window
                                  (unless it is OFF). The pictures show this one
    tissues.csv                   start, end, duration and tissue of every stretch
    labels.csv                    the labels of a person ("desired"), if there are any
    marks.csv                     times of the BOOT-button presses, if there are any
    raw_adc.npy                   the untouched numbers from the needle board, at
                                  USB_SAMPLE_RATE (only for live recordings)
    timeline.png                  what you saw: labels, signal in tissue colors, wavelet

The tissues are those of the method that is chosen in the window when you press Save.
    scalogram.png, scalogram.csv  Morse-wavelet picture and its raw power
    fft.png, fft.csv              average spectrum
"""
import csv
import datetime as _dt
import os
import wave

import numpy as np
from PyQt6.QtCore import QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QMessageBox,
                             QProgressDialog, QPushButton, QWidget)

import style
from config import (SAMPLE_RATE, WAVELET_BETA, WAVELET_CMAP, WAVELET_DB_FLOOR,
                    WAVELET_GAMMA)
from denoise import denoise_recording
from label_score import compare
from labels import write_labels
from tissue_panel import METHOD_TEXT
from wavelet_math import StreamingMorseCWT


def _figure(width, height, **kw):
    """A matplotlib figure that is safe to use outside the GUI thread."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width, height), **kw)
    FigureCanvasAgg(fig)
    return fig


def _write_wav(path, sig, rate):
    pcm16 = (np.clip(sig, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm16.tobytes())


def _write_fft(sig, rate, folder):
    """Average magnitude spectrum over the whole recording."""
    nfft = 4096
    if sig.size >= nfft:
        win = np.hanning(nfft)
        frames = np.lib.stride_tricks.sliding_window_view(sig, nfft)[::nfft // 2]
        mags = np.mean([np.abs(np.fft.rfft(f * win)) for f in frames], axis=0)
    else:
        mags = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
    freqs = np.linspace(0, rate / 2, mags.size)
    np.savetxt(os.path.join(folder, "fft.csv"), np.column_stack([freqs, mags]),
               delimiter=",", header="freq_hz,magnitude", comments="", fmt="%.6g")
    fig = _figure(11, 4)
    ax = fig.add_subplot()
    ax.semilogx(freqs[1:], mags[1:], color="C0", lw=1)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title("Average FFT magnitude spectrum")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "fft.png"), dpi=140)


def _wavelet(sig, rate):
    """(frequencies ascending, times, power[freq, time]) of a recording - the
    same columns the live picture is made of."""
    cwt = StreamingMorseCWT(fs=rate)
    x = sig - sig.mean()

    def read(a, b):                       # zeros outside the recording
        out = np.zeros(b - a, dtype=np.float32)
        lo, hi = max(a, 0), min(b, x.size)
        if hi > lo:
            out[lo - a:hi - a] = x[lo:hi]
        return out

    n = max(1, x.size // cwt.hop)
    power = cwt.columns(read, 0, n).T[::-1]
    times = (np.arange(n) + 0.5) * cwt.hop / rate
    return cwt.frequencies[::-1], times, power


def _draw_scalogram(ax, freqs, times, power, max_columns=2400):
    """One dB picture, 0 dB = loudest point, log frequency axis."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    db = 10.0 * np.log10(np.maximum(power / (float(power.max()) or 1.0), 1e-12))
    step = int(np.ceil(db.shape[1] / max_columns))
    mesh = ax.pcolormesh(times[::step], freqs,
                         np.maximum(db[:, ::step], -WAVELET_DB_FLOOR),
                         shading="gouraud" if db.shape[1] // step > 1 else "nearest",
                         cmap=WAVELET_CMAP, vmin=-WAVELET_DB_FLOOR, vmax=0.0,
                         rasterized=True)
    ax.set_yscale("log")
    ticks = [m * 10 ** d for d in range(1, 5) for m in (1, 2, 5)]
    ax.yaxis.set_major_locator(FixedLocator(
        [f for f in ticks if freqs[0] <= f <= freqs[-1]]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    return mesh


def _write_scalogram(wavelet, folder, max_columns=2000):
    freqs, times, power = wavelet
    # CSV: average neighbouring columns if there are too many to handle
    step = int(np.ceil(power.shape[1] / max_columns))
    n = power.shape[1] // step
    small = power[:, :n * step].reshape(len(freqs), n, step).mean(axis=2)
    t = times[:n * step].reshape(n, step).mean(axis=1)
    np.savetxt(os.path.join(folder, "scalogram.csv"),
               np.column_stack([freqs, small]), delimiter=",", comments="",
               fmt="%.6g",
               header="freq_hz\\time_s," + ",".join(f"{v:.4f}" for v in t))
    fig = _figure(13, 6.5)
    ax = fig.add_subplot()
    mesh = _draw_scalogram(ax, freqs, times, power)
    ax.set_title("Morse wavelet scalogram "
                 f"(gamma={WAVELET_GAMMA:g}, beta={WAVELET_BETA:g})")
    fig.colorbar(mesh, ax=ax, label="Power (dB, 0 = loudest)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "scalogram.png"), dpi=150)


def _write_tissues(segments, rate, folder, names=None):
    """names: {number: name} of tissues that VACT was taught."""
    with open(os.path.join(folder, "tissues.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["start_s", "end_s", "duration_s", "tissue"])
        for label, a, b in segments:
            out.writerow([f"{a / rate:.3f}", f"{b / rate:.3f}",
                          f"{(b - a) / rate:.3f}",
                          "quiet" if label == 0 else (names or {}).get(label, label)])


def _write_marks(marks, rate, folder):
    with open(os.path.join(folder, "marks.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["time_s"])
        out.writerows([f"{m / rate:.3f}"] for m in marks)


def _write_timeline(sig, segments, marks, wavelet, rate, folder, method="", desired=()):
    """The picture from the screen: signal in tissue colors above the wavelet, and above
    that the labels of a person, if there are any."""
    freqs, times, power = wavelet
    seconds = sig.size / rate
    fig = _figure(min(30.0, max(12.0, seconds * 0.6)), 7.4 if desired else 7.0,
                  facecolor=style.SURFACE)
    *strip, top, bottom = fig.subplots(
        3 if desired else 2, 1, sharex=True,
        gridspec_kw={"height_ratios": [0.26, 2, 3] if desired else [2, 3]})
    score = agreement(segments, desired, rate) if desired else None
    for ax in strip:
        _draw_labels(ax, desired, score.wrong if score else (), rate, seconds)
    hop = max(1, sig.size // 6000)                    # min/max per drawn column
    n = sig.size // hop
    x = sig[:n * hop].reshape(n, hop)
    t = (np.arange(n) + 0.5) * hop / rate
    low, high = x.min(axis=1), x.max(axis=1)
    labels = np.zeros(n, dtype=int)
    for label, a, b in segments:
        labels[(t * rate >= a) & (t * rate < b)] = label
    for label in np.unique(labels):
        i = labels == label
        top.vlines(t[i], low[i], high[i], color=style.tissue_color(label), lw=0.6)
    peak = 1.25 * max(float(np.abs(x).max()), 1e-3)
    top.set_ylim(-peak, peak)
    for label, a, b in segments:
        if label <= 0:
            continue
        top.axvspan(a / rate, b / rate, color=style.tissue_color(label),
                    alpha=0.2, lw=0)
        top.text((a + b) / 2 / rate, 0.86 * peak, str(label), color=style.FG,
                 ha="center", va="center", fontsize=9, fontweight="bold",
                 bbox={"boxstyle": "round,pad=0.25", "fc": style.BG,
                       "ec": style.tissue_color(label)})
        for edge in (a, b):
            bottom.axvline(edge / rate, color="white", alpha=0.5, lw=0.7, ls="--")
    _draw_scalogram(bottom, freqs, times, power)
    for m in marks:
        for ax in (top, bottom):
            ax.axvline(m / rate, color="white", lw=1.6)
    bottom.set_xlim(0, seconds)
    top.set_ylabel("Amplitude")
    (strip or [top])[0].set_title(
        ("Your labels (red = wrong), signal colored by tissue, and its wavelet" if desired
         else "Signal colored by tissue (gray = quiet), and its wavelet")
        + (f"      Method: {method}" if method else ""), color=style.FG)
    for ax in (*strip, top, bottom):
        ax.set_facecolor(style.SURFACE2)
        ax.tick_params(colors=style.FG_DIM)
        ax.xaxis.label.set_color(style.FG_DIM)
        ax.yaxis.label.set_color(style.FG_DIM)
        for spine in ax.spines.values():
            spine.set_color(style.LINE)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "timeline.png"), dpi=130,
                facecolor=style.SURFACE)


def _draw_labels(ax, labels, wrong, rate, seconds):
    for tissue, a, b in labels:
        ax.axvspan(a / rate, b / rate, 0.28, 1.0, color=style.tissue_color(tissue), lw=0)
        if (b - a) / rate > 0.02 * seconds:
            ax.text((a + b) / 2 / rate, 0.62, f"T{tissue}", color="white", ha="center",
                    va="center", fontsize=10, fontweight="bold")
    for a, b in wrong:
        ax.axvspan(a, b, 0.0, 0.2, color=style.WRONG_COLOR, lw=0)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.62], ["Desired"])
    ax.tick_params(length=0, labelbottom=False)


def agreement(segments, labels, rate=SAMPLE_RATE):
    """How well do the tissues of a method agree with the labels? A Score, or None."""
    times = np.arange(0.005, max((b for _, _, b in labels), default=0) / rate, 0.01)
    numbers = np.zeros(times.size, int)
    for tissue, a, b in segments:
        numbers[(times * rate >= a) & (times * rate < b)] = max(tissue, 0)
    return compare([(k, a / rate, b / rate) for k, a, b in labels], numbers, times)


def _denoise(sig, segments, method, rate):
    """The recording after a denoiser, which learns the static from all
    stretches that were quiet."""
    quiet = [(a, b) for label, a, b in segments if label == 0]

    def quiet_at(samples):
        samples = np.asarray(samples)
        inside = np.zeros(samples.shape, dtype=bool)
        for a, b in quiet:
            inside |= (samples >= a) & (samples < b)
        return inside

    return denoise_recording(sig, quiet_at, method, rate)


def save_all(sig, folder, segments=(), rate=SAMPLE_RATE, marks=(), raw=None,
             denoise="off", method="", labels=(), names=None):
    """Write everything into `folder`; returns a message for the user.
    segments: (label, first sample, last sample + 1), counted from the start of
    the recording. marks: sample numbers, counted the same way. denoise: with
    another method than "off", the pictures show the denoised signal, and it is
    saved, too. method: name of the method that found the tissues, for the picture.
    labels: what a person says, in the same form as segments. names: {number: name} of
    the tissues that VACT was taught."""
    sig = np.asarray(sig, dtype=np.float32)
    if sig.size == 0:
        return "No samples recorded."
    os.makedirs(folder, exist_ok=True)
    _write_wav(os.path.join(folder, "signal.wav"), sig, rate)
    np.save(os.path.join(folder, "signal.npy"), sig)
    if raw is not None:
        np.save(os.path.join(folder, "raw_adc.npy"), raw)
    _write_tissues(segments, rate, folder, names)
    if len(marks):
        _write_marks(marks, rate, folder)
    if len(labels):
        write_labels(os.path.join(folder, "labels.csv"), labels, rate)
    if denoise != "off":
        sig = _denoise(sig, segments, denoise, rate)
        _write_wav(os.path.join(folder, "signal_clean.wav"), sig, rate)
        np.save(os.path.join(folder, "signal_clean.npy"), sig)
    _write_fft(sig, rate, folder)
    wavelet = _wavelet(sig, rate)
    _write_scalogram(wavelet, folder)
    _write_timeline(sig, segments, marks, wavelet, rate, folder, method, labels)
    found = len({label for label, _, _ in segments if label > 0})
    yours, score = "", agreement(segments, labels, rate) if len(labels) else None
    if len(labels):
        yours = "\nYour labels: " + ", ".join(f"T{k}" for k, _, _ in labels)
    if score is not None:
        yours += (f"\n{method.strip('0123456789 ') or 'The method'} agrees with "
                  f"{100 * score.right:.0f} % of the labeled time")
    return (f"Saved {sig.size / rate:.1f} s with {found} "
            f"tissue{'' if found == 1 else 's'}:\n"
            f"signal, tissues, timeline, scalogram, fft{yours}\n→ {folder}")


class _SaveThread(QThread):
    """Runs save_all() outside the GUI thread, so the window stays alive."""
    saved = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, *args):
        super().__init__()
        self._args = args

    def run(self):
        try:
            self.saved.emit(save_all(*self._args))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class SavePanel(QWidget):
    recording_changed = pyqtSignal(bool)

    def __init__(self, store, tissue, denoiser, labels):
        super().__init__()
        self._store, self._tissue, self._denoiser = store, tissue, denoiser
        self._labels = labels                        # LiveLabels
        self._segments, self._marks = {}, []         # segments of every method
        self._desired = []                           # labels in the recording
        self._record = QPushButton("● Record")
        self._record.setCheckable(True)
        self._record.toggled.connect(self._on_record)
        self._save = QPushButton("Save to folder…")
        self._save.clicked.connect(self._on_save)
        self._status = QLabel()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        for w in (self._record, self._save, self._status):
            row.addWidget(w)
        row.addStretch()
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()
        self._refresh()

    def stop(self):
        """End the recording, if one is running."""
        self._record.setChecked(False)

    def _on_record(self, on):
        if on:
            self._store.start_recording()
        else:
            self._store.stop_recording()
            a = self._store.rec_start
            b = a + self._store.recorded_samples
            self._segments = {
                method: [(label, lo - a, hi - a) for label, lo, hi
                         in self._tissue.segments(a, b, method)]
                for method in METHOD_TEXT}
            self._marks = [m - a for m in self._store.marks(a, b)]
            self._desired = [(k, lo - a, hi - a) for k, lo, hi
                             in self._labels.parts(a, b)]
        self._record.setText("■ Stop" if on else "● Record")
        self.recording_changed.emit(on)

    def _refresh(self):
        seconds = self._store.recorded_samples / self._store.rate
        self._status.setText(("REC  " if self._store.recording else "")
                             + f"{seconds:.1f} s recorded")

    def _on_save(self):
        self._record.setChecked(False)              # stop first
        sig = self._store.get_recording()
        if sig.size == 0:
            QMessageBox.information(self, "Nothing to save",
                                    "Record something first (● Record).")
            return
        parent = QFileDialog.getExistingDirectory(self, "Choose a save folder")
        if parent:
            name = f"va_{_dt.datetime.now():%Y%m%d_%H%M%S}"
            self.save_to(os.path.join(parent, name), sig)

    def _names(self, method):
        numbers = {label for label, _, _ in self._segments.get(method, [])}
        return {n: self._tissue.name(n, method) for n in numbers
                if self._tissue.name(n, method)}

    def save_to(self, folder, sig):
        for b in (self._save, self._record):
            b.setEnabled(False)
        busy = QProgressDialog("Saving…", None, 0, 0, self)
        busy.setWindowModality(Qt.WindowModality.WindowModal)
        busy.setMinimumDuration(0)
        busy.show()
        method = self._tissue.method
        thread = _SaveThread(sig, folder, self._segments.get(method, []),
                             self._store.rate, self._marks,
                             self._store.get_raw_recording(), self._denoiser.method,
                             METHOD_TEXT[method], self._desired, self._names(method))

        def finish(show, title, text):
            busy.close()
            for b in (self._save, self._record):
                b.setEnabled(True)
            show(self, title, text)

        thread.saved.connect(
            lambda text: finish(QMessageBox.information, "Saved", text))
        thread.failed.connect(
            lambda text: finish(QMessageBox.critical, "Save failed", text))
        self._thread = thread                       # keep it alive until done
        thread.start()

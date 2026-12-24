"""Draws docs/pipeline.png and .pdf: the way of the signal from the piezo to the saved files.
    python docs/make_pipeline.py"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as c

INK, INK2, LINE = "#191919", "#5c5c5c", "#7a7a7a"
PLAIN, EDGE, BLUE, BLUE_BG, BAND = "#ffffff", "#b8b8b8", "#257de0", "#eaf2fd", "#f5f5f5"
fig = plt.figure(figsize=(16, 11.6), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 116); ax.axis("off")

def rect(x, y, w, h, fc, ec, lw=1.0, r=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=z))

def box(x, y, w, h, title, text, main=False):
    rect(x, y, w, h, PLAIN, BLUE if main else EDGE, 1.5 if main else 1.1, z=3)
    n = text.count("\n") + 1
    top = y + h / 2 + (n * 2.15 + 0.4) / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=12, weight="bold", color=INK, zorder=4)
    ax.text(x + w / 2, top - 1.9, text, ha="center", va="top", fontsize=10, color=INK2, zorder=4, linespacing=1.3)

def arrow(*pts, color=LINE, ls="-"):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=1.6, ls=ls, zorder=2, solid_capstyle="round")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_width=.28,head_length=.55", color=color, lw=1.6, ls=ls, shrinkA=0, shrinkB=0))

def band(y, h, title, files):
    rect(3, y, 154, h, BAND, "none")
    ax.text(5.5, y + h - 2.4, title, fontsize=12, weight="bold", color=INK, va="center")
    ax.text(154.5, y + h - 2.4, files, fontsize=10, color=INK2, va="center", ha="right", family="monospace")

def row(y, h, x0, w, gap, items, main=False):
    for i, (t, s) in enumerate(items):
        x = x0 + i * (w + gap); box(x, y, w, h, t, s, main)
        if i: arrow((x - gap, y + h / 2), (x, y + h / 2), color=BLUE if main else LINE)

khz = lambda v: f"{v / 1000:g} kHz"
lo, hi = c.TISSUE_FREQ_LIMITS
ax.text(3, 112.2, "8hours VA: from the piezo to the result", fontsize=20, weight="bold", color=INK, va="center")

# 1 hardware
band(90, 18.5, "1  Needle and board", "needle_usb_v6.ino")
row(92, 11, 6, 33, 5.33, [
    ("Needle + piezo", "touching tissue makes\nthe needle vibrate"),
    ("Amplifier", "makes the small piezo\nvoltage bigger"),
    ("ESP32-S3 (GPIO1)", f"measures {c.USB_SAMPLE_RATE:,} times\nper second, 12 bit"),
    ("USB cable", "packets of 400 samples\n(5 ms each)")])

# 2 cleaning
band(67.5, 18.5, "2  Clean the signal", "usb_needle.py, hum_filter.py")
row(69.5, 11, 6, 26, 4.5, [
    ("Read packets", "find each packet,\nfill lost ones"),
    ("Millivolts", "with the board's own\ncalibration"),
    ("Lower the rate", f"low-pass filter, then\n{khz(c.USB_SAMPLE_RATE)} to {khz(c.SAMPLE_RATE)}"),
    ("Remove offset", f"everything below\n{c.USB_HIGHPASS_HZ:g} Hz"),
    ("Remove hum", f"{c.MAINS_HZ:g} Hz and its multiples\nup to {20 * c.MAINS_HZ:g} Hz")])
arrow((137.5, 92), (137.5, 88), (28, 88), (28, 80.5))

# 3 store
rect(6, 55.5, 148, 8, "#e9e9e9", EDGE, 1.1, z=3)
ax.text(80, 61, "3  Signal store", ha="center", va="center", fontsize=12, weight="bold", color=INK, zorder=4)
ax.text(80, 57.9, f"one shared copy of the last {c.STORE_SEC:g} s; every sample has a number, so sound, picture and tissue stay in step   (signal_store.py)", ha="center", va="center", fontsize=10, color=INK2, zorder=4)
arrow((141, 69.5), (141, 63.5))

# 4 analysis: sound | clustering | wavelet
rect(3, 20.5, 25, 31.5, BAND, "none"); rect(30.5, 20.5, 99, 31.5, BLUE_BG, "none"); rect(132, 20.5, 25, 31.5, BAND, "none")
ax.text(5, 49.4, "4a  Sound", fontsize=12, weight="bold", color=INK, va="center")
ax.text(33, 49.4, "4b  Which tissue?", fontsize=12, weight="bold", color=INK, va="center")
ax.text(127.5, 49.4, "tissue_features / _tracker / _groups.py", fontsize=10, color=INK2, va="center", ha="right", family="monospace")
ax.text(134, 49.4, "4c  Wavelet", fontsize=12, weight="bold", color=INK, va="center")
box(5, 28, 21, 15, "Live sound", "volume, small speed\ncorrection to stay\nin step")
box(134, 28, 21, 15, "Morse wavelet", f"{c.WAVELET_FREQ_LIMITS[0]:g} Hz to {khz(c.WAVELET_FREQ_LIMITS[1])},\none column every\n{c.WAVELET_COL_MS:g} ms")
W, X = 29, [33, 65.5, 98]
box(X[0], 35.5, W, 11.3, "Sound to numbers", f"every {c.TISSUE_FRAME_MS:g} ms: loudness of\n{c.TISSUE_BANDS} bands, {lo:g} Hz to {khz(hi)}", True)
box(X[1], 35.5, W, 11.3, "Quiet or contact?", "louder than the learned\nquiet, several times in a row", True)
box(X[2], 35.5, W, 11.3, "Which tissue?", "compare with known tissues:\nbest match, or a new one", True)
box(X[2], 22, W, 10, "New layer?", "sound changed clearly\ninside one insertion", True)
box(X[1], 22, W, 10, "Second look", "at every pause: regroup all,\nrepair early mistakes", True)
box(X[0], 22, W, 10, "Tissue labels", "0 = quiet, 1, 2, 3 ...\none every 10 ms", True)
B = dict(color=BLUE)
arrow((62, 41.1), (65.5, 41.1), **B); arrow((94.5, 41.1), (98, 41.1), **B)
arrow((112.5, 35.5), (112.5, 32), **B); arrow((98, 27), (94.5, 27), **B); arrow((65.5, 27), (62, 27), **B)
arrow((15.5, 55.5), (15.5, 43)); arrow((56, 55.5), (56, 46.8), **B); arrow((144.5, 55.5), (144.5, 43))

# 5 output
ax.text(5.5, 16.2, "5  Result", fontsize=12, weight="bold", color=INK, va="center")
box(5, 3, 21, 11, "Headphones", "you hear the needle")
box(33, 3, 49, 11, "Record + Save", "signal.wav, raw_adc.npy, tissues.csv, marks.csv,\npictures of timeline, wavelet and spectrum")
box(90, 3, 65, 11, "Window", f"signal in tissue colors, wavelet, tissue now and found so far\nredrawn {c.SCREEN_HZ} times per second, {c.VIEW_DELAY_MS:g} ms after it happened")
arrow((15.5, 28), (15.5, 14)); arrow((144.5, 28), (144.5, 14))
arrow((29.25, 55.5), (29.25, 17.5), (38, 17.5), (38, 14))                     # recorded signal -> Save
arrow((47.5, 17.5), (108, 17.5), (108, 14), **B); arrow((47.5, 22), (47.5, 14), **B)
for e in ("png", "pdf"):
    fig.savefig(HERE / f"pipeline.{e}", dpi=200, facecolor="white")

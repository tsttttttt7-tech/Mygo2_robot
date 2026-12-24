"""Draws pipeline.png and pipeline.pdf: the way of the signal in needle_tissue_classifier.py (default settings).
    python make_pipeline_offline.py"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import needle_tissue_classifier as C
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

c, dsp = C.CFG, C.dsp
groups = dsp.resolve_cwt_groups(c["CWT_ENHANCED_GROUPS"]); n_feat = dsp.cwt_feature_dim(groups)
others = len(C._get_method_registry()) - 1
win, hop = c["WINDOW_SEC"] * 1000, c["HOP_SEC"] * 1000
k0, k1 = c["K_RANGE"]
onoff = lambda v: "on" if v else "off"

INK, INK2, LINE = "#191919", "#5c5c5c", "#7a7a7a"
PLAIN, EDGE, BLUE, BLUE_BG, BAND = "#ffffff", "#b8b8b8", "#257de0", "#eaf2fd", "#f5f5f5"
fig = plt.figure(figsize=(16, 12.2), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 122); ax.axis("off")

def rect(x, y, w, h, fc, ec, lw=1.0, r=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=z))

def box(x, y, w, h, title, text, main=False):
    rect(x, y, w, h, PLAIN, BLUE if main else EDGE, 1.5 if main else 1.1, z=3)
    top = y + h / 2 + ((text.count("\n") + 1) * 2.15 + 0.4) / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=12, weight="bold", color=INK, zorder=4)
    ax.text(x + w / 2, top - 1.9, text, ha="center", va="top", fontsize=10, color=INK2, zorder=4, linespacing=1.3)

def arrow(*pts, color=LINE):
    if len(pts) > 2: ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=1.6, zorder=2)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_width=.28,head_length=.55", color=color, lw=1.6, shrinkA=0, shrinkB=0))

def band(x, y, w, h, title, note="", fc=BAND):
    rect(x, y, w, h, fc, "none")
    ax.text(x + 2.5, y + h - 2.5, title, fontsize=12, weight="bold", color=INK, va="center")
    ax.text(x + w - 2.5, y + h - 2.5, note, fontsize=10, color=INK2, va="center", ha="right")

def row(y, h, x0, w, gap, items):
    for i, (t, s) in enumerate(items):
        x = x0 + i * (w + gap); box(x, y, w, h, t, s)
        if i: arrow((x - gap, y + h / 2), (x, y + h / 2))

ax.text(3, 118.2, "needle_tissue_classifier.py (offline): from the piezo to the result", fontsize=20, weight="bold", color=INK, va="center")

band(3, 96, 154, 18.5, "1  Record first, analyse later")
row(98, 11, 6, 33, 5.33, [
    ("Needle + piezo", "touching tissue makes\nthe needle vibrate"),
    ("Amplifier + board", "make the voltage bigger\nand measure it"),
    ("Recording", "a finished file:\n.wav, .npy, .txt or .csv"),
    ("Load the file", "read the sound and\nits sample rate")])

band(3, 73.5, 154, 18.5, "2  Clean and cut")
row(75.5, 11, 6, 45, 6.5, [
    ("High-pass filter", "removes everything below 75 Hz:\noffset and slow hand movement"),
    ("Extra cleaning (optional)", f"wavelet denoise: {onoff(c['APPLY_DWT_DENOISE'])}\nperiodic noise: {onoff(c['APPLY_PERIODIC_DENOISE'])}"),
    ("Cut into windows", f"{win:g} ms long,\na new one every {hop:g} ms")])
arrow((137.5, 98), (137.5, 94), (45, 94), (45, 86.5))

band(3, 51, 154, 18.5, "3  Sound to numbers", f"default method CWT-Enhanced; {others} other methods to choose from")
row(53, 11, 6, 45, 6.5, [
    ("Wavelet picture", f"one for the whole recording: {c['CWT_ENHANCED_N_SCALES']} frequencies,\n{c['CWT_ENHANCED_F_MIN']:g} Hz to almost half the sample rate"),
    (f"{n_feat} numbers per window", f"{len(groups)} groups: energy, bands, ridge, entropy,\nvolatility, dynamics, multifractal, phase"),
    ("Contact? *", f"{c['CONTACT_MARGIN_DB']:g} dB louder than the quiet parts;\nthe other windows become \"No contact\"")])
assert groups == "energy bands ridge entropy volatility dynamics multifractal phase".split()
arrow((131.5, 75.5), (131.5, 71.5), (45, 71.5), (45, 64))

band(3, 20.5, 113, 26.5, "4a  Which tissue?", "all windows are compared at once", BLUE_BG)
band(120, 20.5, 37, 26.5, "4b  Second opinion")
W, X = 32, [6, 43.5, 81]; B = dict(color=BLUE)
box(X[0], 33, W, 9, "Same scale", "so that every number\ncounts equally", True)
box(X[1], 33, W, 9, "Group the windows", f"KMeans, GMM, Agglomerative,\neach with {k0} to {k1} tissues", True)
box(X[2], 33, W, 9, "Keep the best grouping", "clearest separation\n(silhouette score)", True)
box(X[2], 22, W, 9, "Smooth (HMM)", "a single odd window does\nnot change the tissue", True)
box(X[1], 22, W, 9, "Join short pieces *", f"under {c['MIN_SEG_SEC']:g} s: goes to the\nlonger neighbour", True)
box(X[0], 22, W, 9, "Tissue labels", "Tissue_1, Tissue_2 ...\nor No_contact", True)
for a, b in ((0, 1), (1, 2)):
    arrow((X[a] + W, 37.5), (X[b], 37.5), **B); arrow((X[b], 26.5), (X[a] + W, 26.5), **B)
arrow((97, 33), (97, 31), **B)
box(122, 26, 33, 12, "Change points (CUSUM)", "when do the numbers jump?\nfound without the tissue labels")
ax.plot([131.5, 131.5], [53, 49], color=LINE, lw=1.6, zorder=2); ax.plot([33, 147.5], [49, 49], color=LINE, lw=1.6, zorder=2)
arrow((33, 49), (33, 42), **B); arrow((147.5, 49), (147.5, 38))

ax.text(5.5, 16.6, "5  Result", fontsize=12, weight="bold", color=INK, va="center")
box(5, 3, 72, 11, "Pictures", "timeline.png: the signal in tissue colors, with the changes\nchangepoints.png, pca_projection.png: how well the tissues separate")
box(83, 3, 72, 11, "Tables", "segmentation.csv: the tissue of every window\nmaster_report.json: settings, scores and times of the changes")
ax.plot([138.5, 138.5, 34], [26, 17.5, 17.5], color=LINE, lw=1.6, zorder=2); ax.plot([34, 34], [22, 17.5], color=BLUE, lw=1.6, zorder=2)
arrow((34, 17.5), (34, 14)); arrow((112, 17.5), (112, 14))
ax.text(157, 118.2, "* added when the code was fixed", fontsize=10, color=INK2, va="center", ha="right")
for e in ("png", "pdf"): fig.savefig(HERE / f"pipeline.{e}", dpi=200, facecolor="white")

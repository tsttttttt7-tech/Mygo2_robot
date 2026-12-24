"""Draws docs/needle_live_pipeline.png and .pdf: the way of the signal in needle_live.py.
    python docs/make_pipeline_live.py"""
import inspect, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import needle_live as L

FS = 80000                                                  # what needle_usb_v6.ino sends
default = lambda f, k: inspect.signature(f).parameters[k].default
fe = L.Features(FS); f_hz = [e * FS / fe.n for e in (fe.edges[0], fe.edges[-1])]
hop = L.HOP * 1000
noise_s = default(L.Gate.__init__, "learn") * L.HOP
shape_ms = default(L.Shape.__init__, "W") * hop
new_s = default(L.Auto.__init__, "hold") * L.HOP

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

ax.text(3, 118.2, "needle_live.py: from the piezo to the name of the material", fontsize=20, weight="bold", color=INK, va="center")

band(3, 96, 154, 18.5, "1  Needle and board", "needle_usb_v6.ino")
row(98, 11, 6, 33, 5.33, [
    ("Needle + piezo", "scratching makes\nthe needle vibrate"),
    ("Amplifier", "makes the small piezo\nvoltage bigger"),
    ("ESP32-S3 (GPIO1)", f"measures {FS:,} times\nper second, 12 bit"),
    ("USB cable", "packets of 400 samples\n(5 ms each)")])

band(3, 73.5, 154, 18.5, "2  Sound to numbers")
row(75.5, 11, 6, 33, 5.33, [
    ("Read packets", "find each packet,\ncount lost ones"),
    ("Remove offset", "subtract the slow average,\nscale to -1 ... +1"),
    ("Spectrum", f"every {hop:g} ms: FFT of the last\n{fe.n} samples ({1000 * fe.n / FS:.0f} ms)"),
    ("Frequency bands", f"power in {fe.nb} bands,\n{f_hz[0]:.0f} Hz to {f_hz[1] / 1000:.0f} kHz")])
arrow((137.5, 98), (137.5, 94), (32, 94), (32, 86.5))

band(3, 51, 154, 18.5, "3  Is the needle touching?")
row(53, 11, 6, 45, 6.5, [
    ("Measure the noise", f"first {noise_s:g} s, needle still in the air;\nthen it follows slow changes"),
    ("Contact?", "louder than the noise in its best bands;\nif not, the screen says NO CONTACT"),
    ("Shape of the spectrum", f"last {shape_ms:g} ms, noise removed, loudness\nremoved: pressing harder matters little")])
arrow((137.5, 75.5), (137.5, 71.5), (45, 71.5), (45, 64))

# 4  one of three ways
band(3, 20.5, 36, 26.5, "4a  Teaching", "after key 1 to 8")
band(43, 20.5, 68, 26.5, "4b  Recognise", "something was taught", BLUE_BG)
band(115, 20.5, 42, 26.5, "4c  Auto", "nothing was taught")
box(5, 33, 32, 9, "Collect examples", f"{L.TEACH_SEC:g} s of real contact")
box(5, 22, 32, 9, "Learn and save", "average and spread of each\nmaterial, needle_tissues.npz")
B = dict(color=BLUE)
box(46, 33, 29, 9, "Compare", "how well does the shape fit\neach taught material?", True)
box(80, 33, 29, 9, "Add up the evidence", f"change the name only when\nmore than {100 * L.STEADY:g}% sure", True)
box(80, 22, 29, 9, "Unlike all of them?", "too far from everything\ntaught: UNKNOWN", True)
box(46, 22, 29, 9, "Answer", "PAPER, LEATHER ...\nor UNKNOWN", True)
box(117, 33, 38, 9, "Compare", "with the tissues found so far;\nthe first contact is TISSUE 1")
box(117, 22, 38, 9, "New tissue?", f"unlike all of them for {new_s:g} s: a new one;\ntwo that sound the same are joined")
arrow((21, 33), (21, 31)); arrow((136, 33), (136, 31))
arrow((37, 26.5), (41, 26.5), (41, 37.5), (46, 37.5), **B)
arrow((75, 37.5), (80, 37.5), **B); arrow((94.5, 33), (94.5, 31), **B); arrow((80, 26.5), (75, 26.5), **B)
# the shape goes to one of the three
Y = 49
ax.plot([131.5, 131.5], [53, Y], color=LINE, lw=1.6, zorder=2)
ax.plot([24, 136], [Y, Y], color=LINE, lw=1.6, zorder=2)
arrow((24, Y), (24, 42)); arrow((136, Y), (136, 42)); arrow((70, Y), (70, 42), **B)

# 5 result
ax.text(5.5, 16.6, "5  Result", fontsize=12, weight="bold", color=INK, va="center")
box(5, 3, 70, 11, "Window", "big tile with the name, how sure it is, last " f"{L.SHOW_SEC:g} seconds, whole session,\nteaching buttons, and warnings such as WEAK SIGNAL")
box(85, 3, 70, 11, "Saved in recordings/", "live_....wav (the sound from step 2), ..._segments.csv, ..._classes.png\nonly with the board, not in a replay or the demo")
ax.plot([136, 136, 60.5], [22, 17.5, 17.5], color=LINE, lw=1.6, zorder=2)       # Auto and Recognise give the same kind of answer:
ax.plot([60.5, 60.5], [22, 17.5], color=BLUE, lw=1.6, zorder=2)                 # both go to the window and to the files
arrow((60.5, 17.5), (60.5, 14)); arrow((100, 17.5), (100, 14))
for e in ("png", "pdf"): fig.savefig(HERE / f"needle_live_pipeline.{e}", dpi=200, facecolor="white")
print(fe.nb, "bands", f_hz, fe.n)

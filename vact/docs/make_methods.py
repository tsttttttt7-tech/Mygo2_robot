"""Draws docs/methods.png and .pdf: what every part of VACT does, with one made-up example.
    python docs/make_methods.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
INK, INK2, LINE, EDGE = "#191919", "#5c5c5c", "#8a8a8a", "#d4d4d4"
APPLE, SPONGE = "#257de0", "#f47230"
rng = np.random.default_rng(4)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
W, H = 18.0, 12.45
fig = plt.figure(figsize=(W, H), facecolor="white")
page = fig.add_axes([0, 0, 1, 1])
page.set(xlim=(0, W), ylim=(0, H))
page.axis("off")


def crackle(n):
    """uneven: many small bursts"""
    x = 0.10 * rng.standard_normal(n)
    for at in range(10, n - 30, 46):
        at += rng.integers(-9, 10)
        k = np.arange(max(at, 0), min(at + 40, n))
        x[k] += rng.uniform(0.6, 1.0) * np.exp(-(k - k[0]) / 7) * rng.choice([-1, 1], k.size)
    return x


def smooth(n):
    """even: the same all the time"""
    return 0.27 * np.clip(rng.standard_normal(n), -1.8, 1.8)


def card(i, title, line):
    """-> left and bottom corner of the free space (5.2 x 2.9 inches)"""
    x, y = 0.45 + (i % 3) * 5.8, 6.35 - (i // 3) * 5.6
    page.add_patch(FancyBboxPatch((x + .1, y + .1), 5.3, 5.0, boxstyle="round,pad=0.1",
                                  fc="white", ec=EDGE, lw=1.3))
    page.add_patch(plt.Circle((x + .47, y + 4.72), .25, fc=INK, ec="none"))
    page.text(x + .47, y + 4.71, str(i + 1), color="white", weight="bold", fontsize=14,
              ha="center", va="center")
    page.text(x + .88, y + 4.72, title, fontsize=15, weight="bold", color=INK, va="center")
    page.text(x + .25, y + 4.28, line, fontsize=12, color=INK2, va="top", linespacing=1.35)
    return x + .25, y + .2


def plot(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.axis("off")
    return a


def label(x, y, text, **more):
    page.text(x, y, text, **{**dict(fontsize=12, color=INK, ha="center", va="center"), **more})


def arrow(a, b, color=INK2):
    page.annotate("", xy=b, xytext=a, arrowprops=dict(
        arrowstyle="-|>,head_width=.25,head_length=.5", color=color, lw=1.6, shrinkA=0,
        shrinkB=0))


def tag(x, y, text, color, w=1.2, h=.42):
    """a box with the color of a tissue"""
    page.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=color, ec="none"))
    label(x, y, text, color="white" if color == APPLE else INK, weight="bold")


page.text(.45, 11.98, "What each part of VACT does", fontsize=23, weight="bold", va="center")
page.text(17.45, 11.98, "Example: the needle goes through an apple, then a sponge", fontsize=13,
          color=INK2, va="center", ha="right")

# 1 texture
x, y = card(0, "Haralick texture", "Describes the sound: how is it built up?")
for k, (sound, color, name, word, level) in enumerate((
        (crackle, APPLE, "apple", "crackling", .85), (smooth, SPONGE, "sponge", "smooth", .15))):
    yy = y + 1.75 - k * 1.65
    a = plot(x, yy, 2.9, 1.25)
    a.plot(sound(420), color=color, lw=1)
    a.set(ylim=(-1.1, 1.1), xlim=(0, 420))
    arrow((x + 3.0, yy + .62), (x + 3.4, yy + .62))
    label(x + 4.25, yy + .92, word, fontsize=14, weight="bold")
    label(x + 4.25, yy + .62, f"({name})", color=INK2)
    page.add_patch(Rectangle((x + 3.6, yy + .22), 1.3, .15, fc="#ececec"))
    page.add_patch(Rectangle((x + 3.6, yy + .22), 1.3 * level, .15, fc=color))
    label(x + 4.25, yy + .02, "how uneven", fontsize=10.5, color=INK2)

# 2 CUSUM: really calculated from the drawn sound
x, y = card(1, "CUSUM", "Finds a new layer: gives points while the sound\ndoes not fit. Enough points = new layer.")
n, cut = 1500, 800
s = np.r_[crackle(cut), smooth(n - cut)]
s[380:470] = smooth(90)                                  # a short change that must not count
power = np.convolve(s ** 4, np.ones(70) / 70, "same")
mean = np.convolve(s ** 2, np.ones(70) / 70, "same")
strange = (power / mean ** 2) < 4.2
points = np.zeros(n)
for t in range(1, n):
    points[t] = max(0, points[t - 1] + (1 if strange[t] else -2))
need, found = 260, None
found = int(np.argmax(points > need))
points[found:] = np.nan
a = plot(x, y + 1.95, 5.0, 1.1)
a.plot(np.arange(cut), s[:cut], color=APPLE, lw=.9)
a.plot(np.arange(cut, n), s[cut:], color=SPONGE, lw=.9)
a.set(xlim=(0, n), ylim=(-1.1, 1.1))
b = plot(x, y + .35, 5.0, 1.45)
b.fill_between(np.arange(n), 0, points, color="#dedede", lw=0)
b.plot(points, color=INK, lw=2)
b.axhline(need, color=INK2, lw=1.3, ls=(0, (4, 3)))
b.plot(found - 1, points[found - 1], "o", ms=9, color=INK)
b.axhline(0, color=EDGE, lw=1)
b.set(xlim=(0, n), ylim=(-12, need * 1.3))
b.text(0, need * 1.05, "enough points", fontsize=11, color=INK2, va="bottom")
b.text(found + 30, need * .72, "New layer!", fontsize=14, weight="bold", color=INK, va="center")
b.text(430, np.nanmax(points[380:600]) + 22, "short change:\nnot enough", fontsize=10.5, color=INK2, ha="center",
       va="bottom", linespacing=1.2)
label(x, y + .15, "points", fontsize=11, color=INK2, ha="left")
label(x + 5.0, y + .15, "time →", fontsize=11, color=INK2, ha="right")

# 3 pop
x, y = card(2, "Pop", "Also finds a new layer: the needle breaks\nthrough with a sudden \"pop\" after silence.")
a = plot(x, y + .75, 5.0, 2.0)
s = np.r_[crackle(480) * .75, .02 * rng.standard_normal(330)]
k = np.arange(90)
pop = 1.0 * np.exp(-k / 20) * np.cos(k * .9)
rest = np.r_[pop, smooth(600)]
a.plot(np.arange(s.size), s, color=APPLE, lw=.9)
a.plot(np.arange(rest.size) + s.size, rest, color=SPONGE, lw=1)
a.set(xlim=(0, s.size + rest.size), ylim=(-1.15, 1.15))
at = x + 5.0 * s.size / (s.size + rest.size)
page.plot([at, at], [y + .75, y + 3.0], color=INK, lw=1.4, ls=(0, (4, 3)))
label(at + .15, y + 2.85, "POP = new layer", fontsize=14, weight="bold", ha="left")
label(x + .82, y + .42, "apple", color=INK2)
label(x + 2.15, y + .42, "silence", color=INK2)
label(x + 4.0, y + .42, "sponge", color=INK2)

# 4 Bayesian clustering
x, y = card(3, "Bayesian clustering", "Decides which tissue it is: the most likely one\nwins. If nothing fits, it makes a new tissue.")
a = plot(x, y + .75, 5.0, 2.0)
u = np.linspace(0, 10, 500)
for centre, color, name in ((2.0, APPLE, "Tissue 1"), (5.2, SPONGE, "Tissue 2")):
    v = np.exp(-.5 * ((u - centre) / .62) ** 2)
    v[v < .012] = np.nan
    a.fill_between(u, 0, v, color=color, alpha=.18, lw=0)
    a.plot(u, v, color=color, lw=2.2)
    a.text(centre, 1.05, name, ha="center", va="bottom", fontsize=13, weight="bold", color=INK)
a.axhline(0, color=LINE, lw=1)
a.plot([2.45, 8.9], [0, 0], "o", ms=12, color=INK, clip_on=False, zorder=5)
a.set(xlim=(0, 10), ylim=(-.08, 1.32))
arrow((x + 4.45, y + 1.85), (x + 4.45, y + 1.08))
label(x + 4.4, y + 2.28, "fits nothing:\nnew Tissue 3", weight="bold", linespacing=1.3)
label(x + 1.25, y + .52, "fits Tissue 1", weight="bold")
label(x + 5.0, y + .12, "● = the sound of the layer now (two examples)", fontsize=11, color=INK2, ha="right")

# 5 hierarchical
x, y = card(4, "Hierarchical clustering", "Corrects mistakes when you pull the needle out:\njoins the layers that sound the same.")
label(x, y + 2.95, "First", fontsize=11, color=INK2, ha="left")
place = [x + 1.0, x + 2.2, x + 3.4, x + 4.6]             # layers 1 3 2 4: similar ones side by side
for px, layer, was, color in zip(place, (1, 3, 2, 4), (1, 3, 2, 2),
                                 (APPLE, "#c9c9c9", SPONGE, SPONGE)):
    label(px, y + 3.28, f"layer {layer}", fontsize=11, color=INK2)
    tag(px, y + 2.95, f"Tissue {was}", color, 1.1)
for p, q in ((0, 1), (2, 3)):
    page.plot([place[p], place[p], place[q], place[q]],
              [y + 2.68, y + 1.75, y + 1.75, y + 2.68], color=INK, lw=2)
    m = (place[p] + place[q]) / 2
    arrow((m, y + 1.75), (m, y + 1.05), INK)
    label(m, y + 2.2, "sound\nthe same", fontsize=11, color=INK2, linespacing=1.2)
label(x, y + .8, "After", fontsize=11, color=INK2, ha="left")
tag((place[0] + place[1]) / 2, y + .8, "Tissue 1", APPLE, 2.3)
tag((place[2] + place[3]) / 2, y + .8, "Tissue 2", SPONGE, 2.3)
label(x + 5.1, y + .2, "Layer 3 was really Tissue 1: corrected", fontsize=11, color=INK2, ha="right")

# 6 HMM
x, y = card(5, "Hidden Markov model (HMM)", "Gives the names, only if you teach it. A tissue\nlasts for a while, so the name does not jump.")
N = 40
truth = np.arange(N) >= 21
alone = truth.copy()
alone[[4, 11, 12, 17, 25, 31, 36]] ^= True
for yy, what, who in ((y + 2.0, "Every moment alone: jumps", alone), (y + .55, "With HMM: steady", truth)):
    label(x, yy + .85, what, ha="left", weight="bold")
    for i, k in enumerate(who):
        page.add_patch(Rectangle((x + i * 5.0 / N, yy), 5.0 / N + .004, .6, lw=0,
                                 fc=SPONGE if k else APPLE))
label(x + 5.0 * 10.5 / N, y + .85, "apple", color="white", weight="bold", fontsize=14)
label(x + 5.0 * 30.5 / N, y + .85, "sponge", weight="bold", fontsize=14)
label(x + 5.0, y + .3, "time →", fontsize=11, color=INK2, ha="right")

page.add_patch(Rectangle((.5, .3), .3, .22, fc=APPLE))
page.text(.92, .41, "apple", va="center")
page.add_patch(Rectangle((1.85, .3), .3, .22, fc=SPONGE))
page.text(2.27, .41, "sponge", va="center")
page.text(17.45, .41, "Made-up signals, drawn to explain the idea. Not a real recording.", color=INK2,
          va="center", ha="right", fontsize=11.5)
for kind in ("png", "pdf"):
    fig.savefig(HERE / f"methods.{kind}", dpi=150, facecolor="white")

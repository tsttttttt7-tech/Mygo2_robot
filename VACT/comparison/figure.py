"""The big picture: every method on the five marked recordings, live, and its scores."""
from methods import *
from choose import groups, held_out
from tune import OUT, safe
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.optimize import linear_sum_assignment
INK, SOFT = "#191919", "#666666"
COLOR = dict(rubber="#257de0", foam="#f47230", sponge="#00b894", cardboard="#3d3d3d"); EXTRA, NONE = "#a9a9a9", "#efefef"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.edgecolor": SOFT})
def colors(tr, lab):
    """number -> color of the material it fits best"""
    t = tr.heard.times; mats = [p[0] for p in tr.parts]; C = np.zeros((len(mats), 9))
    for i, (m, a, b) in enumerate(tr.parts): C[i] = np.bincount(lab[(t >= a) & (t < b)], minlength=9)[:9]
    C[:, 0] = 0; i, j = linear_sum_assignment(-C[:, 1:]); return {int(q) + 1: COLOR[mats[p]] for p, q in zip(i, j) if C[p, q + 1] > 0}
def strip(ax, tr, lab, y, h, win):
    c = colors(tr, lab); e = np.flatnonzero(np.r_[True, np.diff(lab) != 0, True]); dt = .01; a0, b0 = win
    for a, b in zip(e[:-1], e[1:]):
        x0, x1 = max(tr.heard.times[a], a0), min(tr.heard.times[b - 1] + dt, b0)
        if x1 > x0: ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=NONE if lab[a] == 0 else c.get(int(lab[a]), EXTRA), ec="white", lw=.5))
EXAM = {"VACT": "VACT (settings of the app)"}
def table(R):
    real = groups()[2]; ca = pickle.load(open(os.path.join(CACHE, "causal.pkl"), "rb")); out = {}
    ex = pickle.load(open(os.path.join(CACHE, "exam_scores.pkl"), "rb"))["scores"]
    def alone(n):
        p = f"{OUT}/{safe(n + ' | alone')}.pkl"
        if not os.path.exists(p): return np.nan
        z = held_out(pickle.load(open(p, "rb"))["scores"])[0][:, 1]; return (z[real].mean() + z[~real].mean()) / 2
    for n, r in R.items():
        s_ = r["scores"]; a, b = s_[real, 1].mean(), s_[~real, 1].mean()
        out[n] = dict(real=a, new=b, live=(a + b) / 2, end=(s_[real, 0].mean() + s_[~real, 0].mean()) / 2, order=float(np.mean(r["order"])), demo=r["demo"], found=s_[:, 2].sum() / s_[:, 3].sum(), false=s_[:, 4].mean(), ms=ca.get(n, (0, np.nan))[1], alone=alone(n), exam=ex[EXAM.get(n, n)][:, 1].mean() if EXAM.get(n, n) in ex else np.nan, exam_end=ex[EXAM.get(n, n)][:, 0].mean() if EXAM.get(n, n) in ex else np.nan)
    return out
def draw_figure(R, path, first="VACT"):
    S = table(R); tt = traces()[:5]; on = sorted([n for n in R if n in ONLINE], key=lambda n: -S[n]["live"]); ba = sorted([n for n in R if n in BATCH], key=lambda n: -S[n]["live"])
    rows = ([(first, "")] if first in R else []) + [(n, str(i + 1)) for i, n in enumerate(on)]; H = len(rows) + len(ba); src = {**{n: "39" for n, _ in OLD}, **{n: "mix" for n, _ in MIXED}, **{n: "50" for n, _ in NEW}, **{n: "+19" for n, _ in MORE}}
    rh = .205; top, gap = 3.5, .55; high = top + (H + 1.6) * rh + gap + 1.2; wide = 23.; fig = plt.figure(figsize=(wide, high), facecolor="white")
    def y_of(inch): return 1 - inch / high
    fig.text(.012, y_of(.42), "One hundred online methods and VACT on the same needle recordings", fontsize=21, weight="bold")
    fig.text(.012, y_of(.78), "Strips: what every method shows LIVE (120 ms behind the needle). Same color as in the row \"marked by hand\" = right. Mid gray = an extra tissue that does not exist, light gray = no contact. All methods get the same sound and the same contact.", fontsize=11, color=SOFT)
    fig.text(.012, y_of(1.02), "Every method had 32 tries to find its settings. The settings used for a recording were chosen without that recording. Scores: share of the contact time with the right layer, live.", fontsize=11, color=SOFT)
    for q, (z, c) in enumerate([*COLOR.items(), ("extra tissue", EXTRA), ("no contact", NONE)]):
        fig.patches.append(Rectangle((.700 + .049 * q, y_of(1.0)), .0065, .15 / high, transform=fig.transFigure, fc=c, ec="none")); fig.text(.7085 + .049 * q, y_of(.92), z, fontsize=10, va="center")
    x0, w, g = .135, .105, .005; body = top + .1; axs = []
    for i, tr in enumerate(tt):
        a, b = tr.parts[0][1] - .35, tr.parts[-1][2] + .15; left = x0 + i * (w + g)
        ax = fig.add_axes([left, y_of(2.95), w, 1.45 / high]); t = tr.heard.times; ok = (t >= a) & (t <= b); ax.imshow(ft.picture(tr)[ok].T, origin="lower", aspect="auto", extent=[t[ok][0], t[ok][-1], 0, 26], cmap="Blues", vmin=0, vmax=50); ax.set_title(SHORT[i], fontsize=11, loc="left"); ax.set_xticks([]); ax.set_yticks([2, 13, 24], ["100 Hz", "1 kHz", "10 kHz"] if i == 0 else [], fontsize=8, color=SOFT); ax.tick_params(length=0)
        for m, p, q in tr.parts[1:]: ax.axvline(p, color=INK, lw=.8, ls=(0, (3, 2)))
        ax = fig.add_axes([left, y_of(3.3), w, .27 / high]); ax.set_xlim(a, b); ax.set_ylim(0, 1); ax.axis("off")
        for m, p, q in tr.parts:
            ax.add_patch(Rectangle((p, 0), q - p, 1, fc=COLOR[m], ec="white", lw=1)); ax.text((p + q) / 2, .47, m if q - p > (b - a) * (.24 if m == "cardboard" else .155) else "", ha="center", va="center", color="white" if m in ("rubber", "cardboard") else INK, fontsize=9)
        ax = fig.add_axes([left, y_of(high - .95), w, (high - .95 - body) / high]); total = (high - .95 - body) / rh; ax.set_xlim(a, b); ax.set_ylim(total, 0); ax.spines[["top", "right", "left"]].set_visible(False); ax.set_yticks([]); ax.tick_params(labelsize=8, colors=SOFT, length=2); axs.append((ax, (a, b)))
    fig.text(x0 - .004, y_of(3.17), "marked by hand", ha="right", va="center", fontsize=10, weight="bold"); cols = [("5 marked\nrecordings", "real"), ("40 new\nsessions", "new"), ("average\n(ranking)", "live"), ("exam: 120\nmore sessions", "exam")]; xs = x0 + 5 * (w + g) + .004; cw = .043
    for j, (h, _) in enumerate(cols): fig.text(xs + j * (cw + .004), y_of(3.2), h, fontsize=9.5, va="center", weight="bold" if j == 2 else "normal")
    small = [("borders\nfound", "found", "{:.0%}"), ("false\nborders", "false", "{:.1f}"), ("order\nright*", "order", "{:.0%}"), ("after the\nend**", "end", "{:.1%}"), ("without\npops***", "alone", "{:.1%}")]; xt = xs + 4 * (cw + .004) + .008
    for j, (h, _, _) in enumerate(small): fig.text(xt + j * .0225, y_of(3.2), h, fontsize=8.5, va="center", ha="center", color=SOFT)
    def line(n, tag, inch):
        y = y_of(inch + rh * .52); bold = "bold" if n == first else "normal"; fig.text(x0 - .024, y, n, ha="right", va="center", fontsize=9.5, weight=bold); fig.text(x0 - .02, y, src.get(n, "new"), va="center", fontsize=7, color=SOFT); fig.text(.012, y, tag, va="center", fontsize=8.5, color=SOFT)
        for (ax, win), tr, i in zip(axs, tt, range(5)): strip(ax, tr, np.asarray(R[n]["labels"][i][1]), (inch - body) / rh + .1, .8, win)
        for j, (_, k) in enumerate(cols):
            v = S[n][k]; q = .3
            if np.isnan(v): fig.text(xs + j * (cw + .004), y, "–", va="center", fontsize=8.5, color=SOFT); continue
            wd = cw * .62 * max(v - q, 0) / (1 - q); fig.patches.append(Rectangle((xs + j * (cw + .004), y_of(inch + rh * .82)), wd, rh * .64 / high, transform=fig.transFigure, fc="#257de0" if n == first else "#b8b8b8" if j < 2 else "#8a8a8a", ec="none")); fig.text(xs + j * (cw + .004) + wd + .0015, y, f"{100 * v:.1f}", va="center", fontsize=8.5, weight=bold)
        for j, (_, k, f_) in enumerate(small): fig.text(xt + j * .0225, y, "–" if np.isnan(S[n][k]) else f_.format(S[n][k]).replace("%", ""), va="center", ha="center", fontsize=8.5, color=SOFT if bold == "normal" else INK, weight=bold)
    inch = body
    for n, tag in rows: line(n, tag, inch); inch += rh
    inch += gap; fig.text(.012, y_of(inch - .16), "Not online by nature: these look at a whole picture at once. Here they only see a window of the last seconds.", fontsize=10.5, weight="bold")
    for n in ba: line(n, "", inch); inch += rh
    fig.text(xs, y_of(high - .78), "Percent. Bars begin at 30 %.", fontsize=8.5, color=SOFT)
    note = ["39 = first list, 50 = second list, +19 = added so that there are 100 online methods, mix = combination.   40 new sessions and 120 exam sessions: glued from the marked layers of two recordings. They are new situations, not new measurements.",
            "Exam: made after everything was decided; settings chosen on the first 45 sessions. VACT was tuned longer than the others (its exam value is the one of the app); with as many tries as the others it gets the values in the first three columns.",
            "* 11 other recordings, where only the order of the layers is known.   ** average, with the labels as they stand after the last insertion.   *** average if the shared pop detector is switched off, so that the method has to find every border alone (– = it never used it)."]
    for q, z in enumerate(note): fig.text(.012, y_of(high - .5 + .19 * q), z, fontsize=9, color=SOFT)
    fig.savefig(path, dpi=130); print("saved", path, fig.get_size_inches())
if __name__ == "__main__":
    load(); draw_figure(pickle.load(open(os.path.join(CACHE, "final.pkl"), "rb")), os.path.join(HERE, "comparison_100.png"))

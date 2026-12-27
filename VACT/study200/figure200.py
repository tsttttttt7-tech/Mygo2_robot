"""The 200 best, in four columns"""
from core import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import Rectangle
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"; C = {"free": "#257de0", "taught": "#f47230", "hybrid": "#00b894"}
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK})
def group(r): return "hybrid" if r["kind"] == "hybrid" else "taught" if r["taught"] else "free"
def draw_figure(rows, path, n_new, title, sub, ours=("VACT 2", "VACT without marks")):
    top = [r for r in rows if 0 < r["place"] <= 200]; base = {r["name"]: r for r in rows if not r["place"]}; wide, high = 24., 17.2; fig = plt.figure(figsize=(wide, high), facecolor="white"); Y = lambda i: 1 - i / high
    fig.text(.012, Y(.5), title, fontsize=22, weight="bold")
    for i, z in enumerate(sub): fig.text(.012, Y(.92 + .26 * i), z, fontsize=11.5, color=SOFT)
    leg = [("free", "needs no examples"), ("taught", "learns from marked recordings first"), ("hybrid", "hybrid: combination of several methods")]; x = .012; yl = .92 + .26 * len(sub) + .12
    for k, z in leg: fig.patches.append(Rectangle((x, Y(yl + .07)), .008, .16 / high, transform=fig.transFigure, fc=C[k], ec="none")); fig.text(x + .0105, Y(yl), z, fontsize=11.5, va="center"); x += .024 + .0041 * len(z)
    lo = 0.; hi = 1.; y0 = yl + .95; rh = (high - y0 - .75) / 50; cw = .247
    for c in range(4):
        X = .012 + c * cw; bx, bw = X + .116, .062; tx = [bx + bw + .0135, bx + bw + .031, bx + bw + .0485]
        for x_, z in zip(tx, ("score", "old", "new")): fig.text(x_, Y(y0 - .16), z, ha="right", fontsize=10, color=INK if z == "score" else SOFT, weight="bold" if z == "score" else "normal")
        ax = fig.add_axes([bx, Y(y0 + 50 * rh), bw, 50 * rh / high]); ax.set_xlim(lo, hi); ax.set_ylim(50, 0); ax.set_yticks([]); ax.spines[:].set_visible(False); ax.patch.set_alpha(0); ax.set_xticks([0, .5, 1.]); ax.set_xticklabels(["0", "50", "100"]); ax.tick_params(length=0, colors=SOFT, labelsize=9); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True)
        b = base["BASELINE always the same number"]["score"]; ax.axvline(b, color=INK, lw=1, ls=(0, (3, 2)), zorder=4)
        for i, r in enumerate(top[c * 50:(c + 1) * 50]):
            y = Y(y0 + (i + .5) * rh); mine = r["name"] in ours; w = "bold" if mine else "normal"
            if mine: fig.patches.append(Rectangle((X - .003, Y(y0 + (i + 1) * rh)), cw - .007, rh / high, transform=fig.transFigure, fc="#e8f1fc", ec="none", zorder=-1))
            fig.text(X + .012, y, str(r["place"]), ha="right", va="center", fontsize=10, color=SOFT, weight=w); fig.text(X + .0165, y, r["name"], va="center", fontsize=10, weight=w); ax.add_patch(Rectangle((lo, i + .2), max(r["score"] - lo, 0), .6, fc=C[group(r)], ec="none", zorder=3))
            for x_, v, col in zip(tx, (r["score"], r["A"], r["B"]), (INK, SOFT, SOFT)): fig.text(x_, y, f"{100 * v:.1f}", ha="right", va="center", fontsize=10, color=col, weight="bold" if x_ == tx[0] else "normal")
    v = base["BASELINE always the same number"]; m = base["BASELINE cut in the middle (cheats: knows the end)"]
    fig.text(.012, Y(high - .22), f"Percent, live (120 ms behind the needle), every layer counts the same. score = average of old and new. Dashed line: always showing the same number ({100 * v['score']:.0f}). Cutting every contact in the middle, which is cheating: {100 * m['score']:.0f}.", fontsize=10.5, color=SOFT)
    fig.savefig(path, dpi=130); print(path)
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "dry":
        r = np.random.RandomState(0); L = [l[:34].strip() for l in open("cache/tune.log")]; rows = [dict(name=(L[i % len(L)] if i > 4 else ["VACT 2", "VACT without marks", "Layers + random features (taught)", "a", "b"][i]), kind=["hybrid", "x"][int(r.rand() < .8)], taught=r.rand() < .3, A=.9 - i / 500, B=.95 - i / 450, score=.92 - i / 470, place=i + 1) for i in range(205)] + [dict(name=n, kind="baseline", taught=False, A=.38, B=.5, score=v, place=0) for n, v in (("BASELINE always the same number", .44), ("BASELINE cut in the middle (cheats: knows the end)", .7))]
        draw_figure(rows, "cache/dry.png", 8, "TEST PICTURE WITH MADE-UP NUMBERS", ["line one", "line two"])

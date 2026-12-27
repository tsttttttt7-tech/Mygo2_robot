"""All 303 methods in one picture, five columns. The 72 new ones are marked."""
from core import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import Rectangle
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"; C = {"free": "#257de0", "taught": "#f47230", "hybrid": "#00b894"}; plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "text.color": INK})
def group(r): return "hybrid" if r["kind"] == "hybrid" else "taught" if r["taught"] else "free"
def draw(rows, base, path, cols=5):
    n = -(-len(rows) // cols); wide, rh, top = 27., .262, 2.2; high = top + n * rh + .85; fig = plt.figure(figsize=(wide, high), facecolor="white"); Y = lambda i: 1 - i / high; T = lambda x, y, s, **k: fig.text(x, Y(y), s, va="center", **k)
    T(.012, .5, "All 303 online methods for telling tissues apart by needle sound", fontsize=25, weight="bold")
    T(.012, .98, "Percent of the time with the right tissue: shown live (120 ms behind the needle), every layer counts the same. score = average of old (5 marked recordings and 40 sessions glued from them) and new (8 apple and squishy recordings).", fontsize=12.5, color=SOFT)
    x = .012
    for k, z in (("free", "needs no examples"), ("taught", "learns from marked recordings first"), ("hybrid", "hybrid: combination of several methods")): fig.patches.append(Rectangle((x, Y(1.5)), .009, .17 / high, transform=fig.transFigure, fc=C[k], ec="none")); T(x + .0115, 1.415, z, fontsize=12.5); x += .026 + .0041 * len(z)
    T(x, 1.415, "NEW", fontsize=9.5, weight="bold", color="white", bbox=dict(boxstyle="round,pad=.22", fc=INK, ec="none")); T(x + .021, 1.415, "= the 72 niche entries that were added now", fontsize=12.5)
    cw = .197; b0 = base["BASELINE always the same number"]["score"]
    for c in range(cols):
        X = .012 + c * cw; bx, bw = X + .1105, .036; tx = [bx + bw + k for k in (.0125, .0265, .0400)]
        for x_, z in zip(tx, ("score", "old", "new")): T(x_, top - .2, z, ha="right", fontsize=10, color=INK if z == "score" else SOFT, weight="bold" if z == "score" else "normal")
        part = rows[c * n:(c + 1) * n]; ax = fig.add_axes([bx, Y(top + n * rh), bw, n * rh / high]); ax.set_xlim(0, 1); ax.set_ylim(n, 0); ax.set_yticks([]); ax.set_xticks([0, .5, 1.]); ax.set_xticklabels(["0", "50", "100"]); ax.tick_params(length=0, labelsize=9, colors=SOFT); ax.spines[:].set_visible(False); ax.patch.set_alpha(0); ax.grid(axis="x", color=GRID, lw=.8); ax.set_axisbelow(True); ax.plot([b0, b0], [0, len(part)], color=INK, lw=1, ls=(0, (3, 2)), zorder=4)
        for i, r in enumerate(part):
            y = top + (i + .5) * rh; mine = r["name"] in ("VACT 2", "VACT without marks"); w = "bold" if mine else "normal"
            if mine: fig.patches.append(Rectangle((X - .003, Y(top + (i + 1) * rh)), cw - .005, rh / high, transform=fig.transFigure, fc="#e8f1fc", ec="none", zorder=-1))
            T(X + .0125, y, str(r["place"]), ha="right", fontsize=10, color=SOFT, weight=w); T(X + .0155, y, r["name"], fontsize=10, weight=w)
            if r.get("niche"): T(bx - .0035, y, "NEW", ha="right", fontsize=6.5, weight="bold", color="white", bbox=dict(boxstyle="round,pad=.2", fc=INK, ec="none"))
            ax.add_patch(Rectangle((0, i + .2), r["score"], .6, fc=C[group(r)], ec="none", zorder=3))
            for x_, v, col in zip(tx, (r["score"], r["A"], r["B"]), (INK, SOFT, SOFT)): T(x_, y, f"{100 * v:.1f}", ha="right", fontsize=10, color=col, weight="bold" if x_ == tx[0] else "normal")
    m = base["BASELINE cut in the middle (cheats: knows the end)"]; va = base["VA as delivered"]
    T(.012, high - .3, f"Dashed line: always showing the same number ({100 * b0:.1f}). For comparison, without a place: your VA with its own settings {100 * va['score']:.1f}; cutting every contact in the middle, which is cheating, {100 * m['score']:.1f}.   Neighbors in the list are practically equal: less than about 6 points can be luck.", fontsize=12, color=SOFT)
    fig.savefig(path, dpi=130); print(path, fig.get_size_inches() * 130)
if __name__ == "__main__":
    rows = pickle.load(open(os.path.join(CACHE2, "rows303.pkl"), "rb")); base = {r["name"]: r for r in pickle.load(open(os.path.join(CACHE2, "rows.pkl"), "rb")) if not r["place"]}; assert [r["place"] for r in rows] == list(range(1, 304)) and sum(bool(r.get("niche")) for r in rows) == 72; draw(rows, base, os.path.join(HOME, "..", "out3", "comparison_303.png"))

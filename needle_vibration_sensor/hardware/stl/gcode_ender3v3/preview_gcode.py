#!/usr/bin/env python3
"""Draw each .gcode as the slicer would show it: 3D toolpaths + top view of the 220x220 bed.
python3 preview_gcode.py file.gcode ...   -> file.png next to each gcode"""
import sys, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

COL = {"External perimeter": "#ff7f00", "Perimeter": "#ffd200", "Overhang perimeter": "#0000ff",
       "Internal infill": "#b03029", "Solid infill": "#9654cc", "Top solid infill": "#f04040",
       "Bridge infill": "#4d80ba", "Skirt/Brim": "#00876e", "Gap fill": "#ffffff"}

for f in sys.argv[1:]:
    segs, cols, x, y, z, typ = [], [], 0.0, 0.0, 0.0, ""
    for l in open(f):
        if l.startswith(";TYPE:"):
            typ = l[6:].strip()
        if not l.startswith("G1"):
            continue
        m = dict(re.findall(r"([XYZE])(-?[\d.]+)", l.split(";")[0]))
        nx, ny, nz = float(m.get("X", x)), float(m.get("Y", y)), float(m.get("Z", z))
        if "E" in m and float(m["E"]) > 0 and ("X" in m or "Y" in m) and typ in COL:
            segs.append(((x, y, z), (nx, ny, nz))); cols.append(COL[typ])
        x, y, z = nx, ny, nz
    segs, cols = np.array(segs), np.array(cols)
    zs = segs[:, 0, 2]; zl = np.unique(zs)
    head = [l for l in open(f) if l.startswith("; estimated printing time (normal mode)") or l.startswith("; total filament used [g]")]
    t = next((h.split("=")[1].strip() for h in head if "printing time" in h), "?")
    g = [h.split("=")[1].strip() for h in head if "filament used" in h]
    fig = plt.figure(figsize=(17, 8.5), dpi=110)
    # 3D: outer walls of every layer + top/bottom skins (what you see on the printed part)
    keep = np.isin(cols, ["#ff7f00", "#f04040", "#4d80ba", "#0000ff", "#00876e"]) | (zs == zl[0])
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.add_collection(Line3DCollection(segs[keep], colors=cols[keep], linewidths=0.4))
    lo, hi = segs.reshape(-1, 3).min(0), segs.reshape(-1, 3).max(0); c = (lo + hi) / 2; r = (hi - lo)[:2].max() / 2 + 2
    zt = max(hi[2], 8.0)
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(0, zt)
    ax.set_box_aspect((1, 1, zt / (2 * r))); ax.view_init(28, -58); ax.set_title("3D toolpaths (as printed on the bed)", fontsize=12)
    ax.tick_params(labelsize=7)
    # top view: whole 220x220 bed, a layer near mid-height showing infill inside the walls
    ax2 = fig.add_subplot(1, 2, 2)
    mid = zl[min(len(zl) - 1, max(1, len(zl) // 3))]
    for zz, a in ((zl[0], 0.25), (mid, 1.0)):
        s = zs == zz
        ax2.add_collection(LineCollection(segs[s][:, :, :2], colors=cols[s], linewidths=0.5, alpha=a))
    ax2.add_patch(plt.Rectangle((0, 0), 220, 220, fill=False, lw=1.5, ec="k"))
    ax2.set_xlim(-5, 225); ax2.set_ylim(-5, 225); ax2.set_aspect("equal"); ax2.set_facecolor("#2b2b2b")
    ax2.set_title(f"Bed 220×220 from above – layer at z = {mid:.2f} mm (inside: walls + infill)", fontsize=12)
    from matplotlib.patches import Patch
    ax2.legend(handles=[Patch(color=v, label=k) for k, v in COL.items() if v in set(cols)], loc="upper right", fontsize=8)
    name = f.split("/")[-1]
    fig.suptitle(f"{name}   ·   {t}   ·   {g[0] if g else '?'} g PLA   ·   {len(zl)} layers, height {zl[-1]:.1f} mm", fontsize=15, y=0.995)
    plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(f.replace(".gcode", ".png")); plt.close(fig)
    print("ok", f)

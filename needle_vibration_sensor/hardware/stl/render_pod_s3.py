#!/usr/bin/env python3
"""Render the S3 pod (exploded + assembled cut-away) with dummy boards -> s3_pod/pod_render.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import make_pod_s3 as P
from make_pod_s3 import box, CLR

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3_pod")
shell, deck, lid, info = P.build()
IL, IW, IH = info["inner"]; dz = info["deck_underside"]; dt = dz + 1.6
ax0, ay0 = 4.3 + CLR, (IW - 40) / 2
boards = [
    (box((IL - 77) / 2, CLR, 0, (IL + 77) / 2, CLR + 21, 19), "#3a7bd5", "18650 + holder"),
    (box(CLR, IW - CLR - 28.5, 9, CLR + 63.5, IW - CLR, 9 + 1.6 + 3.5), "#222222", "ESP32-S3"),
    (box(IL - CLR - 17, IW - CLR - 28, 2, IL - CLR, IW - CLR, 5.5), "#1f9e5a", "charger 5V"),
    (box(ax0, ay0, dt, ax0 + 60, ay0 + 40, dt + 14), "#c0392b", "amplifier 60x40"),
]


def add(ax, m, color, alpha, dzo=0.0, light=True):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3].copy(); v[:, 2] += dzo
    f = np.asarray(mesh.tri_verts)
    tris = v[f]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    shade = 0.55 + 0.45 * np.clip(n @ np.array([0.4, -0.5, 0.75]), 0, 1)
    base = np.array(matplotlib.colors.to_rgb(color))
    cols = np.clip(base[None] * shade[:, None], 0, 1)
    ax.add_collection3d(Poly3DCollection(tris, facecolors=np.c_[cols, np.full(len(cols), alpha)], edgecolor="none"))


fig = plt.figure(figsize=(16, 8))
for k, (title, explode) in enumerate((("Exploded view", True), ("Assembled (lid + front wall hidden)", False))):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    cut = box(-10, -10, -10, IL + 10, IW * 0.0 + 0.01 - 2.3, IH + 10)  # hide front wall in assembled view
    sh = shell if explode else shell - box(-10, -10, -10, IL + 10, -0.0, IH + 10) - box(-10, -10, 22.0, IL + 10, 30, IH + 10)
    add(ax, sh, "#d9d9d9", 0.35 if explode else 0.55)
    add(ax, deck, "#f0b429", 0.9, 25 if explode else 0)
    if explode:
        add(ax, lid, "#9ecae1", 0.45, 55)
    for m, c, name in boards:
        add(ax, m, c, 0.95, (25 if explode and m.bounding_box()[2] > dz else 0))
    ax.set_xlim(-5, IL + 5); ax.set_ylim(-20, IW + 20); ax.set_zlim(-5, IH + (60 if explode else 10))
    ax.set_box_aspect((IL + 10, IW + 40, IH + (65 if explode else 15)))
    ax.view_init(elev=24, azim=-58); ax.set_axis_off(); ax.set_title(title, fontsize=13, weight="bold")
handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for _, c, _ in boards] + [plt.Rectangle((0, 0), 1, 1, fc="#f0b429")]
fig.legend(handles, [n for *_, n in boards] + ["deck plate"], loc="lower center", ncol=5, fontsize=11, frameon=False)
fig.suptitle(f"ESP32-S3 wireless pod  -  box {IL + 4.4:.0f} x {IW + 4.4:.0f} x {IH + 4:.0f} mm", fontsize=15, weight="bold")
plt.tight_layout(rect=(0, 0.05, 1, 0.95))
plt.savefig(os.path.join(OUT, "pod_render.png"), dpi=110)
print("saved", os.path.join(OUT, "pod_render.png"))

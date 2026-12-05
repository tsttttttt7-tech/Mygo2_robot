#!/usr/bin/env python3
"""Final wiring: piezo -> amplifier -> ESP32-C3 SuperMini (dual-range input), LiPo + TP4056 + switch.
    python make_wiring_c3.py  -> wiring_C3_final.png / .pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

OUT = os.path.dirname(os.path.abspath(__file__))
RED, BLK, YEL, ORG, GRN, PUR = "#d62728", "#222222", "#e0a800", "#ff7f0e", "#2ca02c", "#9467bd"
fig, ax = plt.subplots(figsize=(16, 10))
ax.set_xlim(0, 16); ax.set_ylim(0, 10); ax.axis("off")


def box(x0, y0, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=color, ec="#333", lw=1.6))
    ax.text(x0 + w / 2, y0 + h - 0.28, title, ha="center", va="top", fontsize=13, weight="bold")
    if sub:
        ax.text(x0 + w / 2, y0 + h - 0.72, sub, ha="center", va="top", fontsize=9, color="#444")


def pin(x, y, label, side="right"):
    ax.add_patch(Circle((x, y), 0.07, fc="white", ec="#333", lw=1.3, zorder=5))
    dx, ha = (0.15, "left") if side == "right" else (-0.15, "right")
    ax.text(x + dx, y, label, ha=ha, va="center", fontsize=9.5, zorder=6)


def wire(pts, color, lw=3.0, label=None, lpos=None):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=3)
    if label:
        ax.text(*lpos, label, fontsize=8.5, color=color, weight="bold", ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=7)


def dot(x, y):
    ax.add_patch(Circle((x, y), 0.075, fc="#111", ec="none", zorder=8))


def res(x, y, label, vertical=False):
    w, h = (0.4, 0.9) if vertical else (0.9, 0.4)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", fc="white", ec="#333", zorder=6))
    ax.text(x, y, label, ha="center", va="center", fontsize=9, rotation=90 if vertical else 0, zorder=7)


ax.text(0.3, 9.65, "Needle vibration sensor - final wiring (ESP32-C3 SuperMini)", fontsize=18, weight="bold")
ax.text(0.3, 9.25, "Same signal on two pins: GPIO3 = direct (full resolution), GPIO4 = via 4.7k/10k (never clips). "
        "The laptop merges them.", fontsize=10.5, color="#333")

# piezo
ax.add_patch(Circle((1.3, 6.4), 0.8, fc="#d9b44a", ec="#7a5d10", lw=2))
ax.add_patch(Circle((1.3, 6.4), 0.5, fc="#efe6c8", ec="#7a5d10", lw=1))
ax.text(1.3, 7.45, "PIEZO DISC", ha="center", fontsize=12, weight="bold")
# amplifier
box(3.4, 4.3, 3.8, 3.9, "AMPLIFIER / FILTER", "your perfboard (2 x MCP6002)", "#dff0d8")
pin(3.4, 7.0, "J1.1 PIEZO + (G1)"); pin(3.4, 6.4, "J1.2 PIEZO GND (H1)")
pin(7.2, 7.0, "J2.1 +3.3 V (A1)", "left"); pin(7.2, 6.4, "J2.2 GND (B1)", "left")
pin(7.2, 5.4, "J3.1 OUT (N19)", "left"); pin(7.2, 4.8, "J3.2 GND (N20)", "left")
# ESP32-C3
box(11.3, 3.6, 3.0, 4.6, "ESP32-C3", "SuperMini (antenna on board)", "#dbe9f6")
for y, t in ((7.0, "3V3"), (6.4, "GND"), (5.4, "GPIO3  direct"), (4.8, "GPIO4  divider"), (4.2, "5V (battery in)")):
    pin(11.3, y, t)
ax.text(12.8, 3.75, "USB-C: programming only", ha="center", fontsize=8.5, color="#444")
# divider
res(9.6, 4.8, "4.7k")
res(10.3, 3.9, "10k", vertical=True)
# power
ax.add_patch(FancyBboxPatch((0.5, 0.6), 2.3, 1.5, boxstyle="round,pad=0.02,rounding_size=0.4", fc="#f3d1d1", ec="#333", lw=1.6))
ax.text(1.65, 1.75, "LiPo 3.7 V", ha="center", fontsize=12, weight="bold")
ax.text(1.65, 1.35, "650 mAh (Ardunic)", ha="center", fontsize=9, color="#444")
pin(2.8, 1.3, "+", "left"); pin(2.8, 0.9, "-", "left")
box(4.0, 0.4, 2.6, 2.3, "TP4056", "charger (UrukTech)\nUSB = charging", "#fbe5c8")
pin(4.0, 1.3, "B+"); pin(4.0, 0.9, "B-")
ax.add_patch(FancyBboxPatch((7.6, 1.05), 0.8, 0.5, boxstyle="round,pad=0.02", fc="white", ec="#333", lw=1.4))
ax.text(8.0, 1.3, "SW", ha="center", va="center", fontsize=10, weight="bold")
ax.text(8.0, 1.75, "ON/OFF", ha="center", fontsize=8.5)

# wires: piezo
wire([(1.3, 6.4), (2.6, 6.4), (2.6, 7.0), (3.4, 7.0)], YEL, label="ceramic", lpos=(3.0, 7.02))
wire([(2.05, 6.1), (2.35, 6.1), (2.35, 6.4)], BLK)
wire([(2.35, 6.4), (3.4, 6.4)], BLK)
ax.text(2.4, 7.75, "shielded cable, < 15 cm", fontsize=8.5, color="#555", ha="center")
# wires: amplifier <-> C3
wire([(7.2, 7.0), (11.3, 7.0)], ORG, label="+3.3 V", lpos=(9.3, 7.02))
wire([(7.2, 6.4), (11.3, 6.4)], BLK, label="GND", lpos=(9.3, 6.42))
wire([(7.2, 5.4), (11.3, 5.4)], GRN, label="OUT -> GPIO3 (direct)", lpos=(9.3, 5.42))
wire([(8.6, 5.4), (8.6, 4.8), (9.15, 4.8)], GRN)
dot(8.6, 5.4)
wire([(10.05, 4.8), (11.3, 4.8)], PUR, label="GPIO4", lpos=(10.75, 4.82))
dot(10.3, 4.8)
wire([(10.3, 4.8), (10.3, 4.35)], PUR)
wire([(10.3, 3.45), (10.3, 3.1), (7.7, 3.1), (7.7, 4.8), (7.2, 4.8)], BLK)
ax.text(9.0, 2.85, "10k to GND (amplifier GND)", fontsize=8.5, color="#444", ha="center")
# wires: power
wire([(2.8, 1.3), (4.0, 1.3)], RED)
wire([(2.8, 0.9), (4.0, 0.9)], BLK)
wire([(3.5, 1.3), (3.5, 2.9), (7.0, 2.9), (7.0, 1.3), (7.6, 1.3)], RED, label="B+ (battery +)", lpos=(5.3, 2.92))
dot(3.5, 1.3)
wire([(8.4, 1.3), (10.9, 1.3), (10.9, 4.2), (11.3, 4.2)], RED, label="3.7-4.2 V", lpos=(9.65, 1.32))
wire([(3.25, 0.9), (3.25, 0.2), (11.05, 0.2), (11.05, 6.4)], BLK, lw=2.4, label="GND", lpos=(7.2, 0.22))
dot(3.25, 0.9)
dot(11.05, 6.4)

notes = ("STEPS\n"
         "1. Battery + and - to TP4056 B+ / B-.\n"
         "2. From B+: switch -> C3 5V pin.  From B-: C3 GND.\n"
         "3. C3 3V3 / GND -> amplifier J2.\n"
         "4. Amplifier OUT -> GPIO3, and OUT -> 4.7k -> GPIO4,\n"
         "   GPIO4 -> 10k -> GND.\n"
         "5. Piezo -> J1 (shielded).\n\n"
         "RULES\n"
         "- Switch OFF before plugging the C3 into the laptop USB.\n"
         "- Charge through the TP4056 USB.\n"
         "- Do not use GPIO2/8/9 for the signal (boot pins).\n"
         "- This TP4056 does not stop over-discharge:\n"
         "  recharge when streaming stops.")
ax.text(12.0, 3.2, notes, fontsize=9, va="top", ha="left", bbox=dict(fc="#fffbe6", ec="#c9b458", pad=6))
for x, c, t in ((0.4, RED, "battery"), (1.9, ORG, "+3.3 V"), (3.25, BLK, "GND"), (4.4, YEL, "piezo"),
                (5.6, GRN, "signal (direct)"), (7.6, PUR, "signal (divided)")):
    ax.plot([x, x + 0.35], [8.75, 8.75], color=c, lw=4)
    ax.text(x + 0.45, 8.75, t, va="center", fontsize=9)
ax.text(10.2, 8.75, "dot = connection; crossing without a dot = no connection", fontsize=8.5, color="#444", va="center")
plt.savefig(os.path.join(OUT, "wiring_C3_final.png"), dpi=160, bbox_inches="tight")
plt.savefig(os.path.join(OUT, "wiring_C3_final.pdf"), bbox_inches="tight")
print("saved")

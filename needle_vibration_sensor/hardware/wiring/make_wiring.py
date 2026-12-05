#!/usr/bin/env python3
"""Wiring diagram: piezo -> amplifier/filter (perfboard) -> ESP32 ADC, powered by 18650 + TP4056 + MT3608.
    python make_wiring.py   -> wiring_diagram.png / .pdf
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

OUT = os.path.dirname(os.path.abspath(__file__))
RED, BLK, YEL, ORG, BLU, GRN = "#d62728", "#222222", "#e0a800", "#ff7f0e", "#1f77b4", "#2ca02c"
fig, ax = plt.subplots(figsize=(17, 11))
ax.set_xlim(0, 17); ax.set_ylim(0, 11); ax.axis("off")


def box(x0, y0, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=color, ec="#333333", lw=1.6))
    ax.text(x0 + w / 2, y0 + h - 0.28, title, ha="center", va="top", fontsize=13, weight="bold")
    if sub:
        ax.text(x0 + w / 2, y0 + h - 0.72, sub, ha="center", va="top", fontsize=9, color="#444444")


def pin(x, y, label, side="right"):
    ax.add_patch(Circle((x, y), 0.07, fc="white", ec="#333333", lw=1.3, zorder=5))
    dx, ha = (0.15, "left") if side == "right" else (-0.15, "right")
    ax.text(x + dx, y, label, ha=ha, va="center", fontsize=9.5, zorder=6)


def wire(pts, color, lw=3.2, label=None, lpos=None):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=3)
    if label:
        lx, ly = lpos if lpos else ((xs[0] + xs[1]) / 2, (ys[0] + ys[1]) / 2)
        ax.text(lx, ly, label, fontsize=8.5, color=color, weight="bold", ha="center", va="bottom",
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=7)


ax.text(0.3, 10.65, "Needle vibration sensor - wiring", fontsize=18, weight="bold")
ax.text(0.3, 10.25, "Piezo -> amplifier/filter perfboard (4 x 6 cm) -> ESP32 ADC (GPIO34) -> Wi-Fi.   "
        "Power: 18650 -> TP4056 (with protection) -> switch -> MT3608 (5.0 V) -> ESP32 VIN; ESP32 3V3 -> amplifier.",
        fontsize=10, color="#333333")

# ---------------- piezo
ax.add_patch(Circle((1.35, 6.9), 0.85, fc="#d9b44a", ec="#7a5d10", lw=2))
ax.add_patch(Circle((1.35, 6.9), 0.55, fc="#efe6c8", ec="#7a5d10", lw=1))
ax.text(1.35, 8.0, "PIEZO DISC", ha="center", fontsize=12, weight="bold")
ax.text(1.35, 5.75, "on the needle clip", ha="center", fontsize=9, color="#444444")
pz_sig, pz_gnd = (1.35, 6.9), (2.15, 6.6)

# ---------------- amplifier
box(3.6, 4.4, 4.0, 4.4, "AMPLIFIER / FILTER", "perfboard 4 x 6 cm, 2 x MCP6002", "#dff0d8")
pin(3.6, 7.6, "J1.1  PIEZO +  (G1)"); pin(3.6, 7.0, "J1.2  PIEZO GND  (H1)")
pin(7.6, 7.6, "J2.1  +3.3 V IN  (A1)", "left"); pin(7.6, 7.0, "J2.2  GND  (B1)", "left")
pin(7.6, 5.8, "J3.1  ADC_OUT  (N19)", "left"); pin(7.6, 5.2, "J3.2  GND  (N20)", "left")
ax.text(5.6, 4.6, "output rests at ~1.65 V (VREF)", ha="center", fontsize=8.5, color="#444444")

# ---------------- ESP32
box(11.0, 3.6, 3.3, 5.6, "ESP32 DevKit", "classic ESP32 (WROOM-32)", "#dbe9f6")
for y, t in ((8.2, "3V3"), (7.6, "GND"), (6.4, "GPIO34  (ADC1_CH6)"), (5.8, "GPIO35  (ADC1_CH7)"),
             (4.8, "VIN / 5V"), (4.2, "GND")):
    pin(11.0, y, t)
ax.text(12.65, 3.85, "USB: programming + laptop", ha="center", fontsize=8.5, color="#444444")

# ---------------- power chain
ax.add_patch(FancyBboxPatch((0.5, 0.5), 2.2, 1.6, boxstyle="round,pad=0.02,rounding_size=0.4", fc="#f3d1d1", ec="#333333", lw=1.6))
ax.text(1.6, 1.75, "18650 Li-ion", ha="center", fontsize=12, weight="bold")
ax.text(1.6, 1.35, "3.7 V, 2000-3000 mAh", ha="center", fontsize=9, color="#444444")
pin(2.7, 1.1, "+", "left"); pin(2.7, 0.7, "-", "left")
box(3.9, 0.3, 2.6, 2.4, "TP4056", "charger WITH protection\n(DW01 + 8205A, has OUT+/OUT-)", "#fbe5c8")
pin(3.9, 1.1, "B+", "right"); pin(3.9, 0.7, "B-", "right")
pin(6.5, 1.3, "OUT+", "left"); pin(6.5, 0.7, "OUT-", "left")
ax.text(5.2, 0.42, "USB-C = charging input", ha="center", fontsize=8.5, color="#444444")
ax.add_patch(FancyBboxPatch((7.35, 1.05), 0.8, 0.5, boxstyle="round,pad=0.02", fc="white", ec="#333333", lw=1.4))
ax.text(7.75, 1.3, "SW1", ha="center", va="center", fontsize=10, weight="bold")
ax.text(7.75, 1.75, "ON/OFF", ha="center", fontsize=8.5)
box(8.7, 0.3, 2.0, 2.4, "MT3608", "boost: SET 5.0 V\nbefore connecting!", "#e8dcf3")
pin(8.7, 1.3, "VIN+", "right"); pin(8.7, 0.7, "VIN-", "right")
pin(10.7, 1.3, "VOUT+", "left"); pin(10.7, 0.7, "VOUT-", "left")

# battery monitor divider
ax.add_patch(FancyBboxPatch((9.0, 4.65), 0.9, 0.45, boxstyle="round,pad=0.02", fc="white", ec="#333333"))
ax.text(9.45, 4.87, "100k", ha="center", va="center", fontsize=9)
ax.add_patch(FancyBboxPatch((9.0, 3.85), 0.9, 0.45, boxstyle="round,pad=0.02", fc="white", ec="#333333"))
ax.text(9.45, 4.07, "100k", ha="center", va="center", fontsize=9)
ax.text(9.45, 3.7, "battery monitor\n(optional)", ha="center", va="top", fontsize=8, color="#444444")

# ---------------- wires
wire([pz_sig, (2.6, 6.9), (2.6, 7.6), (3.6, 7.6)], YEL, label="ceramic", lpos=(3.05, 7.62))
wire([pz_gnd, (2.4, 6.6), (2.4, 7.0), (3.6, 7.0)], BLK, label="brass", lpos=(3.0, 6.75))
ax.text(2.6, 8.35, "shielded 2-core, < 15 cm", fontsize=8.5, color="#555555", ha="center")
wire([(7.6, 7.6), (9.2, 7.6), (9.2, 8.2), (11.0, 8.2)], ORG, label="+3.3 V", lpos=(10.1, 8.22))
wire([(7.6, 7.0), (9.6, 7.0), (9.6, 7.6), (11.0, 7.6)], BLK, label="GND", lpos=(10.3, 7.62))
wire([(7.6, 5.8), (9.2, 5.8), (9.2, 6.4), (11.0, 6.4)], GRN, label="ADC_OUT -> GPIO34", lpos=(10.05, 6.42))
wire([(7.6, 5.2), (9.6, 5.2), (9.6, 7.0)], BLK, label="GND", lpos=(8.6, 5.22))
wire([(2.7, 1.1), (3.9, 1.1)], RED)
wire([(2.7, 0.7), (3.9, 0.7)], BLK)
wire([(6.5, 1.3), (7.35, 1.3)], RED)
wire([(8.15, 1.3), (8.7, 1.3)], RED)
wire([(6.5, 0.7), (8.7, 0.7)], BLK)
wire([(10.7, 1.3), (10.85, 1.3), (10.85, 4.8), (11.0, 4.8)], RED, label="5.0 V", lpos=(10.85, 3.0))
wire([(10.7, 0.7), (10.95, 0.7), (10.95, 4.2), (11.0, 4.2)], BLK)
# divider: after the switch -> 100k -> GPIO35 node -> 100k -> GND
wire([(8.3, 1.3), (8.3, 4.87), (9.0, 4.87)], RED, lw=1.8)
wire([(9.9, 4.87), (10.4, 4.87), (10.4, 5.8), (11.0, 5.8)], BLU, lw=1.8, label="VBAT/2", lpos=(10.4, 5.25))
wire([(10.4, 4.87), (10.4, 4.07), (9.9, 4.07)], BLU, lw=1.8)
wire([(9.0, 4.07), (8.55, 4.07), (8.55, 0.7)], BLK, lw=1.8)

# junction dots (real connections); wires that cross without a dot are NOT connected
for jx, jy in ((9.6, 7.0), (8.3, 1.3), (10.4, 4.87), (8.55, 0.7)):
    ax.add_patch(Circle((jx, jy), 0.075, fc="#111111", ec="none", zorder=8))
ax.text(5.6, 3.95, "dot = connection; crossing without a dot = no connection", ha="center", fontsize=8.5, color="#444444")
# notes
notes = ("RULES\n"
         "1. Set the MT3608 output to 5.0 V with its trimmer BEFORE connecting the ESP32 (new modules can output 9-28 V).\n"
         "2. Amplifier power ONLY from the ESP32 3V3 pin. Never from the battery, TP4056 or MT3608 directly.\n"
         "3. All GNDs meet at the ESP32: amplifier GND, MT3608 VOUT-, divider. Battery minus reaches it through TP4056 OUT- / MT3608.\n"
         "4. Use TP4056 OUT+/OUT- for the load (not B+/B-). Charge with USB-C; switch SW1 OFF while charging if possible.\n"
         "5. Keep the MT3608 (switching, ~1.2 MHz) and its wires 5+ cm away from the amplifier and piezo cable.\n"
         "6. Turn SW1 OFF before plugging the ESP32 into the laptop's USB.")
ax.text(11.3, 2.65, notes, fontsize=8.6, va="top", ha="left", family="DejaVu Sans",
        bbox=dict(fc="#fffbe6", ec="#c9b458", pad=6), wrap=True)
for x, c, t in ((0.4, RED, "battery / 5 V"), (2.3, ORG, "+3.3 V"), (3.6, BLK, "GND"), (4.8, YEL, "piezo signal"),
                (6.8, GRN, "ADC signal"), (8.6, BLU, "battery sense")):
    ax.plot([x, x + 0.35], [9.65, 9.65], color=c, lw=4)
    ax.text(x + 0.45, 9.65, t, va="center", fontsize=9)
plt.savefig(os.path.join(OUT, "wiring_diagram.png"), dpi=160, bbox_inches="tight")
plt.savefig(os.path.join(OUT, "wiring_diagram.pdf"), bbox_inches="tight")
print("saved")

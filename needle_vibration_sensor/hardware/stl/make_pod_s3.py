#!/usr/bin/env python3
"""Compact electronics pod for the wireless needle sensor (ESP32-S3 build) -> STL files.

    pip install manifold3d trimesh numpy
    python make_pod_s3.py                       # default part sizes below
    python make_pod_s3.py --s3 63.5x28.5 --amp 60x40x14 --chg 28x17

System = 2 pieces connected by a short (<= 20 cm) shielded cable:
  1. piezo head on the needle  (make_stl.py --pcb 20x12 --pcb-h 4  -> piezo only, no PCB inside)
  2. this pod: 18650 + charger/5V board + ESP32-S3 + your 60x40 amplifier board

Pod layout (2 floors, everything inside ~ 89 x 62 x 44 mm incl. lid and corner screw columns):
  floor 1 (bottom):  18650 in its 1x holder  |  ESP32-S3 board on 9 mm rails (fits with or without pin headers)
  deck plate (1.6 mm, removable, rests on ledges)
  floor 2 (top):     amplifier board 60x40   |  charger board (USB-C facing the front wall)
Openings: S3 USB-C (programming, left wall), charger USB-C (charging, front wall), power switch slot
(right wall), piezo cable hole (left wall, upper floor), 7 mm trigger/mark button hole in the lid.

Parts: pod_box.stl, pod_deck.stl, pod_lid.stl   (PETG/PLA, 0.2 mm, 3 walls, 20 % infill, no supports)
Coordinate system: X = length, Y = width (front wall at Y=0), Z = up, origin = inner floor corner. mm.
Measure your boards before printing - every size is a command-line option.
"""
import argparse
import os

import numpy as np
import trimesh
from manifold3d import Manifold

SEG = 64
WALL, FLOOR, LID = 2.2, 2.0, 2.0
CLR = 0.6          # clearance around boards


def box(x0, y0, z0, x1, y1, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl(d, z0, z1, x, y):
    return Manifold.cylinder(z1 - z0, d / 2, d / 2, SEG).translate([x, y, z0])


def xcyl(d, x0, x1, y, z):          # cylinder along X
    return Manifold.cylinder(x1 - x0, d / 2, d / 2, SEG).rotate([0, 90, 0]).translate([x0, y, z])


def ycyl(d, y0, y1, x, z):          # cylinder along Y
    return Manifold.cylinder(y1 - y0, d / 2, d / 2, SEG).rotate([-90, 0, 0]).translate([x, y0, z])


def rounded_slot_x(w, h, x0, x1, yc, zc):   # slot through a wall normal to X (w along Y, h along Z)
    r = h / 2
    return box(x0, yc - w / 2 + r, zc - r, x1, yc + w / 2 - r, zc + r) + \
        xcyl(h, x0, x1, yc - w / 2 + r, zc) + xcyl(h, x0, x1, yc + w / 2 - r, zc)


def rounded_slot_y(w, h, y0, y1, xc, zc):   # slot through a wall normal to Y (w along X)
    r = h / 2
    return box(xc - w / 2 + r, y0, zc - r, xc + w / 2 - r, y1, zc + r) + \
        ycyl(h, y0, y1, xc - w / 2 + r, zc) + ycyl(h, y0, y1, xc + w / 2 - r, zc)


def save(m, path):
    mesh = m.to_mesh()
    t = trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts))
    t.export(path)
    return t


def build(bat=(77.0, 21.0, 19.0), s3=(63.5, 28.5), amp=(60.0, 40.0, 14.0), chg=(28.0, 17.0), rail=9.0):
    # ---------- inner size ----------
    # floor 1: battery holder along the front | S3 + charger along the back;  floor 2: amplifier only
    IL = max(bat[0] + 2 * CLR + 2 * 1.2 + 2, CLR + s3[0] + 1.8 + CLR + chg[1] + CLR, 4.3 + CLR + amp[0] + 16)
    IW = max(bat[1] + s3[1] + 4 * CLR + 1.5, bat[1] + chg[0] + 4 * CLR + 1.5, amp[1] + 2 * CLR + 4)
    deck_z = max(bat[2], rail + 1.6 + 3.5 + 1.0) + 2.0                      # deck underside (ledge clears the holder)
    DECK = 1.6
    IH = deck_z + DECK + amp[2] + 1.5                                       # inner height (lid underside)
    OL, OW, OH = IL + 2 * WALL, IW + 2 * WALL, FLOOR + IH                  # box without lid

    ox, oy = -WALL, -WALL                                                  # outer corner
    # ---------- box shell ----------
    shell = box(ox, oy, -FLOOR, ox + OL, oy + OW, IH)
    shell -= box(0, 0, 0, IL, IW, IH + 1)
    # corner screw columns (outside the walls -> no space taken from the inside)
    cols = [(x, y) for x in (ox, ox + OL) for y in (oy, oy + OW)]
    for x, y in cols:
        shell += cyl(7.0, -FLOOR, IH, x, y)
        shell -= cyl(1.7, IH - 10, IH + 0.1, x, y)                         # M2 self-tap pilot, 10 mm deep

    # deck ledges on the two long walls (1.5 x 1.5, prints without support)
    shell += box(4, 0, deck_z - 1.5, IL - 4, 1.5, deck_z)
    shell += box(4, IW - 1.5, deck_z - 1.5, IL - 4, IW, deck_z)

    # floor 1, front: battery holder between two end stops
    bx0, by0 = (IL - bat[0]) / 2, CLR
    shell += box(bx0 - 1.2, by0, 0, bx0, by0 + bat[1], 3)
    shell += box(bx0 + bat[0], by0, 0, bx0 + bat[0] + 1.2, by0 + bat[1], 3)
    # floor 1, back-left: ESP32-S3 on 2 rails, USB-C through the left wall
    sx0, sy0 = CLR, IW - CLR - s3[1]
    for y in (sy0 + 1.0, sy0 + s3[1] - 3.0):
        shell += box(sx0 + 4, y, 0, sx0 + s3[0] - 2, y + 2.0, rail)
    shell += box(sx0 + s3[0] + 0.3, sy0 + 4, 0, sx0 + s3[0] + 1.5, sy0 + s3[1] - 4, rail + 4)  # end stop
    usb_z = rail + 1.6 + 1.6
    shell -= rounded_slot_x(12.0, 6.5, -WALL - 1, 0.5, sy0 + s3[1] / 2, usb_z)
    # floor 1, back-right: charger board flat on a 2 mm pad, USB-C through the back wall
    cx0, cy0 = IL - CLR - chg[1], IW - CLR - chg[0]
    shell += box(cx0 + 2, cy0 + 3, 0, cx0 + chg[1] - 2, cy0 + chg[0] - 5, 2.0)                # pad
    shell += box(cx0 - 1.0, cy0 + 2, 0, cx0 - 0.3, cy0 + chg[0] - 4, 4.5)                     # side stop
    shell += box(cx0 + 2, cy0 - 1.0, 0, cx0 + chg[1] - 2, cy0 - 0.3, 4.5)                     # rear stop
    shell -= rounded_slot_y(10.5, 5.0, IW - 0.5, IW + WALL + 1, cx0 + chg[1] / 2, 2.0 + 1.6 + 1.6)
    # vents under the S3 (it is the only part that gets warm)
    for i in range(5):
        x = sx0 + 12 + i * 8
        shell -= box(x, sy0 + 9, -FLOOR - 1, x + 2, sy0 + s3[1] - 9, 0.1)

    # floor 2: piezo cable hole (left wall), power switch (right wall)
    deck_top = deck_z + DECK
    shell -= xcyl(4.6, -WALL - 1, 0.5, IW / 2, deck_top + amp[2] * 0.55)   # piezo cable (3-4 mm shielded)
    sw_y, sw_z = IW / 2, deck_top + 5                                      # SS-12D00 lever slot + body retainer
    shell -= box(IL - 0.5, sw_y - 3.6, sw_z - 1.6, IL + WALL + 1, sw_y + 3.6, sw_z + 1.6)
    shell += box(IL - 4.6, sw_y - 7.5, deck_top, IL - 4.0, sw_y + 7.5, sw_z + 3.0) - \
        box(IL - 4.7, sw_y - 4.4, sw_z - 2.1, IL - 3.9, sw_y + 4.4, sw_z + 2.1)

    # ---------- deck plate ----------
    dL, dW = IL - 2 * 0.3, IW - 2 * 0.3
    deck = box(0.3, 0.3, deck_z, 0.3 + dL, 0.3 + dW, deck_top)
    deck -= box(0.0, 0.0, deck_z - 1, 4.3, IW, deck_top + 1)               # wire gap left (S3, piezo cable)
    deck -= box(IL - 6.0, 0, deck_z - 1, IL, IW, deck_top + 1)             # gap right (switch, battery, charger)
    ax0, ay0 = 4.3 + CLR, (IW - amp[1]) / 2
    fence = box(ax0 - 1.2, ay0 - 1.2, deck_top, ax0 + amp[0] + 1.2, ay0 + amp[1] + 1.2, deck_top + 1.6) - \
        box(ax0 - CLR / 2, ay0 - CLR / 2, deck_top - 0.1, ax0 + amp[0] + CLR / 2, ay0 + amp[1] + CLR / 2, deck_top + 2)
    fence -= box(ax0 + 10, ay0 - 2, deck_top - 0.1, ax0 + amp[0] - 10, ay0 + amp[1] + 2, deck_top + 2)  # finger gaps
    deck += fence
    deck -= box(ax0 + 15, ay0 + 12, deck_z - 1, ax0 + amp[0] - 15, ay0 + amp[1] - 12, deck_top + 1)  # wire pass

    # ---------- lid ----------
    lid = box(ox, oy, IH, ox + OL, oy + OW, IH + LID)
    for x, y in cols:
        lid += cyl(7.0, IH, IH + LID, x, y)
        lid -= cyl(2.4, IH - 1, IH + LID + 1, x, y)
    lid += box(0.3, 0.3, IH - 1.5, IL - 0.3, IW - 0.3, IH) - box(1.5, 1.5, IH - 2, IL - 1.5, IW - 1.5, IH + 0.1)  # lip
    bx = (ax0 + amp[0] + 1.2 + IL - 4.6) / 2
    lid -= cyl(7.2, IH - 2, IH + LID + 1, bx, IW * 0.75)                   # trigger / mark button (6x6 tact)
    for i in range(3):                                                     # small vent slots
        y = IW * 0.2 + i * 5
        lid -= box(bx - 4, y, IH - 3, bx + 4, y + 2, IH + LID + 1)

    info = dict(inner=(round(IL, 1), round(IW, 1), round(IH, 1)),
                outer=(round(OL + 7, 1), round(OW + 7, 1), round(OH + LID, 1)),
                deck_underside=round(deck_z, 1), s3_usb_center_z=round(usb_z, 1))
    return shell, deck, lid, info


def parse(s, n):
    v = tuple(float(t) for t in s.lower().split("x"))
    assert len(v) == n, s
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bat", default="77x21x19", help="1x18650 holder L x W x H")
    p.add_argument("--s3", default="63.5x28.5", help="ESP32-S3 board L x W")
    p.add_argument("--amp", default="60x40x14", help="amplifier board L x W x H (incl. parts)")
    p.add_argument("--chg", default="28x17", help="charger board L x W (USB-C on a short edge)")
    p.add_argument("--rail", type=float, default=9.0, help="S3 rail height (9 = room for pin headers)")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3_pod"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts = build(parse(a.bat, 3), parse(a.s3, 2), parse(a.amp, 3), parse(a.chg, 2), a.rail)
    for name, m in zip(("pod_box", "pod_deck", "pod_lid"), parts[:3]):
        t = save(m, os.path.join(a.out, f"{name}.stl"))
        print(f"{name}.stl  {t.extents.round(1)} mm  watertight={t.is_watertight}  volume={t.volume / 1000:.1f} cm3")
    for k, v in parts[3].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

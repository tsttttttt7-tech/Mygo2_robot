#!/usr/bin/env python3
"""SURAG-style all-in-one wireless puck (ESP32-S3 + your 60x40 amplifier + flat LiPo) -> STL files.

    pip install manifold3d trimesh numpy
    python make_puck.py                                  # default part sizes (measure yours!)
    python make_puck.py --piezo 27 --lipo 48x30x6 --s3 63.5x28.5 --amp 60x40x14 --chg 28x17

Like SURAG (EP 4 417 134, Fig. 5): a round head sits directly on the needle hub through a male Luer stub (4a).
The stub is part of the BASE PLATE (coupling element 4c); the piezo disc is glued brass-down on the base,
right above the stub -> needle vibration goes stub -> base -> piezo with no soft parts in between.
Electronics (4d-4g = amplifier, ADC, MCU, radio) and battery sit above, on 3 stacked trays.

Stack (z = 0 is the top of the base plate):
    base plate + Luer stub     piezo glued in a 0.4 mm pocket on top
    tray 1  (z 3.0)            flat LiPo + charger/5V board (USB-C through the wall)
    tray 2  (z 11.6)           ESP32-S3 board (USB-C through the wall; NO pin headers - solder wires)
    tray 3  (z 21.0)           your 60 x 40 x 14 amplifier
    lid                        3 x M2 screws, 3 pins that clamp the whole stack, hole for the mark button
All trays stand on 3 legs at the same angles, so the lid screws press lid -> trays -> base onto the shell flange.

Parts: puck_shell, puck_base, puck_tray1, puck_tray2, puck_tray3, puck_lid (.stl)
Print: PETG/PLA 0.2 mm, 100 % infill for puck_base (stiff = best vibration transfer), 20 % for the rest.
       base: stub pointing UP;  shell: upright;  trays: flat;  lid: top face down.  No supports needed.
Units mm, origin = puck axis.
"""
import argparse
import math
import os

import numpy as np
import trimesh
from manifold3d import Manifold

SEG = 128
CLR = 0.6


def box(x0, y0, z0, x1, y1, z1):
    return Manifold.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cbox(cx, cy, sx, sy, z0, z1):
    return box(cx - sx / 2, cy - sy / 2, z0, cx + sx / 2, cy + sy / 2, z1)


def cyl(r, z0, z1, x=0.0, y=0.0, r2=None, seg=SEG):
    return Manifold.cylinder(z1 - z0, r, r if r2 is None else r2, seg).translate([x, y, z0])


def polar(r, deg):
    return r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))


def radial_slot(deg, w, h, zc, r0, r1):
    """Rounded slot through the wall at angle deg (w tangential, h vertical), from radius r0 to r1."""
    rr = h / 2
    s = box(r0, -w / 2 + rr, zc - rr, r1, w / 2 - rr, zc + rr)
    for y in (-w / 2 + rr, w / 2 - rr):
        s += Manifold.cylinder(r1 - r0, rr, rr, 48).rotate([0, 90, 0]).translate([r0, y, zc])
    return s.rotate([0, 0, deg])


def save(m, path):
    mesh = m.to_mesh()
    t = trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts), process=False)
    t.export(path)
    return t


def build(piezo=27.0, lipo=(48.0, 30.0, 6.0), s3=(63.5, 28.5), amp=(60.0, 40.0, 14.0), chg=(28.0, 17.0)):
    # ---------- radii ----------
    RI = max(math.hypot(amp[0] / 2, amp[1] / 2), math.hypot(s3[0] / 2, s3[1] / 2)) + 1.1   # inner wall
    WALL = 2.5
    RO = RI + WALL
    RP = RI - 0.3                                   # trays / base plate radius
    T = 1.6                                         # tray thickness
    BASE = 3.0                                      # base plate thickness (z -3 .. 0)
    FL = 2.0                                        # bottom flange of the shell (z -5 .. -3)

    # ---------- heights ----------
    z_t1 = 3.0                                      # tray 1 underside (room for piezo + solder)
    z_l1 = z_t1 + T                                 # LiPo / charger floor
    z_t2 = z_l1 + max(lipo[2], 5.0) + 1.0
    z_l2 = z_t2 + T
    s3_rail = 2.0
    s3_z = z_l2 + s3_rail                           # S3 board underside
    z_t3 = s3_z + 1.6 + 3.5 + 0.5
    z_l3 = z_t3 + T
    z_lid = z_l3 + amp[2] + 1.0                     # lid underside
    LID = 2.5

    # ---------- component boxes (for placement + clash check) ----------
    chg_y1 = math.sqrt((RI - CLR) ** 2 - (chg[1] / 2) ** 2) - 1.0        # charger USB end close to the wall
    chg_box = (-chg[1] / 2, chg_y1 - chg[0], z_l1, chg[1] / 2, chg_y1, z_l1 + 5.0)
    lipo_y1 = chg_box[1] - 2.0
    lipo_box = (-lipo[0] / 2, lipo_y1 - lipo[1], z_l1, lipo[0] / 2, lipo_y1, z_l1 + lipo[2])
    s3_box = (-s3[0] / 2, -s3[1] / 2, s3_z, s3[0] / 2, s3[1] / 2, s3_z + 1.6 + 3.5)   # USB end at -X
    amp_box = (-amp[0] / 2, -amp[1] / 2, z_l3, amp[0] / 2, amp[1] / 2, z_l3 + amp[2])
    piezo_cyl = (piezo / 2, 0.0, 2.5)
    comps = dict(charger=chg_box, lipo=lipo_box, s3=s3_box, amp=amp_box)

    LEG_R, LEG_D = RP - 2.6, 4.0
    LEG_ANG = (60.0, 120.0, 270.0)
    BOSS_R, BOSS_D = RI - 3.0, 6.0
    BOSS_ANG = (0.0, 90.0, 180.0)
    boss_z0 = z_l3 + 2.0                            # bosses only in the amplifier layer (cone underneath)

    # ---------- shell ----------
    shell = cyl(RO, -BASE - FL, z_lid) - cyl(RI, -BASE, z_lid + 1)
    shell -= cyl(RI - 9.0, -BASE - FL - 1, -BASE + 0.01)                 # flange ring, open centre for the stub
    shell -= cyl(RO + 1, -BASE - FL - 1, -BASE - FL + 1.0) - cyl(RO - 1.0, -BASE - FL - 2, -BASE - FL + 2, r2=RO)  # chamfer
    kx, ky = polar(RI - 0.7, 300)
    shell += cbox(0, 0, 1.6, 3.0, -BASE, 0).rotate([0, 0, 300]).translate([kx, ky, 0])   # anti-rotation key
    for a in BOSS_ANG:
        x, y = polar(BOSS_R, a)
        shell += cyl(BOSS_D / 2, boss_z0, z_lid, x, y)
        shell += cyl(0.05, boss_z0 - BOSS_D / 2 - 0.5, boss_z0, x, y, r2=BOSS_D / 2)          # 45 deg corbel
        shell -= cyl(0.85, z_lid - 8, z_lid + 0.1, x, y)                                      # M2 pilot
    shell = shell - (cyl(RO + 5, -50, 80) - cyl(RO, -50, 80))             # trim boss/corbel bits outside
    # USB-C openings, each with an outside recess so the plug reaches the socket
    s3_usb_z = s3_z + 1.6 + 1.6
    shell -= radial_slot(180, 12.0, 6.5, s3_usb_z, RI - 1, RO + 1)
    shell -= radial_slot(180, 13.5, 8.5, s3_usb_z, RO - 2.0, RO + 1)
    chg_usb_z = z_l1 + 1.6 + 1.6
    shell -= radial_slot(90, 10.0, 4.8, chg_usb_z, RI - 1, RO + 1)
    shell -= radial_slot(90, 12.5, 7.0, chg_usb_z, RO - 2.0, RO + 1)
    sw_ang, sw_z = 240.0, z_l3 + 7.0                                       # SS-12D00 slide switch (glue inside)
    shell -= radial_slot(sw_ang, 7.4, 3.4, sw_z, RI - 1, RO + 1)

    # ---------- base plate + Luer stub ----------
    base = cyl(RP, -BASE, 0)
    base -= cyl(piezo / 2 + 0.3, -0.4, 0.1)                                 # piezo pocket (brass glued here)
    base -= cbox(0, 0, 2.6, 3.6, -BASE - 0.1, 0.1).rotate([0, 0, 300]).translate([*polar(RP - 1.0, 300), 0])  # key slot
    base += cyl(5.0, -BASE - FL - 1.5, -BASE)                               # stub root  (through the flange hole)
    luer_top = -BASE - FL - 1.5
    base += cyl(3.925 / 2, luer_top - 7.5, luer_top, r2=4.375 / 2)        # ISO 80369-7 male Luer, 6 % taper

    # ---------- trays ----------
    def tray(z0, leg_to, extras=None, holes=()):
        t = cyl(RP, z0, z0 + T)
        for a in BOSS_ANG:                                                  # notches to pass the lid bosses
            x, y = polar(BOSS_R, a)
            t -= cyl(BOSS_D / 2 + 0.6, z0 - 1, z0 + T + 1, x, y)
        for a in LEG_ANG:
            x, y = polar(LEG_R, a)
            t += cyl(LEG_D / 2, leg_to, z0, x, y)
        for h in holes:
            t -= h
        if extras is not None:
            t += extras
        return t

    wire_slot = lambda z0: cbox(*polar(RP - 5.5, 225), 9.0, 5.0, z0 - 1, z0 + T + 1)          # wire pass
    # tray 1: LiPo + charger locators, centre hole for the piezo wires
    lx0, ly0, _, lx1, ly1, _ = lipo_box
    cx0, cy0, _, cx1, cy1, _ = chg_box
    loc1 = Manifold()
    for (x, y) in ((lx0, ly0), (lx1, ly0), (lx0, ly1 - 6), (lx1, ly1 - 6)):  # 4 corner posts (L-shaped)
        sx = -1 if x == lx0 else 1
        sy = -1 if y == ly0 else 1
        loc1 += cbox(x + sx * (CLR + 0.6), y + sy * 2.0, 1.2, 6.0, z_l1, z_l1 + 2.5)
    loc1 += cbox(cx0 - CLR - 0.6, (cy0 + cy1) / 2 - 3, 1.2, 10.0, z_l1, z_l1 + 2.5)
    loc1 += cbox(cx1 + CLR + 0.6, (cy0 + cy1) / 2 - 3, 1.2, 10.0, z_l1, z_l1 + 2.5)
    loc1 += cbox(0, cy0 - CLR - 0.6, chg[1] - 4, 1.2, z_l1, z_l1 + 2.5)
    loc1 = loc1 ^ cyl(RP - 0.2, z_l1 - 1, z_l1 + 3)                         # keep inside the circle
    tray1 = tray(z_t1, 0.0, loc1, holes=(cyl(5.0, z_t1 - 1, z_l1 + 1),
                                         wire_slot(z_t1)))
    # tray 2: two rails under the S3 long edges + end stop at the antenna end
    sx0, sy0, _, sx1, sy1, _ = s3_box
    loc2 = cbox(0, sy0 + 1.5, s3[0] - 12, 2.0, z_l2, s3_z) + cbox(0, sy1 - 1.5, s3[0] - 12, 2.0, z_l2, s3_z)
    loc2 += cbox(sx1 + CLR + 0.6, 0, 1.2, s3[1] - 8, z_l2, s3_z + 3.0)
    tray2 = tray(z_t2, z_l1, loc2, holes=(wire_slot(z_t2), cbox(0, 0, 30, 10, z_t2 - 1, z_l2 + 1)))
    # tray 3: amplifier corner locators
    ax0, ay0, _, ax1, ay1, _ = amp_box
    loc3 = Manifold()
    for x, y in ((ax0, ay0), (ax1, ay0), (ax0, ay1), (ax1, ay1)):
        sx = -1 if x == ax0 else 1
        sy = -1 if y == ay0 else 1
        loc3 += cbox(x + sx * (CLR + 0.6) - sx * 3, y + sy * (CLR + 0.6), 6.0, 1.2, z_l3, z_l3 + 2.0)
    loc3 = loc3 ^ cyl(RP - 0.2, z_l3 - 1, z_l3 + 3)                         # keep inside the circle
    tray3 = tray(z_t3, z_l2, loc3, holes=(wire_slot(z_t3), cbox(0, 0, 30, 14, z_t3 - 1, z_l3 + 1)))

    # ---------- lid ----------
    lid = cyl(RO, z_lid, z_lid + LID - 0.8) + cyl(RO, z_lid + LID - 0.8, z_lid + LID, r2=RO - 0.8)
    lid += cyl(RP, z_lid - 0.8, z_lid) - cyl(RP - 1.0, z_lid - 1, z_lid + 0.1)               # centring lip
    for a in LEG_ANG:                                                       # clamp pins down to tray 3
        x, y = polar(LEG_R, a)
        lid += cyl(LEG_D / 2, z_l3, z_lid, x, y)
    for a in BOSS_ANG:
        x, y = polar(BOSS_R, a)
        lid -= cyl(1.2, z_lid - 2, z_lid + LID + 1, x, y)
        lid -= cyl(2.1, z_lid + LID - 1.2, z_lid + LID + 1, x, y)          # counterbore for M2 head
        lid -= cyl(BOSS_D / 2 + 0.6, z_lid - 1, z_lid, x, y)                # lip clearance at the bosses
    btn = (-8.0, 26.0)
    lid -= cyl(2.1, z_lid - 1, z_lid + LID + 1, *btn)                       # mark-button actuator hole (6x6 tact)
    lid += cbox(btn[0], btn[1], 9.0, 9.0, z_lid - 3.0, z_lid) - cbox(btn[0], btn[1], 6.4, 6.4, z_lid - 3.1, z_lid + 0.01)

    info = dict(outer_diameter=round(2 * RO, 1), height_without_stub=round(z_lid + LID + BASE + FL, 1),
                stub_length=round(7.5 + 1.5, 1), inner_diameter=round(2 * RI, 1),
                z=dict(tray1=z_t1, tray2=round(z_t2, 1), tray3=round(z_t3, 1), lid=round(z_lid, 1)))
    parts = dict(puck_shell=shell, puck_base=base, puck_tray1=tray1, puck_tray2=tray2, puck_tray3=tray3, puck_lid=lid)
    extra = dict(comps=comps, piezo=piezo_cyl, RI=RI, LEG=(LEG_R, LEG_D, LEG_ANG), btn=btn, sw=(sw_ang, sw_z))
    return parts, info, extra


def clash_check(parts, extra):
    comps = {k: box(*v) for k, v in extra["comps"].items()}
    r, z0, z1 = extra["piezo"]
    comps["piezo"] = cyl(r, z0 - 0.4, z1)
    comps["button"] = cbox(*extra["btn"], 6.0, 6.0, parts["puck_lid"].bounding_box()[2] + 0.8 - 5.0 + 0.8 + 1.4, 99) ^ \
        cbox(*extra["btn"], 6.0, 6.0, 0, 1e3)
    bad = []
    for cn, cm in comps.items():
        for pn, pm in parts.items():
            v = (cm ^ pm).volume()
            if v > 0.01 and not (cn == "button"):
                bad.append((cn, pn, round(v, 2)))
    names = list(parts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v = (parts[names[i]] ^ parts[names[j]]).volume()
            if v > 0.01:
                bad.append((names[i], names[j], round(v, 2)))
    cn = list(comps)
    for i in range(len(cn)):
        for j in range(i + 1, len(cn)):
            v = (comps[cn[i]] ^ comps[cn[j]]).volume()
            if v > 0.01:
                bad.append((cn[i], cn[j], round(v, 2)))
    return bad, comps


def parse(s, n):
    v = tuple(float(t) for t in s.lower().split("x"))
    assert len(v) == n, s
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--piezo", type=float, default=27.0, help="piezo brass diameter")
    p.add_argument("--lipo", default="48x30x6", help="flat LiPo L x W x T")
    p.add_argument("--s3", default="63.5x28.5", help="ESP32-S3 board L x W")
    p.add_argument("--amp", default="60x40x14", help="amplifier board L x W x H")
    p.add_argument("--chg", default="28x17", help="charger board L x W (USB-C on a short edge)")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "surag_puck"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts, info, extra = build(a.piezo, parse(a.lipo, 3), parse(a.s3, 2), parse(a.amp, 3), parse(a.chg, 2))
    for name, m in parts.items():
        t = save(m, os.path.join(a.out, f"{name}.stl"))
        print(f"{name}.stl  {t.extents.round(1)} mm  watertight={t.is_watertight}  volume={t.volume / 1000:.1f} cm3")
    bad, _ = clash_check(parts, extra)
    print("clashes:", bad if bad else "none")
    for k, v in info.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""SURAG-style wireless puck for the ESP32-S3 SuperMini -> STL files.

    pip install manifold3d trimesh numpy
    python make_puck_mini.py                     # default sizes (measure your parts!)
    python make_puck_mini.py --lipo 40x30x6 --amp 60x40x14 --chg 26x17 --s3 22.5x18

Same idea as SURAG (EP 4 417 134, Fig. 5): one round head on the needle hub, everything inside.
  needle -> hub -> male Luer stub -> stiff base plate -> piezo (glued brass-down above the stub)

Only 2 levels thanks to the tiny SuperMini:
  base plate + Luer stub     piezo in a 0.4 mm pocket
  tray 1                     flat LiPo + ESP32-S3 SuperMini + charger board (both USB-C ports through the wall)
  tray 2                     your 60 x 40 x 14 amplifier
  lid                        3 x M2 screws; 3 pins clamp the stack; slide switch in the wall
Power: LiPo -> charger (TP4056 + protection) OUT+ -> switch -> SuperMini 5V pin (its regulator makes 3.3 V).

Parts: pmini_shell, pmini_base, pmini_tray1, pmini_tray2, pmini_lid (.stl)
Print: PETG/PLA 0.2 mm; base 100 % infill, stub up; shell upright; trays flat; lid top-down. No supports.
"""
import argparse
import math
import os

from manifold3d import Manifold

from make_puck import CLR, box, cbox, cyl, polar, radial_slot, save


def rbox(length, width, h0, h1, ang, r_out):
    """Board lying flat, long axis radial at angle `ang`, outer (USB) end at radius r_out."""
    return box(r_out - length, -width / 2, h0, r_out, width / 2, h1).rotate([0, 0, ang])


def build(piezo=27.0, lipo=(40.0, 30.0, 6.0), s3=(22.5, 18.0), amp=(60.0, 40.0, 14.0), chg=(26.0, 17.0)):
    RI = math.hypot(amp[0] / 2, amp[1] / 2) + 1.1          # the amplifier sets the diameter
    WALL = 2.5
    RO, RP = RI + WALL, RI - 0.3
    T, BASE, FL = 1.6, 3.0, 2.0

    z_t1 = 3.0
    z_l1 = z_t1 + T
    z_t2 = z_l1 + max(lipo[2], 5.0) + 1.0
    z_l2 = z_t2 + T
    z_lid = z_l2 + amp[2] + 1.0
    LID = 2.5

    # ---- level 1 layout (angles chosen so nothing touches the legs / each other; checked below)
    S3_ANG, CHG_ANG = 40.0, 120.0
    r_usb = RP - 1.4                                       # board edge with the USB-C, close to the wall
    lipo_y1 = -0.6
    comps = {
        "lipo": box(-lipo[0] / 2, lipo_y1 - lipo[1], z_l1, lipo[0] / 2, lipo_y1, z_l1 + lipo[2]),
        "s3": rbox(s3[0], s3[1], z_l1, z_l1 + 4.5, S3_ANG, r_usb),
        "charger": rbox(chg[0], chg[1], z_l1, z_l1 + 5.0, CHG_ANG, r_usb),
        "amp": box(-amp[0] / 2, -amp[1] / 2, z_l2, amp[0] / 2, amp[1] / 2, z_l2 + amp[2]),
        "piezo": cyl(piezo / 2, -0.4, 2.5),
    }
    LEG_R, LEG_D = RP - 2.6, 4.0
    LEG1 = (75.0, 210.0, 330.0)            # tray legs through level 0/1
    PIN = (60.0, 120.0, 270.0)             # lid pins through the amplifier level
    BOSS_R, BOSS_D, BOSS = RI - 3.0, 6.0, (0.0, 90.0, 180.0)
    boss_z0 = z_l2 + 2.0

    # ---------- shell ----------
    shell = cyl(RO, -BASE - FL, z_lid) - cyl(RI, -BASE, z_lid + 1)
    shell -= cyl(RI - 9.0, -BASE - FL - 1, -BASE + 0.01)                  # flange, open centre for the stub
    shell -= cyl(RO + 1, -BASE - FL - 1, -BASE - FL + 1.0) - cyl(RO - 1.0, -BASE - FL - 2, -BASE - FL + 2, r2=RO)
    kx, ky = polar(RI - 0.7, 300)
    shell += cbox(0, 0, 1.6, 3.0, -BASE, 0).rotate([0, 0, 300]).translate([kx, ky, 0])     # anti-rotation key
    for a in BOSS:
        x, y = polar(BOSS_R, a)
        shell += cyl(BOSS_D / 2, boss_z0, z_lid, x, y)
        shell += cyl(0.05, boss_z0 - BOSS_D / 2 - 0.5, boss_z0, x, y, r2=BOSS_D / 2)       # 45 deg corbel
        shell -= cyl(0.85, z_lid - 8, z_lid + 0.1, x, y)                                     # M2 pilot
    shell = shell - (cyl(RO + 5, -50, 80) - cyl(RO, -50, 80))
    for ang, w, h, zc in ((S3_ANG, 10.0, 4.6, z_l1 + 1.0 + 1.6), (CHG_ANG, 10.0, 4.8, z_l1 + 1.6 + 1.6)):
        shell -= radial_slot(ang, w, h, zc, RI - 1, RO + 1)                 # USB-C opening
        shell -= radial_slot(ang, w + 2.5, h + 2.2, zc, RO - 1.6, RO + 1)   # outside recess for the plug body
    SW_ANG, sw_z = 240.0, z_l2 + 7.0
    shell -= radial_slot(SW_ANG, 7.4, 3.4, sw_z, RI - 1, RO + 1)            # SS-12D00 slide switch

    # ---------- base plate + Luer stub ----------
    base = cyl(RP, -BASE, 0)
    base -= cyl(piezo / 2 + 0.3, -0.4, 0.1)
    base -= cbox(0, 0, 2.6, 3.6, -BASE - 0.1, 0.1).rotate([0, 0, 300]).translate([*polar(RP - 1.0, 300), 0])
    base += cyl(5.0, -BASE - FL - 1.5, -BASE)
    lt = -BASE - FL - 1.5
    base += cyl(3.925 / 2, lt - 7.5, lt, r2=4.375 / 2)                       # ISO 80369-7 male Luer, 6 % taper

    # ---------- trays ----------
    def tray(z0, leg_to, legs, extras=None, holes=()):
        t = cyl(RP, z0, z0 + T)
        for a in BOSS:
            t -= cyl(BOSS_D / 2 + 0.6, z0 - 1, z0 + T + 1, *polar(BOSS_R, a))
        for a in legs:
            t += cyl(LEG_D / 2, leg_to, z0, *polar(LEG_R, a))
        for h in holes:
            t -= h
        if extras is not None:
            t += extras ^ cyl(RP - 0.2, z0, z0 + 10)
        return t


    # tray 1 locators: corner posts for the LiPo, side rails for the two boards
    lx0, ly0, lx1, ly1 = -lipo[0] / 2, lipo_y1 - lipo[1], lipo[0] / 2, lipo_y1
    loc1 = Manifold()
    for x in (lx0 - CLR - 0.6, lx1 + CLR + 0.6):
        loc1 += cbox(x, ly0 + 6, 1.2, 8.0, z_l1, z_l1 + 2.5)
    loc1 += cbox(0, ly0 - CLR - 0.6, 14.0, 1.2, z_l1, z_l1 + 2.5)
    for ang, (L, W) in ((S3_ANG, s3), (CHG_ANG, chg)):
        for side in (-1, 1):                                                # rails along both long edges
            loc1 += box(r_usb - L + 3, side * (W / 2 + CLR) - 0.6, z_l1, r_usb - 3, side * (W / 2 + CLR) + 0.6,
                        z_l1 + 2.0).rotate([0, 0, ang])
        loc1 += box(r_usb - L - CLR - 1.2, -W / 2 + 3, z_l1, r_usb - L - CLR, W / 2 - 3, z_l1 + 2.0).rotate([0, 0, ang])
    wire_slot = lambda z0: cbox(*polar(RP - 5.5, 225), 9.0, 5.0, z0 - 1, z0 + T + 1)
    tray1 = tray(z_t1, 0.0, LEG1, loc1, holes=(cyl(5.0, z_t1 - 1, z_l1 + 1), wire_slot(z_t1)))

    # tray 2: amplifier corner locators
    ax0, ay0, ax1, ay1 = -amp[0] / 2, -amp[1] / 2, amp[0] / 2, amp[1] / 2
    loc2 = Manifold()
    for x, y in ((ax0, ay0), (ax1, ay0), (ax0, ay1), (ax1, ay1)):
        sx, sy = (-1 if x == ax0 else 1), (-1 if y == ay0 else 1)
        loc2 += cbox(x + sx * (CLR + 0.6) - sx * 3, y + sy * (CLR + 0.6), 6.0, 1.2, z_l2, z_l2 + 2.0)
    tray2 = tray(z_t2, z_l1, LEG1, loc2, holes=(wire_slot(z_t2), cbox(0, 0, 30, 14, z_t2 - 1, z_l2 + 1)))

    # ---------- lid ----------
    lid = cyl(RO, z_lid, z_lid + LID - 0.8) + cyl(RO, z_lid + LID - 0.8, z_lid + LID, r2=RO - 0.8)
    lid += cyl(RP, z_lid - 0.8, z_lid) - cyl(RP - 1.0, z_lid - 1, z_lid + 0.1)
    for a in PIN:
        lid += cyl(LEG_D / 2, z_l2, z_lid, *polar(LEG_R, a))
    for a in BOSS:
        x, y = polar(BOSS_R, a)
        lid -= cyl(1.2, z_lid - 2, z_lid + LID + 1, x, y)
        lid -= cyl(2.1, z_lid + LID - 1.2, z_lid + LID + 1, x, y)
        lid -= cyl(BOSS_D / 2 + 0.6, z_lid - 1, z_lid, x, y)

    parts = dict(pmini_shell=shell, pmini_base=base, pmini_tray1=tray1, pmini_tray2=tray2, pmini_lid=lid)
    info = dict(outer_diameter=round(2 * RO, 1), height_without_stub=round(z_lid + LID + BASE + FL, 1),
                stub_length=9.0, z=dict(tray1=z_t1, tray2=round(z_t2, 1), lid=round(z_lid, 1)))
    return parts, comps, info


def clash_check(parts, comps):
    bad = []
    names = list(parts)
    for cn, cm in comps.items():
        for pn, pm in parts.items():
            v = (cm ^ pm).volume()
            if v > 0.01:
                bad.append((cn, pn, round(v, 2)))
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
    return bad


def parse(s, n):
    v = tuple(float(t) for t in s.lower().split("x"))
    assert len(v) == n, s
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--piezo", type=float, default=27.0)
    p.add_argument("--lipo", default="40x30x6", help="flat LiPo L x W x T")
    p.add_argument("--s3", default="22.5x18", help="ESP32-S3 SuperMini L x W (USB-C on a short edge)")
    p.add_argument("--amp", default="60x40x14", help="amplifier board L x W x H")
    p.add_argument("--chg", default="26x17", help="charger board L x W (USB-C on a short edge)")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "surag_puck_mini"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts, comps, info = build(a.piezo, parse(a.lipo, 3), parse(a.s3, 2), parse(a.amp, 3), parse(a.chg, 2))
    for name, m in parts.items():
        t = save(m, os.path.join(a.out, f"{name}.stl"))
        print(f"{name}.stl  {t.extents.round(1)} mm  watertight={t.is_watertight}  volume={t.volume / 1000:.1f} cm3")
    bad = clash_check(parts, comps)
    print("clashes:", bad if bad else "none")
    for k, v in info.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

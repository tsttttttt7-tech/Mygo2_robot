#!/usr/bin/env python3
"""SURAG-style puck, ESP32-S3 SuperMini, SCREW-ON CAP + ISO-dimensioned male Luer lock -> STL files.

    pip install manifold3d trimesh numpy
    python make_puck_screw.py                     # default sizes (measure your parts!)

Stack (every part prints WITHOUT supports):
  base      Luer-lock stub (6 % taper + double-start lock collar) + plate; piezo glued flat inside a 0.3 mm centring groove
  tray 1    stands on 4 feet on the base; flat LiPo + ESP32-S3 SuperMini + charger on top (foam tape)
  tray 2    stands on 4 legs on tray 1; your 60 x 40 amplifier hangs UNDER it (foam tape + zip tie)
  cap       screws onto the shell (outside thread, 3 mm pitch, 45 deg flanks) and clamps tray 2 -> tray 1 -> base
  shell     body; key rib stops the stack turning while you screw the cap; 2 USB-C openings; switch slot

Male Luer lock (ISO 80369-7 / ISO 594-2 values):
  6 % taper, 7.5 mm long, tip dia 3.96 mm (spec 3.925-3.990), taper sticks out 2.1 mm past the collar
  lock collar: double-start right-hand thread, pitch 2.5 mm (lead 5 mm), crest dia 7.0 / root dia 8.0 mm
  printed: collar thread +0.15 mm radial clearance (FDM holes print small), lead-in chamfer
Print the Luer test pieces FIRST (luer_test_*.stl, tip 3.90 / 3.96 / 4.02 mm = 1 / 2 / 3 notches) and use the
--luer-tip value of the one that fits your needle hubs best.
"""
import argparse
import math
import os

import numpy as np
from manifold3d import CrossSection, Manifold

from make_puck import box, cbox, cyl, polar, radial_slot, save

SEG = 160
CLR = 0.6


def trap_wave(u, depth_frac, top_frac):
    """Trapezoid wave 0..1 over one pitch: rising flank, top (1), falling flank, bottom (0)."""
    u = u % 1.0
    f = depth_frac
    if u < f:
        return u / f
    if u < f + top_frac:
        return 1.0
    if u < 2 * f + top_frac:
        return 1.0 - (u - f - top_frac) / f
    return 0.0


def thread_solid(r0, depth, pitch, starts, z0, z1, top_frac, n=360):
    """Solid of revolution whose radius is r0 + depth * trapezoid(helix): a right-hand thread body.
    45 deg flanks when the flank fraction = depth / pitch."""
    lead = pitch * starts
    fr = depth / pitch
    pts = []
    for k in range(n):
        th = 2 * math.pi * k / n
        u = (th / (2 * math.pi)) * starts               # position along one pitch at z = 0
        r = r0 + depth * trap_wave(u, fr, top_frac)
        pts.append((r * math.cos(th), r * math.sin(th)))
    h = z1 - z0
    twist = 360.0 * h / lead
    m = Manifold.extrude(CrossSection([pts]), h, n_divisions=max(8, int(abs(twist) / 4)), twist_degrees=twist)
    return m.translate([0, 0, z0])


def keep_solid(m, min_vol=1.0):
    """Drop zero-volume slivers that boolean operations can leave behind."""
    keep = [c for c in m.decompose() if c.volume() > min_vol]
    out = keep[0]
    for c in keep[1:]:
        out += c
    return out


def rbox(length, width, h0, h1, ang, r_out):
    return box(r_out - length, -width / 2, h0, r_out, width / 2, h1).rotate([0, 0, ang])


def luer_stub(z_face, tip=3.96, flange_r=6.0, flange_top=None):
    """Male Luer lock pointing DOWN (-z) from z_face. Returns the stub solid (union with the part above)."""
    TAPER_L, COLLAR_L = 7.5, 7.5 - 2.1
    stub = Manifold()
    if flange_top is not None:
        stub += cyl(flange_r, z_face, flange_top)
    # taper: tip at z_face - 7.5 (dia `tip`), base at z_face (dia tip + 0.45)
    stub += cyl(tip / 2, z_face - TAPER_L, z_face + 0.01, r2=(tip + 0.06 * TAPER_L) / 2)
    # collar with internal double-start thread (crest 7.0 / root 8.0) + 0.15 mm clearance
    c0, c1 = z_face - COLLAR_L, z_face
    collar = cyl(5.5, c0, c1)
    cr, rt = 3.5 + 0.15, 4.0 + 0.15
    groove = thread_solid(cr, rt - cr, 2.5, 2, c0 - 0.5, c1 + 0.01, top_frac=0.36, n=240)
    collar -= groove
    collar -= cyl(cr + 0.6, c0 - 0.01, c0 + 0.6, r2=cr)                    # lead-in chamfer at the mouth
    collar -= cyl(cr, c0 - 1, c1 + 0.01)                                     # bore = crest
    stub += collar
    return stub, dict(collar_end=c0, tip_z=z_face - TAPER_L)


def build(piezo=27.0, lipo=(40.0, 30.0, 6.0), s3=(22.5, 18.0), amp=(60.0, 40.0, 14.0), chg=(26.0, 17.0),
          luer_tip=3.96):
    RI = math.hypot(amp[0] / 2, amp[1] / 2) + 1.1
    RP = RI - 0.3
    T, BASE, FL = 1.6, 3.0, 2.0
    # thread on the outside of the shell top
    PITCH, DEPTH, TCLR, CORE, SKIRT, HT = 3.0, 1.2, 0.3, 1.2, 1.8, 7.0
    r0 = RI + CORE                                  # male thread root
    RO = r0 + DEPTH + TCLR + SKIRT                  # outer radius of body and cap (flush)

    z_t1 = 3.0
    z_l1 = z_t1 + T
    z_t2 = z_l1 + max(lipo[2], 5.0) + 1.0 + amp[2]   # amplifier hangs under tray 2
    z_top = z_t2 + T                                 # shell rim = cap underside
    CAP = 2.5

    S3_ANG, CHG_ANG, KEY_ANG, SW_ANG = 40.0, 120.0, 315.0, 240.0
    LEGS = (5.0, 90.0, 175.0, 270.0)
    LEG_R, LEG_D = RP - 2.6, 4.0
    r_usb = RP - 1.4
    lipo_y1 = -0.6
    comps = {
        "lipo": box(-lipo[0] / 2, lipo_y1 - lipo[1], z_l1, lipo[0] / 2, lipo_y1, z_l1 + lipo[2]),
        "s3": rbox(s3[0], s3[1], z_l1, z_l1 + 4.5, S3_ANG, r_usb),
        "charger": rbox(chg[0], chg[1], z_l1, z_l1 + 5.0, CHG_ANG, r_usb),
        "amp": box(-amp[0] / 2, -amp[1] / 2, z_t2 - amp[2], amp[0] / 2, amp[1] / 2, z_t2),
        "piezo": cyl(piezo / 2, 0.0, 2.5),
    }

    # ---------------- shell ----------------
    zb = -BASE - FL
    zt0 = z_top - HT                                 # start of the thread zone
    shell = cyl(RO, zb, zt0 - 0.5) + cyl(r0, zt0 - 0.6, z_top)
    shell += thread_solid(r0 - 0.01, DEPTH, PITCH, 1, zt0, z_top - 0.4, top_frac=0.1)
    shell += cyl(r0 + DEPTH, zt0 - 0.5, zt0 + 0.01, r2=r0)                 # 45 deg run-out under the thread
    shell -= cyl(RI, -BASE, z_top + 1)
    shell -= cyl(RI - 9.0, zb - 1, -BASE + 0.01)                              # flange, open centre for the stub
    shell -= cyl(RO + 1, zb - 1, zb + 0.8) - cyl(RO - 0.8, zb - 1, zb + 0.8, r2=RO)            # bottom chamfer
    shell -= cyl(r0 + DEPTH + 1, z_top - 0.4, z_top + 1) - cyl(r0 + DEPTH - 0.6, z_top - 0.4, z_top + 1, r2=r0 - 0.2)
    shell += cbox(0, 0, 1.4, 3.0, -BASE, z_top - 0.2).translate([RI - 0.6, 0, 0]).rotate([0, 0, KEY_ANG])  # key rib
    wall = RO - RI
    for ang, w, h, zc in ((S3_ANG, 10.0, 4.6, z_l1 + 1.0 + 1.6), (CHG_ANG, 10.0, 4.8, z_l1 + 1.6 + 1.6)):
        shell -= radial_slot(ang, w, h, zc, RI - 1, RO + 1)                               # USB-C
        shell -= radial_slot(ang, 13.0, 7.5, zc, RI + 1.3, RO + 1)                        # plug-body recess
    sw_z = z_l1 + lipo[2] + 4.0
    shell -= radial_slot(SW_ANG, 7.4, 3.4, sw_z, RI - 1, RO + 1)                          # SS-12D00 lever
    shell -= radial_slot(SW_ANG, 10.0, 6.0, sw_z, RI + 1.3, RO + 1)                       # outside recess

    # ---------------- cap ----------------
    cap = cyl(RO, z_top, z_top + CAP - 0.8) + cyl(RO, z_top + CAP - 0.8, z_top + CAP, r2=RO - 0.8)
    skirt = cyl(RO, zt0 - 0.2, z_top + 0.01) - thread_solid(r0 + TCLR - 0.01, DEPTH, PITCH, 1, zt0 - PITCH, z_top + 0.02,   # same phase as the shell thread
                                                           
                                                            top_frac=0.1)
    skirt -= cyl(r0 + TCLR, zt0 - 1, z_top + 0.1)
    skirt -= cyl(r0 + DEPTH + TCLR + 0.6, zt0 - 0.21, zt0 + 0.6, r2=r0 + DEPTH + TCLR)    # lead-in chamfer
    cap += skirt
    for k in range(48):                                                                    # grip knurl
        cap -= cbox(RO, 0, 1.2, 1.0, zt0 - 1, z_top + CAP - 0.8).rotate([0, 0, k * 7.5])

    # ---------------- base + Luer lock ----------------
    base = cyl(RP, -BASE, 0)
    base -= cyl(piezo / 2 + 1.1, -0.3, 0.1) - cyl(piezo / 2 + 0.3, -0.5, 0.2)    # centring groove; piezo face prints flat on the bed
    base -= cbox(0, 0, 2.2, 3.6, -BASE - 1, 1).translate([RP - 0.8, 0, 0]).rotate([0, 0, KEY_ANG])
    stub, linfo = luer_stub(zb - 1.0, tip=luer_tip, flange_r=6.0, flange_top=-BASE)
    base += stub

    # ---------------- trays ----------------
    def tray(z0, foot_to, holes=()):
        t = cyl(RP, z0, z0 + T)
        t -= cbox(0, 0, 2.2, 3.6, z0 - 1, z0 + T + 1).translate([RP - 0.8, 0, 0]).rotate([0, 0, KEY_ANG])
        for a in LEGS:
            t += cyl(LEG_D / 2, foot_to, z0 + 0.01, *polar(LEG_R, a))
        for h in holes:
            t -= h
        return t

    tray1 = tray(z_t1, 0.0, holes=(cyl(5.0, z_t1 - 1, z_l1 + 1), cbox(*polar(RP - 5.5, 225), 9.0, 5.0, z_t1 - 1, z_l1 + 1)))
    zip_slots = [cbox(x, y, 4.0, 1.8, z_t2 - 1, z_top + 1) for x in (-amp[0] / 2 + 8, amp[0] / 2 - 8)
                 for y in (-amp[1] / 2 - 2.2, amp[1] / 2 + 2.2)]
    # tray 2 sits 0.3 mm high: the cap presses it down 0.3 mm (preload, no rattling)
    tray2 = tray(z_t2 + 0.3, z_l1, holes=zip_slots + [cbox(0, 0, 24, 12, z_t2 - 1, z_top + 1)])

    shell, cap, base, tray1, tray2 = (keep_solid(m) for m in (shell, cap, base, tray1, tray2))
    parts = dict(ps_shell=shell, ps_base=base, ps_tray1=tray1, ps_tray2=tray2, ps_cap=cap)
    info = dict(outer_diameter=round(2 * RO, 1), height_without_stub=round(z_top + CAP - zb, 1),
                stub_below_case=round(zb - linfo["tip_z"], 1), thread=f"M{2 * (r0 + DEPTH):.1f} x {PITCH} (45 deg)",
                z=dict(tray1=z_t1, tray2=round(z_t2, 1), rim=round(z_top, 1)))
    expected = {("ps_tray2", "ps_cap")}                                                     # 0.3 mm preload
    return parts, comps, info, expected


def luer_test(tip):
    """Small coupon: 16 mm disc + the real stub geometry; notches mark the tip size."""
    disc = cyl(8.0, 0, 2.0)
    stub, _ = luer_stub(0.0, tip=tip, flange_r=6.0, flange_top=None)
    m = disc + stub.mirror([0, 0, 1]).translate([0, 0, 2.0])    # print disc on the bed, stub pointing up
    n = {3.90: 1, 3.96: 2, 4.02: 3}[round(tip, 2)]
    for k in range(n):
        m -= cbox(8.0, 0, 1.6, 1.2, -1, 3).rotate([0, 0, 90 + k * 20])
    return m


def clash_check(parts, comps, expected):
    bad = []
    names = list(parts)
    for cn, cm in comps.items():
        for pn, pm in parts.items():
            v = (cm ^ pm).volume()
            if v > 0.01:
                bad.append((cn, pn, round(v, 2)))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if (names[i], names[j]) in expected or (names[j], names[i]) in expected:
                continue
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
    p.add_argument("--lipo", default="40x30x6")
    p.add_argument("--s3", default="22.5x18")
    p.add_argument("--amp", default="60x40x14")
    p.add_argument("--chg", default="26x17")
    p.add_argument("--luer-tip", type=float, default=3.96, help="male taper tip diameter (from the test pieces)")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "surag_puck_screw"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts, comps, info, expected = build(a.piezo, parse(a.lipo, 3), parse(a.s3, 2), parse(a.amp, 3), parse(a.chg, 2),
                                         a.luer_tip)
    for name, m in parts.items():
        t = save(m, os.path.join(a.out, f"{name}.stl"))
        print(f"{name}.stl  {t.extents.round(2)} mm  watertight={t.is_watertight}  volume={t.volume / 1000:.1f} cm3")
    for tip in (3.90, 3.96, 4.02):
        t = save(luer_test(tip), os.path.join(a.out, f"luer_test_{tip:.2f}.stl"))
        print(f"luer_test_{tip:.2f}.stl  {t.extents.round(2)}  watertight={t.is_watertight}")
    bad = clash_check(parts, comps, expected)
    print("clashes:", bad if bad else "none")
    for k, v in info.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

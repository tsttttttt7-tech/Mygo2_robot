#!/usr/bin/env python3
"""Plan A V2: the user's Plan A tube (FreeCAD "Plan_A_Compact_V1"), rebuilt as a printable, SURAG-style sensor
with the bought parts, a screw-on cap and an ISO-dimensioned male Luer LOCK.

    python make_tube_screw.py           # default part sizes (measure yours!)  -> plan_a_v2/*.stl

Kept from Plan A: upright 60 x 40 amplifier board in edge rails, battery behind it, removable carrier,
piezo bonded flat to the front plate, Luer on the front.
Changed (see plan_a_v2/README.md for the reasons):
  * Luer-lock thread: lead 5.0 mm, double start (Plan A had a 1.85 mm pitch, which a real hub cannot screw into)
  * separate stiff 3 mm base disc (prints stub-up, the piezo face prints flat on the bed)
  * 27 mm piezo (yours), not 50 mm
  * ESP32-S3 SuperMini + TP4056 charger, no MT3608 boost (the SuperMini runs from the LiPo directly)
  * LiPo 40 x 30 x 6 (yours)
  * screw-on knurled cap (M66 x 3) instead of 3 x M2 screws; USB-C openings in the side wall

Every part prints without supports.
"""
import argparse
import math
import os

from make_puck import box, cbox, cyl, save
from make_puck_screw import clash_check, keep_solid, luer_stub, luer_test, parse, thread_solid


def rslot(deg, w, h, zc, r0, r1, dy=0.0):
    """Rectangular hole through the wall: w tangential, h vertical, centre offset dy (tangential), angle deg."""
    return box(r0, dy - w / 2, zc - h / 2, r1, dy + w / 2, zc + h / 2).rotate([0, 0, deg])


def build(piezo=27.0, lipo=(40.0, 30.0, 6.0), s3=(22.5, 18.0, 4.5), amp=(60.0, 40.0, 14.0), chg=(26.0, 17.0, 5.0),
          luer_tip=3.96):
    AH, AW, AD = amp                                 # amplifier height (upright), width, depth incl. parts
    RI = 29.0                                        # inner radius (Plan A: 58 mm bore)
    RP = RI - 0.3                                    # carrier / base radius
    BASE, FL = 3.0, 2.0
    PITCH, DEPTH, TCLR, CORE, SKIRT, HT = 3.0, 1.2, 0.3, 1.2, 1.8, 7.0     # same cap thread as the tested puck
    r0 = RI + CORE
    RO = r0 + DEPTH + TCLR + SKIRT
    CAP = 2.5
    KEY_ANG = 90.0                                   # key rib (in front of the amplifier)

    # --- carrier layout (top view): amp board in +y, spine at y = -2..-3.2, LiPo + modules behind it in -y
    RING = 2.0                                       # carrier ring thickness (sits on the base)
    BY0 = 0.3                                        # amp PCB front face... PCB at y = BY0..BY0+1.6, parts towards +y
    SP0, SP1 = -3.2, -2.0                            # spine plate
    TAPE = 0.2
    z_amp0 = RING + 0.3
    z_amp1 = z_amp0 + AH
    z_top = z_amp1 + 1.2                             # shell rim = cap underside
    z_mod0 = z_amp0 + lipo[1] + 2.0                  # modules sit above the LiPo
    yb = SP0 - TAPE                                  # back faces of LiPo / modules
    comps = {
        "amp_pcb": box(-AW / 2, BY0, z_amp0, AW / 2, BY0 + 1.6, z_amp1),
        "amp_parts": box(-AW / 2 + 1.5, BY0 + 1.6, z_amp0, AW / 2 - 1.5, BY0 + AD, z_amp1),   # keep 1.5 mm edges free
        "lipo": box(-lipo[0] / 2, yb - lipo[2], z_amp0, lipo[0] / 2, yb, z_amp0 + lipo[1]),
        "piezo": cyl(piezo / 2, 0.0, 0.6),
    }
    xs3 = -(RI - 1.4)                                # SuperMini USB end, against the wall at 180 deg
    comps["s3"] = box(xs3, yb - s3[2], z_mod0, xs3 + s3[0], yb, z_mod0 + s3[1])
    xch = RI - 1.4                                   # charger USB end, against the wall at 0 deg
    comps["charger"] = box(xch - chg[0], yb - chg[2], z_mod0, xch, yb, z_mod0 + chg[1])
    usb_y = yb - 2.8                                 # USB-C centre (board 1.2 + half of the 3.2 mm socket)
    sw_z = z_top - 7.0 - 5.0                         # below the cap skirt
    comps["switch"] = cbox(0, -(RI - 2.6), 8.8, 3.8, sw_z - 1.8, sw_z + 1.8)            # SS-12D00 body

    # ---------------- shell ----------------
    zb = -BASE - FL
    zt0 = z_top - HT
    shell = cyl(RO, zb, zt0 - 0.5) + cyl(r0, zt0 - 0.6, z_top)
    shell += thread_solid(r0 - 0.01, DEPTH, PITCH, 1, zt0, z_top - 0.4, top_frac=0.1)
    shell += cyl(r0 + DEPTH, zt0 - 0.5, zt0 + 0.01, r2=r0)
    shell -= cyl(RI, -BASE, z_top + 1)
    shell -= cyl(RI - 9.0, zb - 1, -BASE + 0.01)                              # flange, open centre for the stub
    shell -= cyl(RO + 1, zb - 1, zb + 0.8) - cyl(RO - 0.8, zb - 1, zb + 0.8, r2=RO)
    shell -= cyl(r0 + DEPTH + 1, z_top - 0.4, z_top + 1) - cyl(r0 + DEPTH - 0.6, z_top - 0.4, z_top + 1, r2=r0 - 0.2)
    shell += cbox(0, 0, 1.4, 3.0, -BASE, z_top - 0.2).translate([RI - 0.6, 0, 0]).rotate([0, 0, KEY_ANG])
    # USB-C: plug face is 8.9 (vertical) x 3.2 (tangential) because the boards stand upright
    s3_zc = z_mod0 + s3[1] / 2
    ch_zc = z_mod0 + chg[1] / 2
    shell -= rslot(180, 5.0, 10.6, s3_zc, RI - 2, RO + 1, dy=-usb_y)
    shell -= rslot(180, 8.0, 13.5, s3_zc, RI + 1.3, RO + 1, dy=-usb_y)          # plug-body recess
    shell -= rslot(0, 5.4, 10.6, ch_zc, RI - 2, RO + 1, dy=usb_y)
    shell -= rslot(0, 8.0, 13.5, ch_zc, RI + 1.3, RO + 1, dy=usb_y)
    shell -= rslot(270, 7.4, 3.4, sw_z, RI - 1, RO + 1)                         # switch lever
    shell -= rslot(270, 10.0, 6.0, sw_z, RI + 1.3, RO + 1)

    # ---------------- cap ----------------
    cap = cyl(RO, z_top, z_top + CAP - 0.8) + cyl(RO, z_top + CAP - 0.8, z_top + CAP, r2=RO - 0.8)
    skirt = cyl(RO, zt0 - 0.2, z_top + 0.01) - thread_solid(r0 + TCLR - 0.01, DEPTH, PITCH, 1, zt0 - PITCH,
                                                            z_top + 0.02, top_frac=0.1)
    skirt -= cyl(r0 + TCLR, zt0 - 1, z_top + 0.1)
    skirt -= cyl(r0 + DEPTH + TCLR + 0.6, zt0 - 0.21, zt0 + 0.6, r2=r0 + DEPTH + TCLR)
    cap += skirt
    for k in range(40):
        cap -= cbox(RO, 0, 1.2, 1.0, zt0 - 1, z_top + CAP - 0.8).rotate([0, 0, k * 9.0])

    # ---------------- base + Luer lock ----------------
    key_notch = cbox(0, 0, 2.2, 3.6, -50, 200).translate([RP - 0.8, 0, 0]).rotate([0, 0, KEY_ANG])
    base = cyl(RP, -BASE, 0)
    base -= cyl(piezo / 2 + 1.1, -0.3, 0.1) - cyl(piezo / 2 + 0.3, -0.5, 0.2)
    base -= key_notch
    stub, linfo = luer_stub(zb - 1.0, tip=luer_tip, flange_r=6.0, flange_top=-BASE)
    base += stub

    # ---------------- carrier: ring + 2 edge rails + spine (Plan A's frame/rails/battery wall in one part) ------
    top = z_top + 0.3                                # 0.3 mm preload under the cap
    car = cyl(RP, 0, RING) - cyl(piezo / 2 + 2.0, -1, RING + 1)
    hc = math.sqrt(RP ** 2 - SP0 ** 2) - 0.6         # half chord of the spine
    spine = box(-hc, SP0, 0, hc, SP1, z_amp1)
    spine -= cbox(0, (SP0 + SP1) / 2, 12.0, 5, z_amp1 - 10, z_amp1 + 1)                # wire window, top
    spine -= cbox(0, (SP0 + SP1) / 2, 6.0, 5, z_mod0 + 2, z_mod0 + 12)                   # module wires
    car += spine
    car -= cyl(piezo / 2 + 1.0, -1, RING + 0.8)                                            # clear the piezo
    a = piezo / 2 + 1.5                                                                     # 45 deg pointed arch in the
    car -= box(-a / math.sqrt(2), SP0 - 1, -a / math.sqrt(2), a / math.sqrt(2), SP1 + 1,    # spine: prints without a
               a / math.sqrt(2)).rotate([0, 45, 0])                                          # long bridge
    for sx in (-1, 1):
        rail = box(AW / 2 - 1.2, SP0, 0, AW / 2 + 3.0, BY0 + 1.6 + 1.6, top)
        rail -= box(AW / 2 - 1.3, BY0 - 0.2, z_amp0 - 0.2, AW / 2 + 0.5, BY0 + 1.6 + 0.2, top + 1)   # PCB slot
        car += rail if sx > 0 else rail.mirror([1, 0, 0])
    car -= key_notch
    car = car ^ cyl(RP, -1, top + 1)                 # trim to the bore

    shell, cap, base, car = (keep_solid(m) for m in (shell, cap, base, car))
    parts = dict(pa_shell=shell, pa_base=base, pa_carrier=car, pa_cap=cap)
    info = dict(outer_diameter=round(2 * RO, 1), height_without_stub=round(z_top + CAP - zb, 1),
                stub_below_case=round(zb - linfo["tip_z"], 1), thread=f"M{2 * (r0 + DEPTH):.1f} x {PITCH}",
                z=dict(amp=(round(z_amp0, 1), round(z_amp1, 1)), modules=round(z_mod0, 1), rim=round(z_top, 1)),
                usb_centre=dict(s3=round(s3_zc, 1), charger=round(ch_zc, 1), y=round(usb_y, 1)))
    expected = {("pa_carrier", "pa_cap")}
    return parts, comps, info, expected


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--piezo", type=float, default=27.0)
    p.add_argument("--lipo", default="40x30x6", help="width x height x thickness")
    p.add_argument("--s3", default="22.5x18x4.5", help="length x width x thickness incl. USB socket")
    p.add_argument("--amp", default="60x40x14", help="height x width x depth incl. parts")
    p.add_argument("--chg", default="26x17x5")
    p.add_argument("--luer-tip", type=float, default=3.96)
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plan_a_v2"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts, comps, info, expected = build(a.piezo, parse(a.lipo, 3), parse(a.s3, 3), parse(a.amp, 3),
                                         parse(a.chg, 3), a.luer_tip)
    for name, m in parts.items():
        t = save(m, os.path.join(a.out, f"{name}.stl"))
        print(f"{name}.stl  {t.extents.round(2)} mm  watertight={t.is_watertight}  volume={t.volume / 1000:.1f} cm3")
    for tip in (3.90, 3.96, 4.02):
        save(luer_test(tip), os.path.join(a.out, f"luer_test_{tip:.2f}.stl"))
    os.makedirs(os.path.join(a.out, "_parts"), exist_ok=True)
    for n, m in comps.items():
        save(m, os.path.join(a.out, "_parts", f"c_{n}.stl"))
    bad = clash_check(parts, comps, expected)
    print("clashes:", bad if bad else "none")
    for k, v in info.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

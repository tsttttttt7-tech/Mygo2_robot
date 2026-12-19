# FreeCAD 1.0 script (run with freecadcmd):  builds the needle-sensor housing + STLs
#
#   freecadcmd -c "exec(open('build_wireless_sensor.py').read())"     -> Wireless_Sensor_V1.FCStd
#   freecadcmd -c "exec(open('build_wire_sensor.py').read())"         -> Wire_Sensor_V1.FCStd
#
# The two scripts are the same file except for the VARIANT line below:
#   wireless : LiPo + TP4056 charger + slide switch + SuperMini (runs on battery)
#   wire     : SuperMini only, powered and read over the USB-C cable (no battery, no charger, no switch);
#              the SuperMini sits in the middle and the case is 1.9 mm lower
#
# Small SURAG-style sensor, ESP32-S3 SuperMini.  Only TWO casing parts:
#   1. Body = case + male Luer LOCK in one piece (the Luer sits in a socket in the floor, so nothing sticks out
#      and the whole body prints upright with no supports)
#   2. Cap  = screws INTO the body (internal thread at the rim) and clamps the whole stack through foam.
#      Three caps share the same thread plug, so any of them fits the same body:
#        Cap_Normal  - plain knurled cap
#        Cap_JAKA    - bolts to a JAKA Zu tool flange (ISO 9409-1-50-4-M6: 4 x M6 on PCD 50 + 6 mm dowel pin)
#        Cap_Grip    - handle for inserting the needle by hand
# Stack (bottom -> top): Luer socket + pedestal with the 50 mm piezo glued on it -> amplifier board (parts hang
# down over the piezo) on 4 corbels -> LiPo / SuperMini / charger lying on the back of the amp board, their outer
# ends in push-fit cradles that stand on the floor outside the piezo -> foam pad -> cap.
# Push-fit: every board drops into its own pocket and is gripped by small vertical CRUSH RIBS (0.3 mm squeeze),
# so it snaps tight by hand - no screws, no glue (only the piezo is glued, for sound coupling).
import math
import os

import FreeCAD as App
import Part
from FreeCAD import Vector as V

VARIANT = "wireless"          # "wireless" or "wire"
WIRED = VARIANT == "wire"
NAME = "Wire_Sensor_V1" if WIRED else "Wireless_Sensor_V1"
PFX = "wire" if WIRED else "wireless"

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
OUT = os.environ.get("MP_OUT", HERE)

# ---------------------------------------------------------------- parameters (mm)
P = dict(
    RI=37.5,          # bore (amplifier diagonal 72.1 mm must fit)
    RO=40.0,          # outside radius  -> diameter 80
    FLOOR=2.0,
    BOSS_H=9.0,       # piezo pedestal above the Luer socket (radius = piezo radius + lip)
    PIEZO_D=50.0, PIEZO_T=0.55, PIEZO_CER=0.74,   # 50 mm brass disc, ceramic ~37 mm
    LIPO=(40.0, 30.0, 6.0), S3=(25.0, 18.2, 4.1), CHG=(26.0, 17.0, 5.0), AMP=(60.0, 40.0, 14.0),
    AMP_GAP=2.0,      # free space between the piezo (+ solder blobs) and the lowest amp part
    TAPE=1.0,         # foam tape between amp board back and LiPo / SuperMini / charger
    FOAM=1.6,         # foam pad between the LiPo and the cap
    RC=37.0, RR=38.0, PITCH=2.5, TCLR=0.3, THREAD_H=5.0,  # cap thread (female crest/root in the body)
    CAP_T=3.0,
    FLANGE_D=63.0, FLANGE_PCD=50.0, FLANGE_H=10.0,   # JAKA Zu / ISO 9409-1-50-4-M6 adapter boss
    GRIP_L=72.0,                                     # handle length above the flare
    LUER_TIP=3.96,
)
RI, RO = P["RI"], P["RO"]
BOSS_R = P["PIEZO_D"] / 2 + 1.0              # pedestal carries the whole disc + a 0.75 mm centring lip
Z_PIEZO = P["BOSS_H"] + P["PIEZO_T"]
AMP_Z0 = Z_PIEZO + P["AMP_GAP"]              # bottom of the parts that hang under the amplifier board
AMP_Z1 = AMP_Z0 + P["AMP"][2]                # top (back) of the amplifier board
BOARD_Z0 = AMP_Z1 - 1.6
Z_DECK = AMP_Z1 + P["TAPE"]                  # LiPo / SuperMini / charger bottom
DECK_T = P["S3"][2] if WIRED else max(P["LIPO"][2], P["S3"][2], P["CHG"][2])
Z_PRESS = Z_DECK + DECK_T + P["FOAM"]        # cap underside
Z_RIM = Z_PRESS + P["THREAD_H"]              # body rim = cap disc underside
Z_TOP = Z_RIM + P["CAP_T"]


def cyl(r, z0, z1, x=0.0, y=0.0):
    return Part.makeCylinder(r, z1 - z0, V(x, y, z0))


def cone(r0, r1, z0, z1):
    return Part.makeCone(r0, r1, z1 - z0, V(0, 0, z0))


def box(x0, y0, z0, x1, y1, z1):
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))


def rotz(s, deg):
    s = s.copy()
    s.rotate(V(0, 0, 0), V(0, 0, 1), deg)
    return s


def movez(s, dz):
    s = s.copy()
    s.translate(V(0, 0, dz))
    return s


def rbox(length, width, z0, z1, ang, r_out):
    """Box lying radially at angle ang, outer end at r_out."""
    return rotz(box(r_out - length, -width / 2, z0, r_out, width / 2, z1), ang)


def helix_sweep(prof_rz, lead, z0, z1, start_deg=0.0):
    """Sweep a closed (r, z) profile along a right-hand helix -> thread / groove solid."""
    h = z1 - z0
    r_ref = sum(p[0] for p in prof_rz) / len(prof_rz)
    helix = Part.makeHelix(lead, h, r_ref)
    pts = [V(r, 0, z) for r, z in prof_rz] + [V(prof_rz[0][0], 0, prof_rz[0][1])]
    prof = Part.makePolygon(pts)
    sweep = Part.Wire(helix).makePipeShell([prof], True, True)
    sweep = Part.Solid(sweep) if sweep.ShapeType != "Solid" else sweep
    return rotz(movez(sweep, z0), start_deg)


def clean(s):
    s = s.removeSplitter()
    return s


# ---------------------------------------------------------------- Luer lock socket (ISO 80369-7 male, printed)
def luer_socket():
    """Returns (cut, add): cut = cavity in the boss, add = the 6 % taper standing in it. Opening faces -z at z = 0."""
    TL = 7.5
    cr, rt = 3.5 + 0.15, 4.0 + 0.15            # thread crest / root radius, +0.15 mm print clearance
    cut = cyl(cr, -1, TL)
    # groove profile per start: 1.9 mm wide at the crest, 0.9 mm at the root (45 deg flanks), lead 5 mm, 2 starts
    prof = [(cr - 0.3, -1.15), (cr, -0.95), (rt, -0.45), (rt, 0.45), (cr, 0.95), (cr - 0.3, 1.15)]
    for st in (0.0, 180.0):
        g = helix_sweep(prof, 5.0, -3.0, TL + 1.0, st)
        cut = cut.fuse(g.common(cyl(rt + 0.5, -1, TL - 0.6)))
    cut = cut.fuse(cone(cr + 0.6, cr, -0.01, 0.6))                  # lead-in chamfer at the mouth
    taper = cone(P["LUER_TIP"] / 2, (P["LUER_TIP"] + 0.06 * TL) / 2, 0.0, TL + 0.01)
    return cut, taper


# ---------------------------------------------------------------- holders
CLR, SQUEEZE, RIB_R = 0.15, 0.3, 0.6          # pocket clearance, crush-rib squeeze, rib radius


def rib(x, y, z0, z1):
    """Vertical crush rib with a chamfered top (lead-in), centre already offset by RIB_R - SQUEEZE from the face."""
    return cyl(RIB_R, z0, z1 - 0.6, x, y).fuse(Part.makeCone(RIB_R, 0.2, 0.6, V(x, y, z1 - 0.6)))


def cradle(x0, y0, x1, y1, z_deck, keep_out, wall=1.6, rim=3.0, ledge=3.0):
    """Push-fit cradle for a module (footprint x0..x1, y0..y1): a frame standing on the floor (ledge under the
    module + wall around it), the walls rise `rim` mm above the deck; keep_out is cut away (piezo, amp board)."""
    frame = box(x0 - wall, y0 - wall, P["FLOOR"] - 0.01, x1 + wall, y1 + wall, z_deck + rim)
    frame = frame.cut(box(x0 + ledge, y0 + ledge, 0, x1 - ledge, y1 - ledge, 60))
    frame = frame.cut(box(x0 - CLR, y0 - CLR, z_deck, x1 + CLR, y1 + CLR, 60))
    return frame.cut(keep_out).common(cyl(RI + 0.5, 0, 60))


def local_pts(length, width, ang, r_out, us):
    pts = []
    for u in us:
        for v in (-width / 2, width / 2):
            r = r_out - u
            a = math.radians(ang)
            pts.append((r * math.cos(a) - v * math.sin(a), r * math.sin(a) + v * math.cos(a)))
    return pts


# ---------------------------------------------------------------- build
def build():
    zc = Z_DECK
    LW, LD, LT = P["LIPO"]
    S3L, S3W, S3T = P["S3"]
    CL, CW, CT = P["CHG"]
    AL, AW, AT = P["AMP"]
    SW_ANG = 270.0

    comps = {}
    # SuperMini and charger lie side by side, both USB-C ports pointing +y out of the wall
    S3_X, S3_Y1, CHG_X, CHG_Y1 = -12.0, 30.2, 12.0, 30.6     # board centre x, USB end y (corners at r <= 36.9)
    if WIRED:
        S3_X = 0.0                                           # wire version: SuperMini alone, in the middle
    else:
        comps["LiPo"] = box(-LW / 2, -0.6 - LD, zc, LW / 2, -0.6, zc + LT)
    comps["SuperMini"] = box(S3_X - S3W / 2, S3_Y1 - S3L, zc, S3_X + S3W / 2, S3_Y1, zc + S3T)
    if not WIRED:
        comps["Charger"] = box(CHG_X - CW / 2, CHG_Y1 - CL, zc, CHG_X + CW / 2, CHG_Y1, zc + CT)
    comps["AmpBoard"] = box(-AL / 2, -AW / 2, BOARD_Z0, AL / 2, AW / 2, AMP_Z1)
    parts_env = box(-AL / 2 + 1.5, -AW / 2 + 1.5, AMP_Z0, AL / 2 - 1.5, AW / 2 - 1.5, BOARD_Z0)
    for sx in (-1, 1):                                                   # keep 6 x 6 mm corners free (corbels)
        for sy in (-1, 1):
            cx, cy = sx * AL / 2, sy * AW / 2
            parts_env = parts_env.cut(box(min(cx, cx - sx * 6), min(cy, cy - sy * 6), 0,
                                          max(cx, cx - sx * 6), max(cy, cy - sy * 6), 60))
    comps["AmpParts"] = parts_env
    comps["PiezoBrass"] = cyl(P["PIEZO_D"] / 2, P["BOSS_H"], P["BOSS_H"] + 0.25)
    comps["PiezoCeramic"] = cyl(P["PIEZO_D"] / 2 * P["PIEZO_CER"], P["BOSS_H"] + 0.25, Z_PIEZO)
    sw_z = 18.0
    if not WIRED:
        comps["Switch"] = rbox(3.6, 8.6, sw_z - 1.75, sw_z + 1.75, SW_ANG, RI - 0.3)
        comps["FoamPad"] = cyl(RI - 4.0, Z_PRESS - P["FOAM"], Z_PRESS)   # on the LiPo (add thicker foam on the modules)
    else:   # foam fills the space between the amp board back and the cap, with a cut-out for the SuperMini
        comps["FoamPad"] = cyl(RI - 4.0, Z_PRESS - P["FOAM"], Z_PRESS).fuse(
            cyl(RI - 4.0, AMP_Z1, Z_PRESS - P["FOAM"]).common(box(-AL / 2, -AW / 2, 0, AL / 2, AW / 2, 60))
            .cut(box(S3_X - S3W / 2 - 1, S3_Y1 - S3L - 1, 0, S3_X + S3W / 2 + 1, 60, 60)))

    # ---------------- body ----------------
    body = cyl(RO, 0, Z_RIM)
    body = body.cut(cyl(RI, P["FLOOR"], Z_PRESS))
    body = body.cut(cyl(P["RC"], Z_PRESS - 0.01, Z_RIM + 1))
    # female thread (single start, 2.5 mm pitch, 45 deg flanks, open at the rim)
    rc, rr = P["RC"], P["RR"]
    fprof = [(rc - 0.3, -1.2), (rc, -1.2), (rr, -0.25), (rr, 0.25), (rc, 1.2), (rc - 0.3, 1.2)]   # < 1 pitch wide
    groove = helix_sweep(fprof, P["PITCH"], Z_PRESS + 0.6, Z_RIM + 2.5).common(cyl(rr + 0.5, Z_PRESS + 0.3, Z_RIM + 3))
    v0 = body.Volume
    body = body.cut(groove)
    assert v0 - body.Volume > 300, "female thread cut failed"                  # OCC booleans can fail silently
    body = body.cut(cone(P["RC"], P["RR"] + 0.4, Z_RIM - 1.4, Z_RIM + 0.01))      # lead-in chamfer at the rim
    assert body.common(cyl(rr - 0.05, Z_PRESS + 1, Z_RIM - 2).cut(cyl(rc + 0.5, 0, 60))).Volume < 0.6 * (
        cyl(rr - 0.05, Z_PRESS + 1, Z_RIM - 2).cut(cyl(rc + 0.5, 0, 60)).Volume), "thread groove lost"
    # outside chamfers
    body = body.cut(cyl(RO + 1, -1, 0.6).cut(cone(RO - 0.6, RO, 0, 0.6)))
    body = body.cut(cyl(RO + 1, Z_RIM - 0.6, Z_RIM + 1).cut(cone(RO, RO - 0.6, Z_RIM - 0.6, Z_RIM)))
    # piezo pedestal + centring lip + Luer socket
    body = body.fuse(cyl(BOSS_R, 0, P["BOSS_H"]))
    body = body.fuse(cyl(BOSS_R, P["BOSS_H"] - 0.01, P["BOSS_H"] + 0.5).cut(cyl(P["PIEZO_D"] / 2 + 0.25, 0, 20)))
    # wire notch in the lip for the brass lead
    body = body.cut(rotz(box(P["PIEZO_D"] / 2 - 1, -2, P["BOSS_H"] - 0.01, BOSS_R + 0.5, 2, P["BOSS_H"] + 1), 0))
    lcut, taper = luer_socket()
    v0 = body.Volume
    body = body.cut(lcut)
    assert v0 - body.Volume > 300, "Luer socket cut failed"
    body = body.fuse(taper)
    # push-fit cradles under the board ends that stick out past the amp board (they stand on the floor outside
    # the piezo); the inner ends lie on the back of the amp board (foam tape)
    keep_out = cyl(BOSS_R + 0.8, 0, 60).fuse(box(-AL / 2 - 0.6, -AW / 2 - 0.6, 0, AL / 2 + 0.6, AW / 2 + 0.6, 60))
    if not WIRED:
        body = body.fuse(cradle(-LW / 2, -0.6 - LD, LW / 2, -0.6, zc, keep_out))
        body = body.fuse(cradle(CHG_X - CW / 2, CHG_Y1 - CL, CHG_X + CW / 2, CHG_Y1, zc, keep_out))
    body = body.fuse(cradle(S3_X - S3W / 2, S3_Y1 - S3L, S3_X + S3W / 2, S3_Y1, zc, keep_out))
    for n in ("LiPo", "SuperMini", "Charger"):                 # walls never reach into another board's space
        if n in comps:
            body = body.cut(comps[n].fuse(movez(comps[n], 3.0)).fuse(movez(comps[n], 6.0)))
    o = RIB_R - SQUEEZE                                        # rib centre offset outside the board face
    ribs = [(S3_X - S3W / 2 - o, S3_Y1 - 2.0), (S3_X + S3W / 2 + o, S3_Y1 - 2.0)]
    if not WIRED:
        ribs += [(-LW / 2 - o, -26.0), (LW / 2 + o, -26.0), (0.0, -0.6 - LD - o), (-10.0, -0.6 - LD - o),
                 (10.0, -0.6 - LD - o), (CHG_X - CW / 2 - o, CHG_Y1 - 2.0), (CHG_X + CW / 2 + o, CHG_Y1 - 2.0)]
    for (x, y) in ribs:
        body = body.fuse(rib(x, y, zc - 0.5, zc + 3.0))
    # corbels (45 deg, no support) under the 4 amplifier corners + corner guides above them
    ring = cyl(RI + 0.5, BOARD_Z0 - 4.0, BOARD_Z0).cut(cone(RI, RI - 4.0, BOARD_Z0 - 4.0, BOARD_Z0))
    ring = ring.fuse(cyl(RI + 0.5, BOARD_Z0 - 0.01, AMP_Z1 + 1.5).cut(cyl(RI - 4.0, 0, 60)))
    board_hole = box(-AL / 2 - CLR, -AW / 2 - CLR, BOARD_Z0, AL / 2 + CLR, AW / 2 + CLR, 60)
    for sx in (-1, 1):
        for sy in (-1, 1):
            a = math.degrees(math.atan2(sy * AW / 2, sx * AL / 2))
            wedge = rotz(box(0, -3.5, 0, RO, 3.5, 60), a)
            body = body.fuse(ring.common(wedge).cut(board_hole))
            o = RIB_R - SQUEEZE                                 # 2 crush ribs per corner grip the PCB edge
            body = body.fuse(rib(sx * (AL / 2 + o), sy * (AW / 2 - 2.5), BOARD_Z0, AMP_Z1 + 1.5))
            body = body.fuse(rib(sx * (AL / 2 - 2.5), sy * (AW / 2 + o), BOARD_Z0, AMP_Z1 + 1.5))
    # USB-C openings: 13 x 7.5 tunnel through the wall so the whole plug body reaches the port; switch slot
    usb = [(S3_X, S3_Y1, zc + S3T - 1.6)] + ([] if WIRED else [(CHG_X, CHG_Y1, zc + 1.6 + 1.6)])
    for x_usb, y_end, zc_usb in usb:
        body = body.cut(box(x_usb - 6.5, y_end + 0.5, zc_usb - 3.75, x_usb + 6.5, RO + 1, zc_usb + 3.75))
    if not WIRED:
        body = body.cut(rotz(box(RI - 1, -3.7, sw_z - 1.7, RO + 1, 3.7, sw_z + 1.7), SW_ANG))
        body = body.cut(rotz(box(RI + 1.3, -5.0, sw_z - 3.0, RO + 1, 5.0, sw_z + 3.0), SW_ANG))
    body = clean(body)
    if not body.isValid():
        body.fix(1e-4, 1e-4, 1e-4)

    caps = {k: make_cap(k, rc, rr, fprof) for k in ("normal", "jaka", "grip")}
    return body, caps, comps


def cap_core(rc, rr, fprof):
    """Disc (sits on the body rim) + threaded plug that screws into the body."""
    mr = rc - P["TCLR"]                                       # male core radius
    cap = cyl(RO, Z_RIM, Z_TOP)
    plug = cyl(mr + 0.1, Z_PRESS, Z_RIM + 0.01)              # core 0.1 over the tooth root: no coincident faces
    mprof = [(r - P["TCLR"], z) for r, z in fprof]
    tooth = helix_sweep(mprof, P["PITCH"], Z_PRESS + 0.6, Z_RIM + 2.5).common(cyl(rr, Z_PRESS + 0.8, Z_RIM - 0.2))
    v0 = plug.Volume
    plug = plug.fuse(tooth)
    assert plug.Volume - v0 > 300, "male thread fuse failed"
    plug = plug.cut(cyl(mr + 2, Z_PRESS - 1, Z_PRESS + 0.8).cut(cone(mr - 0.8, mr + 0.2, Z_PRESS, Z_PRESS + 1.0)))
    return cap.fuse(plug)


def knurl(cap, z1):
    for k in range(48):                                       # grip knurl on the cap edge
        cap = cap.cut(rotz(box(RO - 0.6, -0.5, Z_RIM + 0.3, RO + 1, 0.5, z1), k * 7.5))
    return cap


def revolve(prof_rz):
    """Solid of revolution from an (r, z) outline (first/last point on the axis)."""
    w = Part.makePolygon([V(r, 0, z) for r, z in prof_rz] + [V(prof_rz[0][0], 0, prof_rz[0][1])])
    return Part.Face(w).revolve(V(0, 0, 0), V(0, 0, 1), 360)


def make_cap(kind, rc, rr, fprof):
    cap = cap_core(rc, rr, fprof)
    if kind == "normal":
        cap = cap.cut(cyl(RO + 1, Z_TOP - 0.8, Z_TOP + 1).cut(cone(RO, RO - 0.8, Z_TOP - 0.8, Z_TOP)))
        cap = knurl(cap, Z_TOP - 0.8)
        cap = cap.cut(cyl(RO - 7, Z_TOP - 0.4, Z_TOP + 1).cut(cyl(RO - 8, Z_TOP - 1, Z_TOP + 2)))  # decorative ring
    elif kind == "jaka":
        # adapter boss: 45 deg flare from the disc to the D63 flange face (prints face-down, no supports)
        fr = P["FLANGE_D"] / 2
        zf = Z_TOP + P["FLANGE_H"]                            # flange contact face
        cap = cap.fuse(cone(RO, fr, Z_TOP - 0.01, Z_TOP + (RO - fr)))
        cap = cap.fuse(cyl(fr, Z_TOP + (RO - fr) - 0.01, zf))
        cap = cap.cut(cyl(fr + 1, zf - 0.6, zf + 1).cut(cone(fr, fr - 0.6, zf - 0.6, zf)))   # edge chamfer
        cap = knurl(cap, Z_TOP)
        pr = P["FLANGE_PCD"] / 2
        for k in range(4):                                    # 4 x M6 at 45/135/225/315 deg
            a = math.radians(45 + 90 * k)
            x, y = pr * math.cos(a), pr * math.sin(a)
            cap = cap.cut(cyl(3.3, Z_PRESS - 1, zf + 1, x, y))                 # 6.6 clearance hole
            cap = cap.cut(cyl(5.6, Z_PRESS - 1, Z_PRESS + 9.0, x, y))          # 11.2 counterbore (head inside)
        cap = cap.cut(cyl(3.05, zf - 7.0, zf + 1, pr, 0.0))                    # 6 mm dowel pin hole (on PCD)
        cap = cap.cut(cyl(2.0, zf - 0.5, zf + 1).fuse(cone(2.0, 3.0, zf - 0.5, zf + 0.01)))  # centre mark
    elif kind == "grip":
        # handle: 45 deg flare from the disc, waisted neck, palm bulge, flat end (prints end-down, no supports)
        z0, L = Z_TOP, P["GRIP_L"]
        prof = [(0, z0 - 0.01), (RO, z0 - 0.01), (14.0, z0 + RO - 14.0), (13.0, z0 + RO - 14.0 + 6),
                (16.0, z0 + RO - 14.0 + 34), (15.0, z0 + RO - 14.0 + L - 1.0), (14.0, z0 + RO - 14.0 + L),
                (0, z0 + RO - 14.0 + L)]
        cap = cap.fuse(revolve(prof))
        cap = knurl(cap, Z_TOP)
        zt = z0 + RO - 14.0
        def r_at(z):                                          # handle radius at height z (profile interpolation)
            pts = prof[2:-1]
            for (r0, z0_), (r1, z1_) in zip(pts, pts[1:]):
                if z0_ <= z <= z1_:
                    return r0 + (r1 - r0) * (z - z0_) / (z1_ - z0_)
            return pts[-1][0]
        for k in range(10):                                   # shallow finger rings (0.7 deep, 1.6 wide)
            zz = zt + 12 + 5.5 * k
            ring = cyl(20, zz, zz + 1.6).cut(cyl(min(r_at(zz), r_at(zz + 1.6)) - 0.7, zz - 1, zz + 3))
            cap = cap.cut(ring)
    return clean(cap)


def main():
    body, caps, comps = build()
    cap = caps["normal"]
    doc = App.newDocument(NAME)
    sheet = doc.addObject("Spreadsheet::Sheet", "Dimensions")
    rows = [("Outside", f"D{2 * RO:.0f} x {Z_TOP:.1f} mm, Luer inside the floor (nothing sticks out)"),
            ("Casing parts", "2: Body (case + Luer lock) and screw-in Cap"),
            ("Cap thread", f"inside the rim, M{2 * P['RR']:.0f} x {P['PITCH']}, 45 deg, clearance {P['TCLR']}"),
            ("Luer lock", "ISO 80369-7 male: 6 % taper tip 3.96, double-start lead 5 mm, crest 7.3 / root 8.3"),
            ("Piezo", f"D{P['PIEZO_D']:.0f} glued on the D{2 * BOSS_R:.0f} pedestal above the Luer (centring lip)"),
            ("Amplifier", f"60 x 40 x 14, parts hang down over the piezo, board back at z = {AMP_Z1:.1f}; 4 corbels"),
            (("SuperMini", f"alone, in the middle, on the amp board back (foam tape), z = {Z_DECK:.1f}; USB-C cable = power + data")
             if WIRED else ("LiPo / SuperMini / charger", f"on the amp board back (foam tape), z = {Z_DECK:.1f}; outer ends in push-fit cradles; both USB-C ports face the same side")),
            ("Push-fit", f"pockets +{CLR} mm, crush ribs squeeze {SQUEEZE} mm: press each board in by hand, it stays"),
            ("Measure", "SuperMini 25x18.2x4.1, amp 60x40x14" if WIRED else "LiPo 40x30x6, SuperMini 25x18.2x4.1, charger 26x17x5, amp 60x40x14")]
    sheet.set("A1", "Item"); sheet.set("B1", "Value")
    for i, (a, b) in enumerate(rows, start=2):
        sheet.set(f"A{i}", a); sheet.set(f"B{i}", b)
    case = doc.addObject("App::DocumentObjectGroup", "Casing_2_parts")
    o = doc.addObject("Part::Feature", "Body_Case_and_Luer"); o.Shape = body; case.addObject(o)
    for k, n in (("normal", "Cap_ScrewIn"), ("jaka", "Cap_JAKA_Flange"), ("grip", "Cap_Hand_Grip")):
        o = doc.addObject("Part::Feature", n); o.Shape = caps[k]; case.addObject(o)
    grp = doc.addObject("App::DocumentObjectGroup", "Components_reference")
    for n, s in comps.items():
        o = doc.addObject("Part::Feature", n); o.Shape = s; grp.addObject(o)
    doc.recompute()
    path = os.path.join(OUT, NAME + ".FCStd")
    doc.saveAs(path)
    import Mesh
    for n, s in ((PFX + "_body", body), (PFX + "_cap", cap), (PFX + "_cap_jaka", caps["jaka"]), (PFX + "_cap_grip", caps["grip"])):
        m = Mesh.Mesh(s.tessellate(0.02))
        os.makedirs(os.path.join(OUT, "stl", "components"), exist_ok=True)
        m.write(os.path.join(OUT, "stl", n + ".stl"))
    for n, s in comps.items():
        Mesh.Mesh(s.tessellate(0.05)).write(os.path.join(OUT, "stl", "components", n + ".stl"))
    print("valid body", body.isValid(), {k: (c.isValid(), round(c.Volume)) for k, c in caps.items()})
    for k, c in caps.items():
        b = c.BoundBox; print("cap", k, "height", round(b.ZMax - Z_RIM, 1), "top z", round(b.ZMax, 1))
    print("size D", 2 * RO, "height", Z_TOP, "rim", Z_RIM, "press", Z_PRESS, "saved", path)


main()

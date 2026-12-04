#!/usr/bin/env python3
"""v2 PCB (through-hole) from the user's perfboard schematic.

Reads the netlist that KiCad exports from Piezo_MCP6002_v2/Piezo_MCP6002.kicad_sch, places the parts
(fixed op-amps/connectors + simulated annealing), routes with the 2-layer grid router from ../tools/gen_pcb.py,
adds GND pours, fixes starved thermals and runs KiCad DRC.

    python3 tools_v2/build_v2.py [--place] [--w 56 --h 38]
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys

import pcbnew

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import gen_pcb as G  # noqa: E402  (router, track simplifier, label placer)

PRJ = os.path.join(HERE, "..", "Piezo_MCP6002_v2")
SCH = os.path.join(PRJ, "Piezo_MCP6002.kicad_sch")
PCB = os.path.join(PRJ, "Piezo_MCP6002.kicad_pcb")
LIB = os.path.join(PRJ, "Piezo_THT.pretty")
PLACEMENT = os.path.join(HERE, "placement_v2.json")
mm = pcbnew.FromMM

WEIGHT = {"PIEZO_HI": 3, "Net-(C1-Pad2)": 3, "IN_BIASED": 3, "Net-(U1A--)": 2.5, "AMP_OUT": 1.5,
          "Net-(C8-Pad1)": 1.5, "Net-(U2A-+)": 1.5, "Net-(C10-Pad1)": 1.5, "Net-(U2B-+)": 1.5, "GND": 0}
MARGIN = 0.8


def netlist():
    out = os.path.join(PRJ, "_v2.net")
    subprocess.run(["kicad-cli", "sch", "export", "netlist", "--format", "kicadsexpr", "-o", out, SCH],
                   check=True, capture_output=True)
    t = open(out).read()
    os.remove(out)
    parts = {}
    for r, v, f in re.findall(r'\(comp \(ref "([^"#][^"]*)"\)\s*\(value "([^"]*)"\)\s*\(footprint "([^"]*)"\)', t):
        parts[r] = dict(value=v, fp=f.split(":")[1], pins={})
    for m in re.finditer(r'\(net \(code "\d+"\) \(name "([^"]+)"\)(.*?)\)\s*(?=\(net \(code|\)\s*\)\s*$)', t, re.S):
        for r, p in re.findall(r'\(node \(ref "([^"]+)"\) \(pin "([^"]+)"\)', m.group(2)):
            if r in parts:
                parts[r]["pins"][p] = m.group(1).lstrip("/")
    return parts


def geometry(fpname):
    """pad offsets and body box for rotations 0/90/180/270, measured with pcbnew itself."""
    g = {}
    for r in (0, 90, 180, 270):
        f = pcbnew.FootprintLoad(LIB, fpname)
        f.SetPosition(pcbnew.VECTOR2I(0, 0))
        f.SetOrientationDegrees(r)
        pads = {p.GetNumber(): (pcbnew.ToMM(p.GetPosition().x), pcbnew.ToMM(p.GetPosition().y)) for p in f.Pads()}
        bb = f.GetBoundingBox(False, False)
        box = (pcbnew.ToMM(bb.GetX()), pcbnew.ToMM(bb.GetY()),
               pcbnew.ToMM(bb.GetX() + bb.GetWidth()), pcbnew.ToMM(bb.GetY() + bb.GetHeight()))
        g[r] = (pads, box)
    return g


def anneal(parts, geo, fixed, W, H, seed, iters=70000):
    rng = random.Random(seed)
    movable = [r for r in parts if r not in fixed]
    st = dict(fixed)
    for r in movable:
        st[r] = (rng.uniform(5, W - 5), rng.uniform(4, H - 4), rng.choice([0, 90, 180, 270]))

    def cost(s):
        nets = {}
        for ref, (x, y, r) in s.items():
            pads, _ = geo[parts[ref]["fp"]][r]
            for k, (a, b) in pads.items():
                nets.setdefault(parts[ref]["pins"][k], []).append((x + a, y + b))
        c = 0.0
        for n, pts in nets.items():
            w = WEIGHT.get(n, 1.0)
            if w and len(pts) > 1:
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                c += w * (max(xs) - min(xs) + max(ys) - min(ys))
        for cap, u in (("C2", "U1"), ("C12", "U2")):
            x, y, r = s[cap]
            pads, _ = geo[parts[cap]["fp"]][r]
            k = [p for p, n in parts[cap]["pins"].items() if n == "AVDD"][0]
            ux, uy, ur = s[u]
            up, _ = geo["DIP8"][ur]
            c += 4 * math.hypot(x + pads[k][0] - ux - up["8"][0], y + pads[k][1] - uy - up["8"][1])
        boxes = {}
        for ref, (x, y, r) in s.items():
            b = geo[parts[ref]["fp"]][r][1]
            boxes[ref] = (x + b[0], y + b[1], x + b[2], y + b[3])
        refs = list(boxes)
        for i, a in enumerate(refs):
            ax0, ay0, ax1, ay1 = boxes[a]
            c += 200 * (max(0, 1.0 - ax0) + max(0, 1.0 - ay0) + max(0, ax1 - W + 1.0) + max(0, ay1 - H + 1.0))
            for b in refs[i + 1:]:
                if a in fixed and b in fixed:
                    continue
                bx0, by0, bx1, by1 = boxes[b]
                ox = min(ax1, bx1) - max(ax0, bx0) + MARGIN
                oy = min(ay1, by1) - max(ay0, by0) + MARGIN
                if ox > 0 and oy > 0:
                    c += 60 * min(ox, oy) + 20
        return c

    cur = cost(st)
    best, bc = dict(st), cur
    T0, T1 = 30.0, 0.05
    for i in range(iters):
        T = T0 * (T1 / T0) ** (i / iters)
        ref = rng.choice(movable)
        old = st[ref]
        mv = rng.random()
        other = None
        if mv < 0.7:
            s_ = max(0.25, 14 * T / T0)
            st[ref] = (min(W - 1, max(1, round((old[0] + rng.gauss(0, s_)) * 4) / 4)),
                       min(H - 1, max(1, round((old[1] + rng.gauss(0, s_)) * 4) / 4)), old[2])
        elif mv < 0.85:
            st[ref] = (old[0], old[1], rng.choice([0, 90, 180, 270]))
        else:
            other = rng.choice(movable)
            st[ref], st[other] = (st[other][0], st[other][1], old[2]), (old[0], old[1], st[other][2])
        new = cost(st)
        if new < cur or rng.random() < math.exp((cur - new) / T):
            cur = new
            if cur < bc:
                best, bc = dict(st), cur
        else:
            if other is not None:
                st[ref], st[other] = old, (st[ref][0], st[ref][1], st[other][2])
            else:
                st[ref] = old
    return best, bc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--place", action="store_true")
    ap.add_argument("--w", type=float, default=56.0)
    ap.add_argument("--h", type=float, default=38.0)
    a = ap.parse_args()
    W, H = a.w, a.h
    parts = netlist()
    geo = {p["fp"]: geometry(p["fp"]) for p in parts.values()}

    fixed = {"U1": (17.0, 12.0, 0), "U2": (W - 22.0, 12.0, 0),
             "J1": (2.6, H / 2 - 6.0, 0), "J2": (2.6, H - 8.0, 0), "J3": (W - 2.6, H / 2 - 2.0, 0)}
    if a.place or not os.path.exists(PLACEMENT):
        best = None
        for seed in range(1, 6):
            st, c = anneal(parts, geo, fixed, W, H, seed)
            print(f"placement seed {seed}: cost {c:.1f}")
            if best is None or c < best[1]:
                best = (st, c)
        json.dump(dict(board=[W, H], placement=best[0]), open(PLACEMENT, "w"), indent=1)
    data = json.load(open(PLACEMENT))
    W, H = data["board"]
    placement = {k: tuple(v) for k, v in data["placement"].items()}

    # ---- configure the shared router for this board
    G.BW, G.BH = W, H
    G.NX, G.NY = int(round(W / G.G)) + 1, int(round(H / G.G)) + 1

    board = pcbnew.BOARD()
    nets = {}

    def net(n):
        if n not in nets:
            ni = pcbnew.NETINFO_ITEM(board, n)
            board.Add(ni)
            nets[n] = ni
        return nets[n]

    for ref in sorted(parts):
        p = parts[ref]
        f = pcbnew.FootprintLoad(LIB, p["fp"])
        f.SetReference(ref)
        f.SetValue(p["value"])
        f.SetFPID(pcbnew.LIB_ID("Piezo_THT", p["fp"]))
        x, y, r = placement[ref]
        f.SetPosition(G.V(x, y))
        f.SetOrientationDegrees(r)
        f.Reference().SetTextSize(pcbnew.VECTOR2I(mm(0.8), mm(0.8)))
        f.Reference().SetTextThickness(mm(0.12))
        f.Value().SetVisible(False)
        bb = f.GetBoundingBox(False, False)
        fab = pcbnew.FP_TEXT(f)
        fab.SetText(ref)                       # reference printed inside the body on the assembly (F.Fab) layer
        fab.SetLayer(pcbnew.F_Fab)
        fab.SetTextSize(pcbnew.VECTOR2I(mm(0.9), mm(0.9)))
        fab.SetTextThickness(mm(0.12))
        fab.SetPosition(bb.GetCenter())
        if bb.GetHeight() > bb.GetWidth():
            fab.SetTextAngle(pcbnew.EDA_ANGLE(90, pcbnew.DEGREES_T))
        f.Add(fab)
        for pad in f.Pads():
            pad.SetNet(net(p["pins"][pad.GetNumber()]))
        board.Add(f)
    rect = pcbnew.PCB_SHAPE(board)
    rect.SetShape(pcbnew.SHAPE_T_RECT)
    rect.SetStart(G.V(0, 0))
    rect.SetEnd(G.V(W, H))
    rect.SetLayer(pcbnew.Edge_Cuts)
    rect.SetWidth(mm(0.1))
    board.Add(rect)

    pads = G.pad_table(board)
    netnames = sorted({p["net"] for p in pads})

    def hpwl(nm):
        rs = [p["rect"] for p in pads if p["net"] == nm]
        xs = [(q[0] + q[2]) / 2 for q in rs]
        ys = [(q[1] + q[3]) / 2 for q in rs]
        return max(xs) - min(xs) + max(ys) - min(ys)

    order = sorted([n for n in netnames if n != "GND"], key=hpwl)
    r, failed = G.route_all(pads, netnames, order, attempts=30)
    # GND: all GND pads are through-hole here -> the two pours connect them; add stitching vias
    gfail = r.gnd_vias()
    nst = r.stitch(pitch=3.0)
    print("signal nets failed:", failed, "| GND via failures:", gfail, "| stitching vias:", nst)

    for l, cells, n in r.tracks:
        pts = G.simplify(cells)
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            t = pcbnew.PCB_TRACK(board)
            t.SetStart(G.V(x0 * G.G, y0 * G.G))
            t.SetEnd(G.V(x1 * G.G, y1 * G.G))
            t.SetWidth(mm(G.TW))
            t.SetLayer(pcbnew.F_Cu if l == 0 else pcbnew.B_Cu)
            t.SetNet(nets[netnames[n]])
            board.Add(t)
    for x, y, n in r.vias:
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(G.V(x, y))
        v.SetWidth(mm(G.VIA_D))
        v.SetDrill(mm(G.VIA_DRILL))
        v.SetViaType(pcbnew.VIATYPE_THROUGH)
        v.SetNet(nets[netnames[n]])
        board.Add(v)
    for layer in (pcbnew.F_Cu, pcbnew.B_Cu):
        z = pcbnew.ZONE(board)
        z.SetLayer(layer)
        z.SetNet(nets["GND"])
        ol = z.Outline()
        ol.NewOutline()
        for x, y in ((0.3, 0.3), (W - 0.3, 0.3), (W - 0.3, H - 0.3), (0.3, H - 0.3)):
            ol.Append(mm(G.OX + x), mm(G.OY + y))
        z.SetLocalClearance(mm(0.3))
        z.SetMinThickness(mm(0.25))
        z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
        z.SetThermalReliefGap(mm(0.3))
        z.SetThermalReliefSpokeWidth(mm(0.4))
        board.Add(z)
    txt = pcbnew.PCB_TEXT(board)
    txt.SetText("PIEZO / MCP6002 / v2 THT")
    txt.SetPosition(G.V(W / 2, H - 1.6))
    txt.SetLayer(pcbnew.F_SilkS)
    txt.SetTextSize(pcbnew.VECTOR2I(mm(1.0), mm(1.0)))
    txt.SetTextThickness(mm(0.15))
    board.Add(txt)
    G.place_refs(board)
    pcbnew.SaveBoard(PCB, board)

    rep = os.path.join(PRJ, "DRC.txt")
    solid = set()
    for _ in range(4):
        b = pcbnew.LoadBoard(PCB)
        for f in b.GetFootprints():
            for pad in f.Pads():
                if (f.GetReference(), pad.GetNumber()) in solid:
                    pad.SetZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
        pcbnew.ZONE_FILLER(b).Fill(b.Zones())
        pcbnew.SaveBoard(PCB, b)
        pcbnew.WriteDRCReport(b, rep, pcbnew.EDA_UNITS_MILLIMETRES, True)
        txt = open(rep).read()
        starved = re.findall(r"starved_thermal.*?\n.*?\n.*?\n\s*@\([^)]*\): PTH pad (\S+) \[GND\] of (\S+)", txt)
        starved += [(m[1], m[0]) for m in re.findall(r"starved_thermal.*?\n.*?\n\s*@\([^)]*\): PTH pad (\S+) \[GND\] of (\S+)", txt)]
        new = {(ref, num) for num, ref in starved} - solid
        if not new:
            break
        solid |= new
        print("solid zone connection for", sorted(new))
    print("\n".join(l for l in txt.splitlines() if l.startswith("** Found")))


if __name__ == "__main__":
    main()

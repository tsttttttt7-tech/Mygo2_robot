#!/usr/bin/env python3
"""Orient the screw-lid puck parts for printing and slice them for Creality Ender-3 V3 + PLA.

    python3 make_puck_screw.py            # (re)build STLs first
    python3 gcode_ender3v3/make_gcode.py  # -> print_ready/*.stl + gcode_ender3v3/*.gcode   (needs prusa-slicer)
"""
import os, subprocess, numpy as np, trimesh

import sys
HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = sys.argv[1] if len(sys.argv) > 1 else "puck"          # puck | plan_a_v2 | wireless_sensor | wire_sensor
SENSOR = DESIGN in ("wireless_sensor", "wire_sensor")            # these keep their G-code in their own folder
SRC = os.path.join(HERE, "..", {"puck": "surag_puck_screw", "plan_a_v2": "plan_a_v2",
                                "wireless_sensor": os.path.join("..", "wireless_sensor", "stl"),
                                "wire_sensor": os.path.join("..", "wire_sensor", "stl")}[DESIGN])
RDY = os.path.join(SRC, "print_ready")
OUT = (HERE if DESIGN == "puck" else os.path.join(HERE, "..", "..", DESIGN, "gcode_ender3v3") if SENSOR
       else os.path.join(HERE, DESIGN))
PFX = {"wireless_sensor": "wireless", "wire_sensor": "wire"}.get(DESIGN, "")
INI = os.path.join(HERE, "ender3v3_pla.ini")
FLIP = {"ps_base", "ps_cap", "ps_tray1", "ps_tray2", "pa_base", "pa_cap"} | {f"{p}_cap{s}" for p in ("wireless", "wire") for s in ("", "_jaka", "_grip")}   # test discs are already stub-up

# plate: (gcode name, [(part, x, y)], layer, infill, pattern)
PLATES = [
    ("1_luer_test_PLA_0.1mm", [("luer_test_3.90", 85, 110), ("luer_test_3.96", 110, 110), ("luer_test_4.02", 135, 110)], 0.1, "100%", "rectilinear"),
    ("2_base_luer_PLA_0.1mm", [("ps_base", 110, 110)], 0.1, "100%", "rectilinear"),
    ("3_shell_and_cap_PLA_0.15mm", [("ps_shell", 110, 62), ("ps_cap", 110, 158)], 0.15, "30%", "gyroid"),
    ("4_trays_PLA_0.2mm", [("ps_tray1", 110, 64), ("ps_tray2", 110, 156)], 0.2, "25%", "gyroid"),
]
if DESIGN == "plan_a_v2":
    PLATES = [
        ("1_luer_test_PLA_0.1mm", PLATES[0][1], 0.1, "100%", "rectilinear"),
        ("2_base_luer_PLA_0.1mm", [("pa_base", 110, 110)], 0.1, "100%", "rectilinear"),
        ("3_shell_and_cap_PLA_0.15mm", [("pa_shell", 110, 66), ("pa_cap", 110, 152)], 0.15, "30%", "gyroid"),
        ("4_carrier_PLA_0.2mm", [("pa_carrier", 110, 110)], 0.2, "30%", "gyroid"),
    ]


if SENSOR:     # body prints upright (Luer socket on the bed), cap flipped (disc on the bed)
    PLATES = [
        ("1_luer_test_PLA_0.1mm", PLATES[0][1], 0.1, "100%", "rectilinear"),
        ("2_body_with_luer_PLA_0.12mm", [(PFX + "_body", 110, 110)], 0.12, "35%", "gyroid"),
        ("3_screw_cap_PLA_0.15mm", [(PFX + "_cap", 110, 110)], 0.15, "30%", "gyroid"),
        ("4_jaka_flange_cap_PLA_0.15mm", [(PFX + "_cap_jaka", 110, 110)], 0.15, "50%", "gyroid"),   # robot load: denser
        ("5_hand_grip_cap_PLA_0.15mm", [(PFX + "_cap_grip", 110, 110)], 0.15, "25%", "gyroid"),      # prints handle-down
    ]


def orient(name):
    m = trimesh.load(os.path.join(SRC, name + ".stl"))
    if name in FLIP:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    c = m.bounds.mean(axis=0)
    m.apply_translation([-c[0], -c[1], -m.bounds[0][2]])
    os.makedirs(RDY, exist_ok=True)
    m.export(os.path.join(RDY, name + ".stl"))
    return m


def main():
    for plate, parts, layer, fill, pat in PLATES:
        boxes = []
        for name, x, y in parts:
            m = orient(name)
            r = m.bounds[1][:2]
            boxes.append((x - r[0], x + r[0], y - r[1], y + r[1]))
            assert x - r[0] > 3 and x + r[0] < 217 and y - r[1] > 3 and y + r[1] < 217, f"{name} off the 220 mm bed"
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                assert a[1] + 4 < b[0] or b[1] + 4 < a[0] or a[3] + 4 < b[2] or b[3] + 4 < a[2], f"{plate}: parts overlap"
        # one slicer object per part, each placed at its own bed position (no merge/stacking)
        tmp = []
        for name, x, y in parts:
            m = trimesh.load(os.path.join(RDY, name + ".stl"))
            m.apply_translation([x, y, 0])
            p = os.path.join(RDY, f"_{name}_placed.stl")
            m.export(p)
            tmp.append(p)
        os.makedirs(OUT, exist_ok=True)
        out = os.path.join(OUT, plate + ".gcode")
        cmd = ["prusa-slicer", "--load", INI, "--layer-height", str(layer), "--first-layer-height", "0.2",
               "--fill-density", fill, "--fill-pattern", pat, "--merge", "--dont-arrange", "--export-gcode", "-o", out] + tmp
        if plate.startswith("1_"):
            cmd[1:1] = ["--brim-width", "4"]
        elif "body" in plate or "grip" in plate:
            cmd[1:1] = ["--brim-width", "5"]      # tall parts: brim keeps the edge down
        res = subprocess.run(cmd, capture_output=True, text=True)
        for p in tmp:
            os.remove(p)
        if res.returncode:
            raise SystemExit(res.stdout + res.stderr)
        warn = [l for l in (res.stdout + res.stderr).splitlines() if "warning" in l.lower() or "issue" in l.lower()]
        t = [l for l in open(out) if "estimated printing time (normal mode)" in l]
        print(f"{plate}: {t[0].split('=')[1].strip() if t else '?'}  {' | '.join(warn)}")


if __name__ == "__main__":
    main()

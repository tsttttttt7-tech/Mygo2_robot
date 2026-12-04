#!/usr/bin/env python3
"""Write the through-hole footprint library Piezo_THT.pretty for the v2 PCB (origin = part centre)."""
import os
import shutil
import sys

OUT = sys.argv[1]
OLD = sys.argv[2]          # user's Rev C Piezo_PCB.pretty (DIP8, Header_1x02, BAV199_SOT23, Film_P5)
os.makedirs(OUT, exist_ok=True)


def fp(name, descr, pads, body, court, extra="", attr="through_hole"):
    s = [f'(footprint "{name}" (version 20221018) (generator pcbnew) (layer "F.Cu")',
         f'  (descr "{descr}")', f'  (attr {attr})',
         '  (fp_text reference "REF**" (at 0 -2.2) (layer "F.SilkS") (effects (font (size 0.8 0.8) (thickness 0.12))))',
         f'  (fp_text value "{name}" (at 0 2.2) (layer "F.Fab") (effects (font (size 0.8 0.8) (thickness 0.12))))']
    x0, y0, x1, y1 = body
    s.append(f'  (fp_rect (start {x0} {y0}) (end {x1} {y1}) (stroke (width 0.1) (type solid)) (fill none) (layer "F.Fab"))')
    x0, y0, x1, y1 = court
    s.append(f'  (fp_rect (start {x0} {y0}) (end {x1} {y1}) (stroke (width 0.05) (type solid)) (fill none) (layer "F.CrtYd"))')
    s.append(extra)
    for num, x, y, shape, size, drill in pads:
        s.append(f'  (pad "{num}" thru_hole {shape} (at {x} {y}) (size {size} {size}) (drill {drill}) (layers "*.Cu" "*.Mask"))')
    s.append(")")
    open(os.path.join(OUT, name + ".kicad_mod"), "w").write("\n".join(s) + "\n")


# axial resistor, 7.62 mm lead pitch (1/4 W, 6.3 x 2.5 mm body bent tight - same pitch as the perfboard)
fp("R_Axial_P7.62", "Axial resistor 1/4 W, 7.62 mm pitch",
   [("1", -3.81, 0, "circle", 1.6, 0.8), ("2", 3.81, 0, "circle", 1.6, 0.8)],
   (-3.15, -1.25, 3.15, 1.25), (-4.86, -1.5, 4.86, 1.5),
   '  (fp_line (start -2.0 -1.0) (end 2.0 -1.0) (stroke (width 0.12) (type solid)) (layer "F.SilkS"))\n'
   '  (fp_line (start -2.0 1.0) (end 2.0 1.0) (stroke (width 0.12) (type solid)) (layer "F.SilkS"))')
# ceramic disc / radial MLCC, 5.08 mm pitch (C0G and 100 nF parts)
fp("C_Disc_P5.08", "Ceramic disc or radial MLCC, 5.08 mm pitch, body up to 5 x 3 mm",
   [("1", -2.54, 0, "circle", 1.6, 0.8), ("2", 2.54, 0, "circle", 1.6, 0.8)],
   (-2.5, -1.5, 2.5, 1.5), (-3.59, -1.75, 3.59, 1.75),
   '  (fp_line (start -1.4 -1.3) (end 1.4 -1.3) (stroke (width 0.12) (type solid)) (layer "F.SilkS"))\n'
   '  (fp_line (start -1.4 1.3) (end 1.4 1.3) (stroke (width 0.12) (type solid)) (layer "F.SilkS"))')
# radial electrolytic, D6.3 mm (fits D5 too), 2.5 mm pitch, pad 1 = +
fp("CP_Radial_D6.3_P2.50", "Radial electrolytic D5-6.3 mm, 2.5 mm pitch, pad 1 (square) = +",
   [("1", -1.25, 0, "rect", 1.6, 0.8), ("2", 1.25, 0, "circle", 1.6, 0.8)],
   (-3.15, -3.15, 3.15, 3.15), (-3.45, -3.45, 3.45, 3.45),
   '  (fp_circle (center 0 0) (end 3.25 0) (stroke (width 0.12) (type solid)) (fill none) (layer "F.SilkS"))\n'
   '  (fp_text user "+" (at -1.25 -1.95) (layer "F.SilkS") (effects (font (size 1 1) (thickness 0.15))))')
for f in ("DIP8", "Header_1x02", "BAV199_SOT23", "Film_P5"):
    shutil.copy(os.path.join(OLD, f + ".kicad_mod"), os.path.join(OUT, f + ".kicad_mod"))
print("footprints:", sorted(os.listdir(OUT)))

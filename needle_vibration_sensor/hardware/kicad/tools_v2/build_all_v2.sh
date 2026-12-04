#!/usr/bin/env bash
# Rebuild the v2 through-hole project: footprints, schematic retarget (from the user's perfboard schematic),
# PCB (placement optional), DRC, validation, Gerbers, BOM, previews.
#   bash tools_v2/build_all_v2.sh [--place]
set -euo pipefail
cd "$(dirname "$0")/.."
P=Piezo_MCP6002_v2
python3 tools_v2/build_v2.py ${1:-} | grep -E "seed|failed|solid|Found"
python3 tools/validate.py "$PWD/$P" Piezo_MCP6002
cd $P
kicad-cli sch export pdf -o Schematic.pdf Piezo_MCP6002.kicad_sch >/dev/null
kicad-cli pcb export pdf --layers F.Cu,F.SilkS,Edge.Cuts -o PCB_top_preview.pdf Piezo_MCP6002.kicad_pcb >/dev/null
kicad-cli pcb export pdf --layers B.Cu,Edge.Cuts --mirror -o PCB_bottom_preview.pdf Piezo_MCP6002.kicad_pcb >/dev/null
kicad-cli pcb export pdf --layers F.Fab,F.SilkS,Edge.Cuts -o PCB_assembly.pdf Piezo_MCP6002.kicad_pcb >/dev/null
rm -rf gerbers Gerbers_Piezo_MCP6002_v2.zip && mkdir gerbers
kicad-cli pcb export gerbers --layers F.Cu,B.Cu,F.Mask,B.Mask,F.SilkS,Edge.Cuts -o gerbers/ Piezo_MCP6002.kicad_pcb >/dev/null
kicad-cli pcb export drill --format excellon -o gerbers/ Piezo_MCP6002.kicad_pcb >/dev/null
(cd gerbers && zip -q ../Gerbers_Piezo_MCP6002_v2.zip *)
python3 - <<'PY'
import csv, re, subprocess, pcbnew
from PIL import Image, ImageOps
b = pcbnew.LoadBoard("Piezo_MCP6002.kicad_pcb")
rows = []
for f in sorted(b.GetFootprints(), key=lambda f: (re.sub(r"\d", "", f.GetReference()), int(re.sub(r"\D", "", f.GetReference())))):
    rows.append([f.GetReference(), f.GetValue(), f.GetFPIDAsString()])
note = {"R_Axial_P7.62": "axial 1/4 W metal film, 7.62 mm pitch", "C_Disc_P5.08": "ceramic disc / radial MLCC, 5.08 mm pitch",
        "CP_Radial_D6.3_P2.50": "radial electrolytic D5-6.3 mm, 2.5 mm pitch, square pad = +",
        "Film_P5": "film box 5 mm pitch, body <= 9 x 5 mm", "DIP8": "DIP-8 (socket recommended)",
        "Header_1x02": "2.54 mm 2-pin header or wire", "BAV199_SOT23": "SOT-23 soldered directly on the PCB"}
with open("BOM.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["Reference", "Value", "Footprint", "Package"])
    for r in rows:
        w.writerow(r + [note[r[2].split(":")[1]]])
for z in list(b.Zones()):
    b.Remove(z)
pcbnew.SaveBoard("/tmp/_nozone_v2.kicad_pcb", b)
subprocess.run(["kicad-cli", "pcb", "export", "pdf", "--layers", "F.Cu,B.Cu,F.SilkS,Edge.Cuts", "-o", "/tmp/_routing_v2.pdf",
                "/tmp/_nozone_v2.kicad_pcb"], check=True, capture_output=True)
for src, dst in (("PCB_top_preview.pdf", "PCB_top_preview"), ("PCB_bottom_preview.pdf", "PCB_bottom_preview"),
                 ("PCB_assembly.pdf", "PCB_assembly"), ("/tmp/_routing_v2.pdf", "PCB_routing_preview")):
    subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", src, "/tmp/_" + dst], check=True)
    im = Image.open("/tmp/_" + dst + ".png").convert("RGB")
    bb = ImageOps.invert(im).getbbox()
    im.crop((max(0, bb[0] - 40), max(0, bb[1] - 40), bb[2] + 40, bb[3] + 40)).save(dst + ".png")
PY
echo "v2 build complete"

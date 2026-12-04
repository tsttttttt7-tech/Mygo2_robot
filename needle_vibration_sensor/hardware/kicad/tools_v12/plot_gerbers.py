#!/usr/bin/env python3
"""Plot the single-sided manufacturing Gerbers: F.Cu, F.Mask (jumper pads OPEN), F.SilkS, F.Paste, Edge.Cuts
+ one merged Excellon drill file with every hole marked non-plated."""
import os
import subprocess
import sys

import pcbnew

pcb, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
b = pcbnew.LoadBoard(pcb)
pc = pcbnew.PLOT_CONTROLLER(b)
po = pc.GetPlotOptions()
po.SetOutputDirectory(out)
po.SetFormat(pcbnew.PLOT_FORMAT_GERBER)
po.SetUseGerberProtelExtensions(True)
po.SetUseGerberX2format(False)          # X2 attributes as G04 comments, like the v1.1 files
po.SetPlotViaOnMaskLayer(True)          # jumper-hole pads (vias) must be open in the solder mask
po.SetPlotFrameRef(False)
po.SetSubtractMaskFromSilk(True)
po.SetUseAuxOrigin(False)
po.SetSkipPlotNPTH_Pads(False)
for layer, name in ((pcbnew.F_Cu, "F_Cu"), (pcbnew.F_Mask, "F_Mask"), (pcbnew.F_SilkS, "F_Silkscreen"),
                    (pcbnew.F_Paste, "F_Paste"), (pcbnew.Edge_Cuts, "Edge_Cuts")):
    pc.SetLayer(layer)
    pc.OpenPlotfile(name, pcbnew.PLOT_FORMAT_GERBER, name)
    pc.PlotLayer()
pc.ClosePlot()
subprocess.run(["kicad-cli", "pcb", "export", "drill", "--format", "excellon", "--drill-origin", "absolute", "-u", "mm",
                "-o", out + "/", pcb], check=True, capture_output=True)
subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "unplate_drill.py"),
                os.path.join(out, "piezo_amp.drl")], check=True)
print(sorted(os.listdir(out)))

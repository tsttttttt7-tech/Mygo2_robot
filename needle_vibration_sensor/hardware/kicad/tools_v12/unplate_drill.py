#!/usr/bin/env python3
"""Mark every hole in a KiCad Excellon file as NON-plated (single-sided board, no plating at the PCB maker)."""
import re
import sys

p = sys.argv[1]
s = open(p).read()
s = re.sub(r"TF\.FileFunction,MixedPlating,(\d+),(\d+)", r"TF.FileFunction,NonPlated,\1,\2,NPTH", s)
s = re.sub(r"TF\.FileFunction,Plated,(\d+),(\d+),PTH", r"TF.FileFunction,NonPlated,\1,\2,NPTH", s)
s = re.sub(r"TA\.AperFunction,Plated,PTH,(ViaDrill|ComponentDrill)", r"TA.AperFunction,NonPlated,NPTH,ComponentDrill", s)
open(p, "w").write(s)
assert "Plated,PTH" not in s and "MixedPlating" not in s
print("all holes marked NonPlated:", p)

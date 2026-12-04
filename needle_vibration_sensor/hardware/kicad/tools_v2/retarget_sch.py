#!/usr/bin/env python3
"""Turn the user's perfboard schematic into the v2 PCB schematic: same circuit, new footprints + titles."""
import re
import sys

path = sys.argv[1]
s = open(path).read()


def fp_for(ref):
    if ref.startswith("R"):
        return "Piezo_THT:R_Axial_P7.62"
    if ref == "C1":
        return "Piezo_THT:Film_P5"
    if ref in ("C3", "C4"):
        return "Piezo_THT:CP_Radial_D6.3_P2.50"
    if ref.startswith("C"):
        return "Piezo_THT:C_Disc_P5.08"
    if ref.startswith("D"):
        return "Piezo_THT:BAV199_SOT23"
    if ref.startswith("J"):
        return "Piezo_THT:Header_1x02"
    if ref.startswith("U"):
        return "Piezo_THT:DIP8"
    return None


# only placed symbol instances: "(symbol (lib_id ...)" blocks, each ending at its "(instances" entry
out, n, pos = [], 0, 0
for m in re.finditer(r'\(symbol \(lib_id "[^"]+"\)', s):
    end = s.index("(instances", m.end())
    block = s[m.start():end]
    ref = re.search(r'\(property "Reference" "([^"]+)"', block).group(1)
    new = fp_for(ref)
    if new is None or ref.startswith("#"):
        continue
    block2, k = re.subn(r'\(property "Footprint" "[^"]*"', f'(property "Footprint" "{new}"', block, count=1)
    assert k == 1, ref
    out.append(s[pos:m.start()] + block2)
    pos = end
    n += 1
s = "".join(out) + s[pos:]
rep = [
    ('(title "Piezo front end | perfboard assembly")', '(title "Piezo front end | v2 PCB, through-hole")'),
    ('(rev "D")', '(rev "v2")'),
    ('PIEZO VIBRATION FRONT END  /  PERFBOARD REV D', 'PIEZO VIBRATION FRONT END  /  v2 PCB (through-hole, from perfboard Rev D)'),
    ('SOT-23 adapter needed for breadboard.', 'Soldered directly on the v2 PCB (SOT-23 pads).'),
    ('Follow perfboard wiring guide; verify packages.', 'v2 PCB: through-hole parts as on the perfboard; verify packages.'),
]
for a, b in rep:
    assert a in s, a
    s = s.replace(a, b)
open(path, "w").write(s)
print("footprints set:", n)

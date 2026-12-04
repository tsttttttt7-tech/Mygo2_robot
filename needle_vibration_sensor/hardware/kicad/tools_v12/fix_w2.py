#!/usr/bin/env python3
"""v1.1 -> v1.2: give jumper W2 (+3V3) its own second hole and tie it to J2 pin 1 on top copper."""
import sys
import pcbnew

pcb = sys.argv[1]
b = pcbnew.LoadBoard(pcb)
mm = pcbnew.FromMM
OLD = (130.38, 108.75)     # W2 end that had no hole
NEW = (130.38, 107.75)     # new 0.8 mm hole, 2.5 mm from the existing W2 hole at (130.38, 105.25)
ref = [t for t in b.GetTracks() if t.GetClass() == "PCB_VIA" and t.GetNetname() == "+3V3"][0]
net = ref.GetNet()
done = 0
for t in b.GetTracks():
    if t.GetClass() == "PCB_TRACK" and b.GetLayerName(t.GetLayer()) == "JumperWires" and t.GetNetname() == "+3V3":
        for get, setp in ((t.GetStart, t.SetStart), (t.GetEnd, t.SetEnd)):
            p = get()
            if abs(pcbnew.ToMM(p.x) - OLD[0]) < 0.02 and abs(pcbnew.ToMM(p.y) - OLD[1]) < 0.02:
                setp(pcbnew.VECTOR2I(mm(NEW[0]), mm(NEW[1])))
                done += 1
assert done == 1, done
v = pcbnew.PCB_VIA(b)                       # same object type as the other 13 jumper holes
v.SetPosition(pcbnew.VECTOR2I(mm(NEW[0]), mm(NEW[1])))
v.SetWidth(ref.GetWidth())
v.SetDrill(ref.GetDrillValue())
v.SetViaType(ref.GetViaType())
v.SetLayerPair(ref.TopLayer(), ref.BottomLayer())
v.SetNet(net)
b.Add(v)
j21 = [p for f in b.GetFootprints() if f.GetReference() == "J2" for p in f.Pads() if p.GetNumber() == "1"][0]
t = pcbnew.PCB_TRACK(b)
t.SetStart(pcbnew.VECTOR2I(mm(NEW[0]), mm(NEW[1])))
t.SetEnd(j21.GetPosition())
t.SetWidth(mm(0.4))
t.SetLayer(pcbnew.F_Cu)
t.SetNet(net)
b.Add(t)
pcbnew.ZONE_FILLER(b).Fill(b.Zones())
pcbnew.SaveBoard(pcb, b)
pcbnew.WriteDRCReport(b, sys.argv[2], pcbnew.EDA_UNITS_MILLIMETRES, True)
print("W2 moved, hole added, J2.1 tied, zones refilled")

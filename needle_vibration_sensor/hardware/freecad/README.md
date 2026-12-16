# Mini Puck V3: small SURAG-style needle sensor (2-part casing)

**Size: Ø80 × 41.8 mm closed.** Two printed parts only:

| # | Part | What it is | Print |
|---|------|------------|-------|
| 1 | `Body_Case_and_Luer` (`stl/mp_body.stl`) | Case + **male Luer LOCK** (ISO 80369-7 taper + double-start thread), all one piece. The Luer sits in a socket in the floor, so nothing sticks out. | upright, 0.12 mm, 35% gyroid, brim 5 mm, **no supports** (4 h 24 min, 44 g) |
| 2 | `Cap_ScrewIn` (`stl/mp_cap.stl`) | Screw-in lid (internal thread Ø76 × 2.5 mm pitch, right-hand, **turn clockwise to close**) | flipped, flat disc on the bed, 0.15 mm, 30% (2 h, 25 g) |

Open **`Mini_Puck_V3.FCStd`** in FreeCAD 1.0+. In the model tree:
- `Casing_2_parts`: the 2 printable parts
- `Components_reference`: your parts as boxes (LiPo, SuperMini S3, TP4056, amp board, piezo, switch, foam), for checking only
- `Dimensions`: a spreadsheet with all the main sizes

Ready G-code for the Ender-3 V3 (PLA, Klipper `START_PRINT`): `../stl/gcode_ender3v3/mini_puck/`
1. `1_luer_test_PLA_0.1mm.gcode`: three small Luer test pieces (tip 3.90 / 3.96 / 4.02). **Print these first** and try them on your needle.
2. `2_body_with_luer_PLA_0.12mm.gcode`
3. `3_screw_cap_PLA_0.15mm.gcode`

## What goes where (bottom → top)

```
 z 41.8  ── cap top ───────────────────────────────
         cap screws in (thread z 33.8–38.8)
 z 33.8  ── cap underside presses on the foam pad
         foam pad 1.6–3 mm
 z 32.2  amplifier board 60×40 (parts hang down), sits on 4 corbels + corner guides
 z 17.6  LiPo 40×30×6 │ SuperMini S3 │ TP4056
 z 11.6  …on corner pegs + side guides (thin foam tape under each)
 z  9.0  piezo Ø27 glued brass-down on the pedestal (centring lip)
 z  0    floor + Luer socket (needle hub screws in from below)
```

- The SuperMini USB-C is at 58° and the TP4056 USB-C at 124°. Both have holes in the wall, so you can charge and flash with the cap on.
- The switch slot is at 240°, z 22.
- Vibration path: needle → Luer → solid floor/pedestal → piezo. The piezo sits straight above the needle.

## Assembly
1. Glue the piezo (brass side down) on the pedestal with thin CA or epoxy. Run its wires up.
2. Put a small piece of thin double-sided foam tape under the LiPo, SuperMini and TP4056. Push each one straight down between its pegs, with the USB-C ports lined up with the wall holes.
3. Push the switch into its slot and wire everything up.
4. Lay the amp board on the 4 corbels, parts facing down.
5. Put a 2–3 mm foam pad on the board. Screw the cap in **clockwise** until it is tight. The cap presses everything down, so nothing can rattle.

## Before you print
- **Measure your real boards.** The model assumes 1.5 mm free along the amp board edges and 6×6 mm free at each board corner (for the guides). If your board has parts right at a corner, tell me and I'll move the guides.
- Luer: print plate 1 first. Use the size that locks tight on your needle hub, and tell me if 3.96 isn't the best one. Some hubs have very wide ribs that could touch the socket mouth.
- PLA from an FDM printer is not medical-grade. Use this for bench and phantom tests only.

## Checks done (mesh, manifold3d)
- body and cap watertight; no part clashes with another
- cap seated: 0 overlap; unscrewing it over 2 turns: 0 overlap; the threads interlock
- Luer hub: seated 0; unscrews over 1 turn freely; a straight pull is blocked (it locks)
- each board can be lowered straight in without hitting anything

## Rebuild
`freecadcmd -c "exec(open('build_mini_puck.py').read())"` remakes the FCStd (without colours) and `stl/`.
Then run `python3 ../stl/gcode_ender3v3/make_gcode.py mini_puck` and `python3 ../stl/gcode_ender3v3/preview_gcode.py ../stl/gcode_ender3v3/mini_puck/*.gcode`.

`images/`: `freecad_*.png` are screenshots of the FreeCAD window; `view_*.png` are the 3D view only.

# Screw-lid puck: ESP32-S3 SuperMini, Ø83 × 35 mm

![render](puck_screw_render.png)

The case opens by hand with a knurled screw cap (M79 × 3 thread; turn it **clockwise to close**).
Underneath is a male **Luer-lock** stub (ISO 80369-7 size) that twists into the needle hub.

| Part | File | Notes |
|---|---|---|
| base + Luer stub | `ps_base.stl` | the piezo is glued flat (brass side down) inside the centring groove, right above the stub |
| shell | `ps_shell.stl` | 2 USB-C slots (SuperMini at 40°, charger at 120°), switch slot at 240° |
| tray 1 | `ps_tray1.stl` | LiPo 40×30×6 + SuperMini + TP4056 charger (foam tape) |
| tray 2 | `ps_tray2.stl` | your 60×40×14 amplifier hangs **under** it (foam tape + 2 zip ties) |
| cap | `ps_cap.stl` | screw lid; it presses the whole stack down so nothing rattles |
| Luer test | `luer_test_3.90/3.96/4.02.stl` | 1/2/3 notches = the tip Ø each piece was printed with |

Checks (`python3 make_puck_screw.py`):
* no clashes between parts
* the cap turns 3 full turns with no collisions
* the Luer simulation against a standard female hub: 5.5 mm of taper engaged, the hub lugs are captured, the hub face does not bottom out

## Printing (Creality Ender-3 V3, PLA): ready-made G-code in `../gcode_ender3v3/`

| # | File | Time | PLA |
|---|---|---|---|
| 1 | `1_luer_test_PLA_0.1mm.gcode` | 35 min | 3 g |
| 2 | `2_base_luer_PLA_0.1mm.gcode` | 1 h 25 min | 17 g |
| 3 | `3_shell_and_cap_PLA_0.15mm.gcode` | 4 h 47 min | 58 g |
| 4 | `4_trays_PLA_0.2mm.gcode` | 1 h 17 min | 18 g |

Profile `ender3v3_pla.ini`:
* nozzle 215 °C on the first layer, then 210 °C; bed 60 °C
* 4 perimeters, external perimeter speed 35 mm/s
* elephant-foot compensation 0.15 mm
* no supports needed
* uses the printer's own `START_PRINT` / `END_PRINT` macros (Creality OS / Klipper)

To rebuild after a change:

```
python3 make_puck_screw.py [--luer-tip 3.90]
python3 gcode_ender3v3/make_gcode.py
```

The second command needs `prusa-slicer`.

## Order

1. **Print the Luer test first.**
   1. Screw each test piece into a real needle or syringe hub.
   2. The best one goes in about ¾ turn, locks firmly and doesn't wobble.
   3. If it is the 1-notch piece (3.90) or the 3-notch piece (4.02), re-run with `--luer-tip 3.90` or `--luer-tip 4.02` and re-slice. The default is 3.96 (2 notches).
2. Print the base, then the shell and cap, then the trays.
3. Assembly:
   1. Glue the piezo onto the base with thin CA or epoxy.
   2. Drop the base into the shell, lining the notch up with the key rib.
   3. Add tray 1, then tray 2 with the amplifier hanging underneath.
   4. Screw the cap on clockwise.

Before printing, measure your actual parts against the sizes listed in the table above.
FDM PLA is not medical-grade or sterile, so use it for bench and phantom testing only.

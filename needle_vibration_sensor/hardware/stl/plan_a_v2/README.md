# Plan A V2: your Plan A tube, rebuilt with your parts, a screw cap and a real Luer lock

![V2](plan_a_v2_render.png)

## What I found in Plan_A_Compact_V1.FCStd

| Item | V1 | Problem | V2 |
|---|---|---|---|
| Luer-lock thread | 2 helices, pitch **1.85 mm**, groove Ø6.8–7.9 | ISO 80369-7 lock is **double-start, lead 5.0 mm** (2.5 mm between starts). A real needle hub's ears follow the 5 mm lead, so they jam after a fraction of a turn. Marked "PROVISIONAL / untested" in the file. | Lead 5.0 mm double-start, crest Ø7.0 / root Ø8.0 + 0.15 mm print clearance. Simulated against a standard hub: screws on, locks, unscrews |
| Luer taper | tip Ø3.98, 6 %, 7.5 mm | OK | Same, plus 3 test pieces (Ø3.90 / 3.96 / 4.02) |
| Front plate | 2 mm, part of the shell | Printed as a 58 mm "ceiling" (rough bridge), or upside down with the Luer on the bed. 2 mm also flexes like a drum skin | **Separate 3 mm base disc**, printed stub-up. The piezo face prints flat and smooth on the bed |
| Piezo | 50 mm (assumed from a screenshot); ceramic overlaps brass by 0.1 mm in the model | Not your part | **27 mm** (yours), in a centring groove |
| Controller | ESP32-S3-Zero | Not your part | **ESP32-S3 SuperMini** |
| Power | TP4056 + **MT3608 boost** (36×17×14 envelope) | The SuperMini's regulator runs straight from the LiPo, so the boost is not needed: one fewer board, less noise | TP4056 only |
| Battery | 36×24×6, 450 mAh, "unconfirmed" | | **40×30×6** (yours) |
| Lid | 3 × M2 screws into printed pilot holes | Wears out after a few openings | **Screw-on knurled cap** (M62.8 × 3, same thread as the tested puck) |
| USB | 2 wells in the rear cover, alignment "must be checked" | | USB-C openings in the side wall, with recesses for the plug body |
| Size | Ø62 × 76 (+ 9.5 Luer) | | **Ø67 × 71 (+ 8.5 Luer)**, about 8 mm shorter: less weight swinging on the needle |
| Kept | upright 60×40 board in edge rails, battery behind it, removable carrier, piezo bonded flat at the front | | same idea; the carrier is now one part (ring + rails + battery wall) |

## Parts (all print without supports)
| File | What it is |
|---|---|
| `pa_base.stl` | base disc + Luer lock (100 % infill). Glue the piezo here, brass down |
| `pa_carrier.stl` | ring + 2 rails + spine. The amplifier slides into the rails; the LiPo, SuperMini and charger tape (foam tape) onto the back of the spine |
| `pa_shell.stl` | tube with the outside thread, USB-C openings at 0° and 180°, switch slot at 270°, key rib at 90° |
| `pa_cap.stl` | screw cap; turn **clockwise** to close. It presses the carrier and base down (0.3 mm preload) |

G-code for the Ender-3 V3 + PLA is in `../gcode_ender3v3/plan_a_v2/` (print 1 → 4). There is a picture next to each file.

Checks (`python3 make_tube_screw.py`):
* no clashes between any part and any board
* all STLs watertight
* the cap unscrews 3 turns with zero overlap; turning it the wrong way jams

## Measure before printing
Default sizes: amplifier 60×40×14 (1.5 mm free along both long edges for the rails), LiPo 40×30×6, SuperMini 22.5×18×4.5, charger 26×17×5. If yours differ:

    python3 make_tube_screw.py --amp 60x40x14 --lipo 40x30x6 --s3 22.5x18x4.5 --chg 26x17x5
    python3 gcode_ender3v3/make_gcode.py plan_a_v2

# Wireless Sensor V1: battery needle sensor (2-part casing)

This was called Mini Puck V3. It runs on a LiPo battery, with a charger and an on/off switch. The USB-cable version without a battery is in `../wire_sensor/`.

**Size: Ø80 × 42.2 mm closed.** Piezo: **Ø50 mm**. Two printed parts only:

| # | Part | What it is | Print |
|---|------|------------|-------|
| 1 | `Body_Case_and_Luer` (`stl/wireless_body.stl`) | Case + **male Luer LOCK** (ISO 80369-7 taper + double-start thread), all one piece. The Luer sits in a socket in the floor, so nothing sticks out. | upright, 0.12 mm, 35% gyroid, brim 5 mm, **no supports** (6 h 37 min, 64 g) |
| 2 | `Cap_ScrewIn` (`stl/wireless_cap.stl`) | Screw-in lid (internal thread Ø76 × 2.5 mm pitch, right-hand, **turn clockwise to close**) | flipped, flat disc on the bed, 0.15 mm, 30% (2 h, 25 g) |
| 2b | `Cap_JAKA_Flange` (`stl/wireless_cap_jaka.stl`) | Same screw-in lid, with a Ø63 face that bolts to the **JAKA Zu tool flange** (ISO 9409-1-50-4-M6) | flipped, flange face on the bed, 0.15 mm, 50% (5 h 52 min, 56 g) |
| 2c | `Cap_Hand_Grip` (`stl/wireless_cap_grip.stl`) | Same screw-in lid, with a 72 mm handle (finger rings + knurl) for inserting the needle **by hand** | flipped, handle end on the bed, 0.15 mm, 25%, brim 5 mm (6 h 27 min, 76 g) |

**Choose one cap.** All three have the same thread, so any of them screws onto the same body.

Open **`Wireless_Sensor_V1.FCStd`** in FreeCAD 1.0+. In the model tree:
- `Casing_2_parts`: the 2 printable parts
- `Components_reference`: your parts as boxes (Ø50 piezo, amp board, LiPo, SuperMini S3, TP4056, switch, foam), for checking only
- `Dimensions`: a spreadsheet with all the main sizes

Ready G-code for the Ender-3 V3 (PLA, Klipper `START_PRINT`): `gcode_ender3v3/`
1. `1_luer_test_PLA_0.1mm.gcode`: three small Luer test pieces (tip 3.90 / 3.96 / 4.02). **Print these first** and try them on your needle.
2. `2_body_with_luer_PLA_0.12mm.gcode`
3. `3_screw_cap_PLA_0.15mm.gcode`: normal cap
4. `4_jaka_flange_cap_PLA_0.15mm.gcode`: robot cap (JAKA Zu)
5. `5_hand_grip_cap_PLA_0.15mm.gcode`: hand-grip cap

## The 3 caps
- **Normal** (`Cap_ScrewIn`): flat, 3 mm above the rim, knurled edge.
- **JAKA Zu** (`Cap_JAKA_Flange`): adds 13 mm above the rim. Its top face matches the robot's tool flange: 4 × Ø6.6 holes on a Ø50 circle (at 45°, 135°, 225°, 315°), plus a Ø6 dowel hole 7 mm deep on the circle at 0° (to line it up).
  - Bolts: **4 × M6 × 16 socket head** (DIN 912). They go in from the inside of the cap. The heads sit in Ø11.2 counterbores, so they stay clear of the foam pad.
  - Picture: `images/jaka_cap_assembly_v1.png`
  - Order: (1) bolt the cap alone to the flange, with a Ø6 pin in the dowel hole; (2) screw the body onto the cap.
  - Check your flange first: M6 thread depth ≥ 8 mm. There is no spigot for the Ø31.5 centring recess (so the cap prints without supports); the dowel pin does the centring.
  - The 4 counterbores and the 50% infill are for the robot load. Tighten the M6 bolts gently in PLA (about 3 N·m, not the 13 N·m used for steel).
- **Hand grip** (`Cap_Hand_Grip`): a handle 72 mm long, Ø28–32 with finger rings, and a cone down to the case. Hold it like a pen/screwdriver handle with the needle pointing down, and push straight. The needle, case and handle stay on one line, so your push goes straight into the needle.

## What goes where (bottom → top)

```
 z 42.2  ── cap top ───────────────────────────────
         cap screws in (thread z 34.2–39.2)
 z 34.2  ── cap underside presses on the foam pad
 z 32.6  foam pad 1.6 mm on the LiPo (use 3 mm pieces on the SuperMini / TP4056)
 z 26.6  LiPo 40×30×6 │ SuperMini S3 │ TP4056: lying on the BACK of the amp board
         (1 mm foam tape); their outer ends PUSH-FIT into cradles that stand on the floor
 z 25.6  amplifier board 60×40 back side; its parts hang DOWN toward the piezo
         (the board sits on 4 corbels and snaps between 8 crush ribs at the corners)
 z 11.6  lowest amp part (2 mm free above the piezo and its solder joints)
 z  9.6  piezo Ø50, glued brass-down on the Ø52 pedestal (centring lip + wire notch)
 z  0    floor + Luer socket (needle hub screws in from below)
```

- The 50 mm piezo covers the middle of the floor, so nothing stands on it. All cradles stand on the floor ring outside it.
- The piezo wires are very short: the amp board is right above the piezo.
- The SuperMini and TP4056 lie side by side, both USB-C ports facing the same side of the case. Each has a 13 × 7.5 mm hole in the wall that a USB-C plug fits through, so you can charge and flash with the cap on.
- The switch slot is at 270°, z 18 (under the LiPo edge).
- Vibration path: needle → Luer → solid pedestal → piezo.

## Wiring (3 wires to the amp)
| From | To |
|---|---|
| SuperMini 3V3 | amp +3.3 V |
| SuperMini GND | amp GND |
| amp OUT | SuperMini GPIO1 |
| LiPo → TP4056 B+/B− ; TP4056 OUT+ → switch → SuperMini 5V ; OUT− → GND | power |

Optional extras (not needed): GPIO2 through 4.7 kΩ / 10 kΩ (a second, scaled-down copy for very strong hits) and GPIO13 (insertion trigger from the robot).

## Assembly
1. Glue the piezo (brass side down) flat on the pedestal with thin epoxy or CA. Lead the brass wire through the notch in the lip.
2. Solder the piezo wires to the amp. Press the amp board, **parts down**, straight down between the corner ribs until it sits on the 4 corbels. It clicks in tight.
3. Push the switch into its slot from inside.
4. Stick 1 mm foam tape on the amp board back. Lay down the LiPo, SuperMini (25 × 18.2 × 4.1) and TP4056, with each USB-C port pushed up to its wall hole. Press each one's outer end down into its cradle: the crush ribs grip it, so it can't slide.
5. Wire everything. Put the foam pad on top, plus thicker foam on the two small boards. Screw the cap in **clockwise** until it is tight. The cap clamps the whole stack.

## Push-fit (no screws, no glue)
- Every board has its own pocket, 0.15 mm bigger than the board, with small vertical **crush ribs** that squeeze it by 0.3 mm. Press it in by hand and it stays put. The ribs have pointed tops that guide the board in.
- Hard to press in? Shave the ribs a little with a knife. Loose? Add a strip of tape on the board edge.
- Only the piezo is glued: it needs a solid bond to pick up vibration.

## Before you print
- **Measure your real boards.** The piezo is now Ø50 (ceramic assumed ~Ø37, total 0.55 mm thick). The model assumes 1.5 mm free along the amp board edges and 6×6 mm free at each board corner (for the guides). If your board has parts right at a corner, tell me and I'll move the guides.
- Luer: print plate 1 first. Use the size that locks tight on your needle hub, and tell me if 3.96 isn't the best one. Some hubs have very wide ribs that could touch the socket mouth.
- PLA from an FDM printer is not medical-grade. Use this for bench and phantom tests only.

## Checks done (mesh, manifold3d)
- body and all 3 caps watertight; no part clashes with another
- JAKA and grip caps: seated 0 overlap, unscrew 0 overlap (same thread as the normal cap)
- cap seated: 0 overlap; unscrewing it over 2 turns: 0 overlap; the threads interlock
- Luer hub: seated 0; unscrews over 1 turn freely; a straight pull is blocked (it locks)
- each board goes straight in; it only touches the crush ribs (0.3 mm squeeze each, as intended)

## Rebuild
`freecadcmd -c "exec(open('build_wireless_sensor.py').read())"` remakes the FCStd (without colours) and `stl/`.
Then run `python3 ../stl/gcode_ender3v3/make_gcode.py wireless_sensor` and `python3 ../stl/gcode_ender3v3/preview_gcode.py gcode_ender3v3/*.gcode`.

`images/`: `freecad_*.png` are screenshots of the FreeCAD window; `view_*.png` are the 3D view only.

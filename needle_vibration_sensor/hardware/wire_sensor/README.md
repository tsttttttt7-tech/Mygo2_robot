# Wire Sensor V1: USB-cable needle sensor (2-part casing)

The same sensor as `../wireless_sensor/`, but for use **on the USB-C cable only**: no LiPo, no charger and no switch.
The cable powers the ESP32-S3 SuperMini and carries the data to the PC (`needle_usb_v5.ino` + `needle_usb_v6.py`).

**Size: Ø80 × 40.3 mm closed** (body Ø80 × 37.3, 1.9 mm lower than the wireless version). Piezo: **Ø50 mm**.

| # | Part | What it is | Print |
|---|------|------------|-------|
| 1 | `Body_Case_and_Luer` (`stl/wire_body.stl`) | Case + **male Luer LOCK** in the floor, all one piece | upright, 0.12 mm, 35% gyroid, brim 5 mm, **no supports** (4 h 55 min, 51 g) |
| 2 | `Cap_ScrewIn` (`stl/wire_cap.stl`) | Normal screw-in cap, **turn clockwise to close** | flipped, 0.15 mm, 30% (2 h, 25 g) |
| 2b | `Cap_JAKA_Flange` (`stl/wire_cap_jaka.stl`) | Cap that bolts to the **JAKA Zu tool flange** (4 × M6 × 16 from inside + Ø6 dowel) | flipped, 0.15 mm, 50% (5 h 52 min, 56 g) |
| 2c | `Cap_Hand_Grip` (`stl/wire_cap_grip.stl`) | Cap with a 72 mm handle for inserting the needle **by hand** | flipped, 0.15 mm, 25%, brim 5 mm (6 h 27 min, 76 g) |

**Choose one cap.** The 3 caps have the same thread as the wireless version.

Open **`Wire_Sensor_V1.FCStd`** in FreeCAD 1.0+:
- `Casing_2_parts`: the body + the 3 caps
- `Components_reference`: piezo, amp board, SuperMini and foam, for checking only
- `Dimensions`: a spreadsheet with the main sizes

Ready G-code for the Ender-3 V3 (PLA): `gcode_ender3v3/`
1. `1_luer_test_PLA_0.1mm.gcode`: three Luer test pieces. **Print these first** and try them on your needle.
2. `2_body_with_luer_PLA_0.12mm.gcode`
3. `3_screw_cap_PLA_0.15mm.gcode`: normal cap
4. `4_jaka_flange_cap_PLA_0.15mm.gcode`: robot cap (JAKA Zu)
5. `5_hand_grip_cap_PLA_0.15mm.gcode`: hand-grip cap

Pictures: `images/wire_body_v1.png` (body from 6 angles, numbered), `images/view_*.png` (FreeCAD views).

## What changed from the wireless version
- Removed: the LiPo cradle, the charger cradle and its USB-C hole, the switch slot.
- The SuperMini sits **in the middle**, so its USB-C hole is in the middle of the back wall.
- The cap sits 1.9 mm lower: the tallest part on the amp board is now the SuperMini (4.1 mm) and not the LiPo (6 mm).
- Same Ø80 size: the 60 × 40 amp board (72 mm diagonal) needs it.

## Assembly (bottom → top)
1. Glue the piezo (brass side down) on the pedestal with thin epoxy or CA. Lead the brass wire through the notch in the lip.
2. Solder the piezo to the amp. Press the amp board, **parts down**, between the 4 corner guides until it sits on the corbels.
3. Stick 1 mm foam tape on the amp board back. Lay the SuperMini on it, USB-C end into its cradle, with the port right behind the wall hole.
4. Solder the 3 wires (3V3, GND, amp OUT → GPIO1).
5. Fill the space above the amp board with ~6 mm soft foam, leaving a cut-out for the SuperMini (the `FoamPad` object shows the shape). Screw the cap in **clockwise**.
6. Plug the USB-C cable in through the hole.

## Checks done (mesh, manifold3d)
- body and all 3 caps watertight
- the only contacts are the crush ribs squeezing the boards (0.3 mm, as intended)
- every cap: seated 0 overlap, unscrewing 2 turns 0 overlap; the Luer hub locks and unscrews freely

## Rebuild
`freecadcmd -c "exec(open('build_wire_sensor.py').read())"` remakes the FCStd (without colours) and `stl/`.
`build_wire_sensor.py` is the same file as `../wireless_sensor/build_wireless_sensor.py` with `VARIANT = "wire"`.
Then `python3 ../stl/gcode_ender3v3/make_gcode.py wire_sensor`.

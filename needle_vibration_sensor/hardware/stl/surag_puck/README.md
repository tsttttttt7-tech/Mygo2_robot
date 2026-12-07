# SURAG-style wireless puck (ESP32-S3)

This is one round head, **Ø79 × 45 mm** plus a 9 mm Luer stub, that twists straight onto the needle hub. Like SURAG (EP 4 417 134, Fig. 5), everything is inside: piezo, amplifier, ESP32-S3 (ADC + Wi-Fi), battery and charger.

**Vibration path:** needle → hub → Luer stub → stiff base plate → piezo. The piezo is glued brass-side down right above the stub, with no soft parts in between.

| Level | Part (STL) | Holds |
|---|---|---|
| bottom | `puck_base` (print **100 % infill**, stub up) | Luer stub, piezo glued in the 0.4 mm pocket (CA glue or epoxy, thin layer) |
| 1 | `puck_tray1` | flat LiPo 48×30×6 + 5 V charger board (USB-C through the wall) |
| 2 | `puck_tray2` | ESP32-S3 board (USB-C through the wall). **No pin headers**: solder the wires straight to the pads |
| 3 | `puck_tray3` | your 60×40×14 amplifier |
| top | `puck_lid` | 3 × M2×8 screws, 3 pins that clamp the stack, hole for the optional mark button |
| — | `puck_shell` | outer case, bottom flange, anti-rotation key, slide-switch slot |

Assembly:
1. Put the base into the shell from the top and line it up with the key.
2. Stack trays 1, 2 and 3 on their legs. Route the wires through the centre hole and the slot at 225°.
3. Screw on the lid. The screws press the whole stack and the base onto the flange, so nothing rattles.

Notes:
- **Weight:** about 100–110 g with all parts. The puck is heavy for a needle, so support the hub when you use it.
- **Run time:** about 3 h of live streaming on a 650 mAh LiPo.
- **Antenna:** the S3 PCB antenna sits under the amplifier, which is enough for a few metres in SoftAP mode.

Measure your parts and regenerate the STLs:

    python make_puck.py --piezo 27 --lipo 48x30x6 --s3 63.5x28.5 --amp 60x40x14 --chg 28x17

The script also checks every part against every board and reports clashes. It must print `clashes: none`.

Wiring: `hardware/wiring/wiring_S3_puck.png`.

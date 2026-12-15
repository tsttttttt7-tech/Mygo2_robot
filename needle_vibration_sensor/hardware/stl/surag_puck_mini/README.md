# SURAG-style puck: ESP32-S3 SuperMini version

One round head, **Ø79 × 36 mm** plus a 9 mm Luer stub, that goes straight onto the needle hub with everything inside. The tiny SuperMini lets the LiPo, ESP32 and charger share one tray, so the puck is 9 mm lower than the S3-devkit version.

**Vibration path:** needle → hub → Luer stub → stiff base plate → piezo. The piezo is glued brass-side down right above the stub.

| Level | STL | Holds |
|---|---|---|
| bottom | `pmini_base` (**100 % infill**, print stub up) | Luer stub; piezo glued in the 0.4 mm pocket |
| 1 | `pmini_tray1` | flat LiPo 40×30×6, ESP32-S3 SuperMini, charger board. Both USB-C ports face the wall |
| 2 | `pmini_tray2` | your 60×40×14 amplifier |
| top | `pmini_lid` | 3 × M2×8 screws; 3 pins clamp the whole stack |
| — | `pmini_shell` | case, Luer flange, anti-rotation key, 2 USB-C openings, slide-switch slot |

Wall openings (angles seen from above, 0° = +X):

| Angle | Opening |
|---|---|
| 40° | SuperMini USB-C, for programming |
| 120° | charger USB-C, for charging |
| 240° | slide switch |

Wiring: `hardware/wiring/wiring_S3_supermini_puck.png`.

**Power:** LiPo → charger B+/B− → charger OUT+ → switch → SuperMini **5V** pin. The SuperMini regulator works from the LiPo voltage (3.7–4.2 V) or from 5 V, so either kind of charger board is fine.

Firmware pins: GPIO1 direct, GPIO2 divider, GPIO13 trigger. They are set automatically for the S3.

Measure your parts, then regenerate the STLs:

    python make_puck_mini.py --lipo 40x30x6 --s3 22.5x18 --amp 60x40x14 --chg 26x17

The script checks every printed part against every board and must print `clashes: none`.

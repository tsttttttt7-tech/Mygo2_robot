# ESP32-S3 compact pod

The sensor is two pieces joined by a short (≤ 15 cm) shielded cable:

| Piece | Files | Size |
|---|---|---|
| Piezo head (clamps on the needle, piezo only) | `head/sensor_body.stl`, `head/sensor_lid.stl`, `head/sensor_bottom.stl` | 40 × 30 × 20 mm |
| Electronics pod | `pod_box.stl`, `pod_deck.stl`, `pod_lid.stl` | 88 × 58 × 42 mm (+ Ø7 corner columns) |

Pod layout:
- **Floor 1:** 18650 in a 1× holder at the front, the ESP32-S3 on rails at the back-left (USB-C through the left wall), and the 5 V charger at the back-right (USB-C through the back wall).
- **Deck plate:** rests on ledges.
- **Floor 2:** your 60 × 40 amplifier, the power switch (right wall), and the piezo cable hole (left wall).
- **Lid:** a 7 mm hole for the optional mark/trigger button (GPIO13), plus 4 × M2 screws into the corner columns.

Print in PETG or PLA at 0.2 mm, 3 walls, 20 % infill, without supports. Print the lid and deck flat.

**Measure your boards first.** Every size is an option:

    python make_pod_s3.py --bat 77x21x19 --s3 63.5x28.5 --amp 60x40x14 --chg 28x17
    python make_stl.py --pcb 20x12 --pcb-h 4 --out s3_pod/head

Wiring: `hardware/wiring/wiring_S3_pod.png`. Firmware: `firmware/needle_sensor` (compiles for the ESP32-S3 automatically).

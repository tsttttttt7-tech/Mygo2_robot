# Wiring: piezo → amplifier → ESP32 → battery + charger

![wiring](wiring_diagram.png)

## Parts (besides your amplifier board)
| Part | What to buy | Notes |
|---|---|---|
| ESP32 | ESP32 DevKit (WROOM-32, 30 or 38 pin) | GPIO34 = signal input (works with Wi-Fi on) |
| Battery | 1 × 18650 Li-ion 3.7 V, 2000-3000 mAh + holder | or a 1S LiPo ≥ 1000 mAh |
| Charger | **TP4056 module WITH protection** (DW01 + 8205A chips, has **OUT+/OUT−** pads), USB-C | the version with only B+/B− has no over-discharge protection |
| Boost | MT3608 adjustable boost module | set to **5.0 V** before use |
| Switch | small slide/toggle switch, ≥ 1 A | SW1 |
| Optional | 2 × 100 kΩ resistors | battery-level reading on GPIO35 |
| Wire | 22-24 AWG for power, 26-28 AWG for signals, **shielded 2-core** for the piezo | |

TP4056 and MT3608 modules are common maker-shop items. I did not check stock or prices online.

## Wire list
| # | From | To | Colour | Notes |
|---|---|---|---|---|
| 1 | Battery + | TP4056 **B+** | red | |
| 2 | Battery − | TP4056 **B−** | black | |
| 3 | TP4056 **OUT+** | SW1 | red | load always from OUT+/OUT− |
| 4 | SW1 | MT3608 **VIN+** | red | |
| 5 | TP4056 **OUT−** | MT3608 **VIN−** | black | |
| 6 | MT3608 **VOUT+** (5.0 V) | ESP32 **VIN** (5V) | red | |
| 7 | MT3608 **VOUT−** | ESP32 **GND** | black | |
| 8 | ESP32 **3V3** | Amplifier **J2.1** (hole A1) | orange | the ONLY supply for the amplifier |
| 9 | ESP32 **GND** | Amplifier **J2.2** (hole B1) | black | |
| 10 | Amplifier **J3.1** ADC_OUT (hole N19) | ESP32 **GPIO34** | green | keep < 15 cm |
| 11 | Amplifier **J3.2** GND (hole N20) | ESP32 **GND** | black | run next to wire 10 (twist them) |
| 12 | Piezo ceramic side | Amplifier **J1.1** (hole G1) | shield core | shielded cable, < 15 cm |
| 13 | Piezo brass side | Amplifier **J1.2** (hole H1) | shield braid | |
| 14 (opt.) | SW1 → MT3608 VIN+ node | 100 kΩ → **GPIO35** → 100 kΩ → GND | blue | GPIO35 reads VBAT / 2 |

## First power-up (in this order)
1. **Wires 1-5 only.** Switch SW1 ON and turn the MT3608 trimmer until VOUT reads **5.0 V** on a multimeter. Many modules arrive set to 9-28 V, which would destroy the ESP32.
2. SW1 OFF. Add wires 6-7. SW1 ON. ESP32 3V3 pin should read **3.3 V**.
3. SW1 OFF. Add wires 8-11 (amplifier). SW1 ON. J3.1 should read **~1.65 V** (the amplifier's resting level).
4. Add the piezo (12-13). Tap it gently and read GPIO34 in the ESP32 code: you should see spikes around ~1.65 V.

## Rules
- **Amplifier power only from the ESP32 3V3 pin**, never from the battery, TP4056 or MT3608. The MCP6002 is rated to 6 V max, and the amplifier is designed around a clean 3.3 V.
- Keep the **MT3608 and its wires ≥ 5 cm from the amplifier and the piezo cable**: it switches at about 1.2 MHz.
- All grounds meet at the ESP32 GND pins (one ground point).
- **SW1 OFF before plugging the ESP32 into the laptop's USB**, so the boost output and the USB 5 V don't fight.
- Charging: plug USB-C into the TP4056 (red LED = charging, blue/green = full). It can run while charging, but SW1 OFF charges faster and lets the TP4056 end the charge properly.
- The TP4056 charges at 1 A by default, which is fine for an 18650. For a LiPo under 1000 mAh, swap its R_PROG resistor (1.2 kΩ → 3 kΩ gives about 0.4 A).

## Battery life (estimate)
ESP32 streaming over Wi-Fi uses about 150-250 mA at 3.3 V. Through the regulator and the boost (about 85 %) that's about 0.3 A from the cell,
so **roughly 6-8 hours from a 2500 mAh 18650**. The amplifier itself uses only about 1 mA.

## Battery reading (optional wire 14), Arduino
```cpp
float vbat = analogReadMilliVolts(35) * 2 / 1000.0;   // volts; 4.2 = full, 3.3 = recharge soon
```
GPIO34 and GPIO35 are ADC1 pins, so both keep working with Wi-Fi on (ADC2 pins do not).

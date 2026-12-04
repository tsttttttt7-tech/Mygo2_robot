# Piezo MCP6002 - v2 PCB (through-hole)

A manufacturable 2-layer PCB of **your latest circuit, the perfboard version** (17 nets, 28 parts), using the same kind of
through-hole parts you planned for the perfboard. Nothing in the circuit was changed. Only the footprints are new.

## Your version history (what each ZIP contains)
| Version | What it is | Circuit | Status in that ZIP |
|---|---|---|---|
| **v0** (Rev A) | Schematic only | **One** MCP6002: C1 1 µF, R1 100k, R2 2.2M, two 1N4148 clamps, gain 11 (100k/10k), buffered 1.65 V VREF, R7 1k + C6 4.7n output RC (~34 kHz). 18 parts, 10 nets | Loaded by KiCad, nets checked. No PCB |
| **v1 schONLY** (Rev B) | Schematic only | **Two** MCP6002: added a 4th-order Sallen-Key low-pass (~9.9 kHz, 14.7k/1.2n/1n and 6.19k/6.8n/1n), BAV199 SOT-23 clamp, R1 22k, R2 4.7M, gain 22k/2.2k, supply filter R12 22Ω + C3 47µ, C4 22µ, R7 330Ω + C6 1n. 28 parts, 17 nets | Text-parsed only: KiCad was not available to that agent |
| **v1 pcb** (Rev C) | Same circuit as Rev B + routed PCB | SMD 1206 passives, DIP-8 op-amps, film C1 | 70 × 45 mm, DRC 0. (This is the ZIP you sent me earlier.) |
| **v1 perfboard** | Same circuit, hand-wired | Axial resistors, radial capacitors, **C3/C4 changed to electrolytic**, BAV199 on an adapter | 4 × 6 cm perfboard map, 52-wire list, 7-page soldering guide. Not a PCB |
| **v2 (this)** | **Perfboard circuit → real PCB** | Identical nets and values to the perfboard. Through-hole parts. BAV199 soldered directly on its SOT-23 pads (no adapter) | **56 × 38 mm**, routed, DRC 0 |

All three v1 ZIPs have **identical connectivity** (I checked by exporting each schematic's netlist with KiCad 7.0.11).

## v2 board
- **56 × 38 mm**, 2 layers, 1.6 mm. 131 of 135 track segments are on the top layer. GND pours on both layers, with stitching vias.
- Design rules taken from your v1 PCB project: 0.2 mm clearance, 0.5 mm copper-to-edge, 0.25 mm tracks, 0.6/0.3 mm vias.
- Signal flow left to right: J1 → C1 → R1 → D1/R2 → U1 (gain + VREF) → filter (R8/R9/C8/C9, U2A, R10/R11/C10/C11, U2B) → R7/C6 → J3.
- `Gerbers_Piezo_MCP6002_v2.zip` (copper, mask, silk, outline, drill) is ready for JLCPCB / PCBWay.

## Footprints (`Piezo_THT.pretty`)
| Parts | Footprint | Buy |
|---|---|---|
| R1-R12 | `R_Axial_P7.62`, 7.62 mm pitch (same spacing as your perfboard) | 1/4 W metal film, 1 % |
| C2, C6, C8-C12 | `C_Disc_P5.08` | ceramic disc / radial MLCC, 5 mm leads. C6, C8-C11 must be **C0G/NP0** |
| C3 (47 µF), C4 (22 µF) | `CP_Radial_D6.3_P2.50`, **square pad = +** | electrolytic ≥ 10 V, D5 or D6.3 mm |
| C1 (1 µF) | `Film_P5` (your Rev C footprint) | film box, 5 mm pitch, ≤ 9 × 5 mm body |
| U1, U2 | `DIP8` | MCP6002-I/P (+ sockets) |
| D1 | `BAV199_SOT23` | BAV199. **BAV99 fits the same pads** with the same pinout (pin 3 = IN, pins 1+2 = VREF) |
| J1-J3 | `Header_1x02` | header, or solder the wires straight in |

## Before ordering
1. Open `Piezo_MCP6002.kicad_pro` in KiCad, run **Inspect → ERC** (not available from kicad-cli 7), and look at the 3D view.
2. Compare your actual parts with the footprints, especially C1 (film body size) and C3/C4 (diameter).
3. E96 values (14.7k, 6.19k) can be hard to find in Baghdad. If you can't get them, tell me: the kit-value filter from Rev D
   (12k/390k/470p/47p, 33k/200k/470p/33p) can be dropped onto this same board.
4. The housing for this board is in `hardware/stl/v2_56x38/` (body 66 × 48 × 18.5 mm, 13 mm inside height for standing electrolytics).

## Files
`Piezo_MCP6002.kicad_pro/.kicad_sch/.kicad_pcb`, `Piezo_THT.pretty`, `Schematic.pdf`, `PCB_top_preview`, `PCB_bottom_preview`,
`PCB_routing_preview` (pours hidden), `PCB_assembly` (part references inside each outline), `BOM.csv`, `DRC.txt`,
`Validation.txt`, `Connectivity.txt`, `Gerbers_Piezo_MCP6002_v2.zip`.

## Validation
KiCad 7.0.11: DRC **0 violations, 0 unconnected pads, 0 footprint errors**. All 69 pads and 28 values/footprints match the netlist that
KiCad exports from the v2 schematic, and that netlist is identical (nets + values) to your perfboard schematic. No ERC, no hardware test.

Rebuild everything: `bash tools_v2/build_all_v2.sh` (`--place` re-runs the placement).

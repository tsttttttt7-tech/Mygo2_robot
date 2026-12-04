PIEZO AMPLIFIER PCB v1.2 - SINGLE-SIDED (34 x 24 mm, copper on top only, no vias)

CHANGES v1.1 -> v1.2 (circuit, parts and values unchanged)
  1. FIX: jumper W2 (+3V3) had a hole at only ONE end; its other end stopped on bare board
     1 mm from J2 pin 1 (KiCad counted it as connected through the bottom pad copper, which
     is not manufactured). The amplifier would have had no supply. W2 now runs 2.5 mm
     between two holes; the new 0.8 mm hole is tied to J2 pin 1 by a short top track.
     -> 14 jumper holes instead of 13. See images/8_v1.2_W2_fix_before_after.png
  2. FIX: the drill file said 'Plated / PTH' (KiCad exports jumper holes as vias) while the
     order notes say all holes are unplated. It now marks every hole NON-plated.
  3. NOTE: insert pin headers from the BACK (plastic under the board, pins up through the
     holes) and solder them on the top pads - from the top the plastic would cover the pads.
     Or solder the wires straight into J1/J2.
  images/7_assembly_top_labels.png is marked with the new W2 hole; images/2_pcb_layout_top_v1.2.png
  and 3_solder_mask_v1.2.png are rendered from the v1.2 data. The older images 2-6 and
  3d_model/piezo_amp.step still show v1.1 (one hole less).

==================================================================================

Same circuit as the perfboard P10 rev 2 (gain x11, mid-rail VREF, two Sallen-Key low-pass
stages, 330R + 1nF to the ESP32 ADC). Values changed so every resistor/capacitor comes from
the Ardunic 0603 kits; filters were re-calculated (-3 dB at 9.7 kHz instead of 9.4 kHz).

Connectors
  J1 (left, 2 pins)  : square pad = Piezo +,  other = Piezo GND
  J2 (right, 3 pins) : square pad = 3.3V,  middle = GND,  bottom = SIG -> ESP32 GPIO34

Folders
  ORDER_NOTES_for_PCB_maker.txt  send this + the gerber zip to the PCB maker
  gerbers_for_manufacturing/     piezo_amp_single_sided_gerbers_v1.2.zip
  BOM_parts_list.txt             what to buy and where (Ardunic kits + Al-Hekma)
  schematic.pdf                  full schematic
  images/                        schematic, layout top/bottom, copper, 3D views, assembly picture
  3d_model/piezo_amp.step        3D model
  kicad_project/                 open piezo_amp.kicad_pro in KiCad 7+
                                 (the layer "JumperWires" = the wire jumpers, it is NOT copper)
  assembly/                      BOM.csv, pick-and-place, assembly drawing PDF

Checks done (v1.2)
  - Schematic vs PCB pin by pin: 69 pins, 0 differences.
  - KiCad DRC: 0 errors, 0 unconnected pads (only 'library not found' notes on a PC without the
    standard KiCad libraries).
  - Every jumper end lands on its own 0.8 mm hole (14 holes) - checked from the PCB file.
  - Gerbers: only F.Cu, F.Mask, F.Silk, F.Paste, Edge.Cuts; all 14 jumper pads open in the mask;
    drill file: 14 x 0.8, 5 x 1.0, 2 x 2.2 mm, all marked non-plated.

Assembly order
  1. U1, U2 (pin-1 dot at the triangle), then D1, D2 (band toward the bottom edge).
  2. All 0603 resistors and capacitors (see images/7_assembly_top_labels.png for values).
  3. The 7 wire jumpers W1..W7 (14 holes): push a bare wire (cut resistor leg) through the holes from the
     BACK, keep it flat against the back, solder on the front pads, cut the ends.
     W4 and the W6/W7 chain go through 3 holes - solder all of them.
     W2 goes into its own 2nd hole next to J2 pin 1 - NOT into the J2 hole.
  4. Pin headers last, inserted from the BACK and soldered on top (or solder the wires directly).

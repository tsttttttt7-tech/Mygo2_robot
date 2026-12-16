# Testing the ESP32-S3 SuperMini

Both sketches compile for the ESP32-S3 with Arduino-ESP32 core 3.1.1. There are no errors.

## Wires for the bench test (no battery yet: power comes from the USB-C cable)

| From | To | Wire |
|---|---|---|
| Laptop USB | SuperMini USB-C | **data** cable (charge-only cables don't work) |
| SuperMini **3V3** | amplifier +3.3 V (J2.1) | orange / red |
| SuperMini **GND** | amplifier GND (J2.2) | black |
| amplifier OUT (J3.1) | SuperMini **GPIO1** | green |
| piezo | amplifier J1 (ceramic → J1.1, brass → J1.2) | short, under 15 cm |
| (optional) 3V3 | button → **GPIO13** | trigger test |
| (optional) amp OUT → 4.7 kΩ → GPIO2, and GPIO2 → 10 kΩ → GND | second "never clips" pin, only with `DUAL_PIN 1` | |

**The standard build is just 3 wires: 3V3, GND, OUT → GPIO1.** The firmware reads only GPIO1, at 80 000 samples/s.

Don't connect the LiPo/charger to the 5V pin while USB is plugged in.

## Way 1: Arduino IDE
1. Boards Manager: install "esp32 by Espressif" (version 3.x).
2. Tools menu:
   - Board: **ESP32S3 Dev Module**
   - **USB CDC On Boot: Enabled**
   - Flash Size: 4MB
   - PSRAM: Disabled (or "QSPI PSRAM" if your board has 2 MB)
3. Open `supermini_s3_test/supermini_s3_test.ino` and upload it. Open the Serial Monitor at 115200.
   - If the upload doesn't start: hold **BOOT**, tap **RST**, release BOOT, then upload again.
4. You should see:
   - the RGB LED cycling red → green → blue
   - chip info: "ESP32-S3, 2 cores"
   - a list of Wi-Fi networks (this proves the antenna works)
   - live readings: with the amp powered, **GPIO1 ≈ 1650 mV** at rest (the GPIO2 column shows random values when nothing is wired to it; ignore it)
   - tap the piezo → "signal on GPIO1"
   - press the button → the last column shows 1
5. Then upload `needle_sensor/needle_sensor.ino` with the same settings. That is the real live-streaming firmware.

## Way 2: no Arduino, just flash the ready .bin files
On the laptop, run `pip install esptool`, then:

    esptool.py --chip esp32s3 write_flash 0x0 bin_supermini_s3/1_supermini_s3_test_0x0.bin
    esptool.py --chip esp32s3 write_flash 0x0 bin_supermini_s3/2_needle_sensor_0x0.bin

Or use the web flasher in Chrome: https://espressif.github.io/esptool-js/ (address 0x0).

## Live test over the USB cable (no battery, no Wi-Fi)
1. Flash `needle_sensor` (file 2). Keep the USB cable plugged in: it powers the board and carries the data.
2. Close the Arduino Serial Monitor. Only one program can use the port.
3. On the laptop, run:

       pip install pyserial
       python software/live.py --ports                  # shows the port, e.g. COM5
       python software/live.py --serial COM5            # live view + puncture detection
       python software/receiver.py --serial COM5 --seconds 20 --out test.wav   # record a WAV

4. Tap the piezo and you'll see `PUNCTURE` lines. Data arrives at 80 000 samples/s.

## Live test over Wi-Fi (later, with the battery)
1. Connect the laptop's Wi-Fi to **NEEDLE-SENSOR** (password `needle1234`).
2. Run the same commands without `--serial`:

       python software/live.py
       python software/receiver.py --seconds 20

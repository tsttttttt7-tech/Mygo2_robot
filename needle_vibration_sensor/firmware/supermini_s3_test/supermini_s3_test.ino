/*
 * ESP32-S3 SuperMini - bench test (run this BEFORE needle_sensor.ino)
 *
 * Arduino IDE: board "ESP32S3 Dev Module", Tools -> USB CDC On Boot: "Enabled"  (needed for Serial Monitor),
 *              Flash Size 4MB, PSRAM "QSPI PSRAM" (or Disabled if your board has none). Serial Monitor 115200.
 *
 * What it checks:
 *   1. board alive   : on-board RGB LED (GPIO48) cycles red -> green -> blue; chip/flash/PSRAM info printed
 *   2. Wi-Fi radio   : scans nearby networks and prints signal strength (proves the ceramic antenna works)
 *   3. ADC pins      : GPIO1 (amp direct) and GPIO2 (amp through 4.7k/10k divider) in mV, plus noise
 *   4. trigger input : GPIO13 (0 = open, 1 = connected to 3V3)
 * Type  w  + Enter in the Serial Monitor to scan Wi-Fi again.
 */
#include <WiFi.h>

const int PIN_A = 1;      // amplifier OUT, direct
const int PIN_B = 2;      // amplifier OUT through 4.7k, with 10k to GND
const int PIN_TRIG = 13;  // robot trigger (3.3 V logic)
const int PIN_RGB = 48;   // on-board WS2812 LED

void scanWifi() {
  Serial.println("\nWi-Fi scan ...");
  int n = WiFi.scanNetworks();
  if (n <= 0) Serial.println("  no networks found (move closer to a router / phone hotspot and type w)");
  for (int i = 0; i < n && i < 10; i++)
    Serial.printf("  %2d  %-28s  %4d dBm  ch %d\n", i + 1, WiFi.SSID(i).c_str(), WiFi.RSSI(i), WiFi.channel(i));
  Serial.println(n > 0 ? "  -> Wi-Fi radio OK" : "");
  WiFi.scanDelete();
}

void stats(int pin, float &mean, float &noise, int &mn, int &mx) {   // 1000 samples
  double s = 0, s2 = 0; mn = 99999; mx = 0;
  for (int i = 0; i < 1000; i++) {
    int v = analogReadMilliVolts(pin);
    s += v; s2 += (double)v * v; if (v < mn) mn = v; if (v > mx) mx = v;
  }
  mean = s / 1000; noise = sqrt(fmax(0, s2 / 1000 - mean * mean));
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 30 && !Serial; i++) delay(100);   // wait up to 3 s for the USB serial port
  pinMode(PIN_TRIG, INPUT_PULLDOWN);
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);                         // 0 - ~3.1 V range (same as the streaming firmware)

  Serial.println("\n===== ESP32-S3 SuperMini test =====");
  Serial.printf("chip   : %s rev %d, %d cores, %d MHz\n", ESP.getChipModel(), ESP.getChipRevision(),
                ESP.getChipCores(), getCpuFrequencyMhz());
  Serial.printf("flash  : %u MB    PSRAM: %u KB    free RAM: %u KB\n", ESP.getFlashChipSize() >> 20,
                ESP.getPsramSize() >> 10, ESP.getFreeHeap() >> 10);
  Serial.printf("MAC    : %s\n", WiFi.macAddress().c_str());
  if (String(ESP.getChipModel()) != "ESP32-S3") Serial.println("!! this is NOT an ESP32-S3 (maybe a C3) - use the C3 pins");

  WiFi.mode(WIFI_STA);
  scanWifi();
  Serial.println("\n  GPIO1 (direct)       GPIO2 (divider)      GPIO13  | expected with the amp: GPIO1 ~1650 mV, GPIO2 ~1120 mV at rest");
}

void loop() {
  static uint32_t t = 0; static int c = 0;
  if (Serial.available() && Serial.read() == 'w') scanWifi();
  if (millis() - t < 500) return;
  t = millis();

  const uint8_t col[3][3] = {{20, 0, 0}, {0, 20, 0}, {0, 0, 20}};
  rgbLedWrite(PIN_RGB, col[c][0], col[c][1], col[c][2]);
  c = (c + 1) % 3;

  float ma, na, mb, nb; int a0, a1, b0, b1;
  stats(PIN_A, ma, na, a0, a1);
  stats(PIN_B, mb, nb, b0, b1);
  Serial.printf("  %4.0f mV (+-%4.1f)     %4.0f mV (+-%4.1f)     %d", ma, na, mb, nb, digitalRead(PIN_TRIG));
  if (a1 - a0 > 300) Serial.print("   <- signal on GPIO1 (tap the piezo!)");
  Serial.println();
}

// ESP32 piezo recorder - streams the amplifier output to the PC over USB serial.
//
// For: Arduino IDE + "esp32 by Espressif Systems" core 3.x (ESP-IDF 5.x), tested target 3.3.12
// Board: Tools > Board > esp32 > "ESP32 Dev Module"
//
// Wiring:  amplifier output -> GPIO34,  GND -> GND,  amplifier supply from 3V3
// Then close the Serial Monitor and run vibro_sensor.py on the PC.
//
// Amplifier tips (from the recordings):
//   - Bias the amplifier output at ~1.30 V (middle of the 0.15-2.45 V accurate ADC range).
//     The INFO line reports the measured rest voltage as rest=<mV>.
//   - With the bias centred, the gain must keep the biggest hits under +/-1.15 V at GPIO34.
//   - The background noise is mostly 50 Hz mains pickup: use shielded / twisted cable from
//     the piezo, ground everything at one point, keep the cable away from motor wiring.
//
// Sketch folder name must match the file name:  esp32_piezo_adc/esp32_piezo_adc.ino
//
// Protocol (PC -> ESP32, single characters):   (unchanged from the 2.0.16 version)
//   'I'  print an INFO line (sample rate + calibration table + rest voltage)
//   'S'  start streaming binary blocks
//   'X'  stop streaming (an empty block marks the end)
// Binary block (little-endian):
//   0xA5 0x5A | seq u16 | t_us u32 (micros at block end) | overflows u16 | n u16 | n samples, 12-bit packed (3 bytes per 2)
//
// How it samples: core 3.x removed the I2S "built-in ADC" mode used by the 2.0.x version of
// this sketch. It now uses the ESP-IDF adc_continuous driver (DMA), which clocks the ADC itself.
// The real ADC rate is still measured at boot and reported, so the PC script stays correct.

#include <Arduino.h>
#include <string.h>
#include "esp_adc/adc_continuous.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"

// ---------------- settings ----------------
static const uint32_t SAMPLE_RATE = 48000;            // output rate sent to the PC (S/s)
static const uint32_t OVERSAMPLE = 2;                 // ADC runs at SAMPLE_RATE x OVERSAMPLE, groups are averaged (less hiss)
                                                      // keep it a power of 2 and >= 2: on the classic ESP32 the DMA
                                                      // delivers samples swapped in pairs, averaging pairs hides that.
                                                      // Try 4 if your board keeps up (watch "ESP ovf" on the PC).
static const uint32_t BAUD = 921600;                  // 48 kS/s x 1.5 bytes = 72 kB/s fits in 921600 baud
static const adc_channel_t ADC_CH = ADC_CHANNEL_6;    // ADC1 channel 6 = GPIO34
static const int ADC_GPIO = 34;
static const adc_atten_t ATTEN = ADC_ATTEN_DB_12;     // ~0.15-2.45 V accurate range on the classic ESP32 (was "11 dB" in older cores)
static const int BLOCK = 256;                         // samples per serial block (must be even)

// ---------------- state ----------------
static adc_continuous_handle_t adcHandle = nullptr;
static adc_cali_handle_t caliHandle = nullptr;
static uint32_t fsOut = SAMPLE_RATE;                  // real output rate, set by calibrateRate()
static uint32_t restRaw = 0;                          // mean raw ADC value while idle (amplifier bias)
static volatile uint16_t overflows = 0;
static bool streaming = false;
static uint16_t seq = 0;
static uint16_t blockBuf[BLOCK];
static uint32_t acc = 0;                              // oversampling accumulator
static uint32_t accN = 0;
static int blockN = 0;
static uint16_t rd[512];                              // decoded samples from one read
static uint8_t rdBytes[1024];                         // raw DMA bytes from one read
static uint8_t pkt[12 + BLOCK * 3 / 2];

// Called by the driver when its internal buffer overflowed (we were too slow reading).
static bool IRAM_ATTR onPoolOvf(adc_continuous_handle_t handle, const adc_continuous_evt_data_t *edata, void *user_data) {
  overflows = overflows + 1;
  return false;
}

// If a setup step fails, print the reason forever (the PC script shows it) instead of silently rebooting.
static void check(esp_err_t err, const char *stage) {
  if (err == ESP_OK) return;
  while (true) {
    Serial.printf("ERR %s: %s (0x%x)\n", stage, esp_err_to_name(err), (unsigned)err);
    delay(1000);
  }
}

static void setupCalibration() {
  caliHandle = nullptr;
#if ADC_CALI_SCHEME_LINE_FITTING_SUPPORTED
  adc_cali_line_fitting_config_t c = {};
  c.unit_id = ADC_UNIT_1;
  c.atten = ATTEN;
  c.bitwidth = ADC_BITWIDTH_12;
  if (adc_cali_create_scheme_line_fitting(&c, &caliHandle) != ESP_OK) caliHandle = nullptr;
#endif
}

static void setupAdc(uint32_t rate) {
  adc_continuous_handle_cfg_t hc = {};
  hc.max_store_buf_size = 65536;                      // ~340 ms of data at 96 kS/s (survives USB hiccups)
  hc.conv_frame_size = 1024;
  check(adc_continuous_new_handle(&hc, &adcHandle), "adc_continuous_new_handle");

  adc_digi_pattern_config_t pat = {};
  pat.atten = ATTEN;
  pat.channel = (uint8_t)ADC_CH;
  pat.unit = ADC_UNIT_1;
  pat.bit_width = ADC_BITWIDTH_12;

  adc_continuous_config_t dc = {};
  dc.pattern_num = 1;
  dc.adc_pattern = &pat;
  dc.sample_freq_hz = rate;
  dc.conv_mode = ADC_CONV_SINGLE_UNIT_1;
  dc.format = ADC_DIGI_OUTPUT_FORMAT_TYPE1;
  check(adc_continuous_config(adcHandle, &dc), "adc_continuous_config");

  adc_continuous_evt_cbs_t cbs = {};
  cbs.on_pool_ovf = onPoolOvf;
  check(adc_continuous_register_event_callbacks(adcHandle, &cbs, nullptr), "adc_register_callbacks");
  check(adc_continuous_start(adcHandle), "adc_continuous_start");
}

// Read what the DMA has collected; returns the number of 12-bit samples placed in rd[].
static size_t readAdc(uint32_t timeoutMs) {
  uint32_t got = 0;
  if (adc_continuous_read(adcHandle, rdBytes, sizeof(rdBytes), &got, timeoutMs) != ESP_OK) return 0;
  size_t n = 0;
  for (uint32_t i = 0; i + 1 < got && n < sizeof(rd) / sizeof(rd[0]); i += SOC_ADC_DIGI_RESULT_BYTES) {
    uint16_t v;
    memcpy(&v, &rdBytes[i], 2);
    if ((v >> 12) != (uint16_t)ADC_CH) continue;      // top 4 bits = channel id: drop anything that is not GPIO34
    rd[n++] = v & 0x0FFF;                             // low 12 bits = ADC value
  }
  return n;
}

// Measure how many ADC samples per second really arrive from the DMA, and the resting level.
static float measureRate() {
  while (readAdc(0) > 0) {}                           // throw away stale buffers
  readAdc(100);
  uint32_t t0 = micros();
  uint64_t n = 0, sum = 0;
  while (micros() - t0 < 1000000UL) {
    size_t k = readAdc(50);
    for (size_t i = 0; i < k; i++) sum += rd[i];
    n += k;
  }
  uint32_t t1 = micros();
  overflows = 0;
  restRaw = n ? (uint32_t)(sum / n) : 0;
  return (float)n * 1e6f / (float)(t1 - t0);
}

static void calibrateRate() {
  float flat = measureRate();
  if (flat < 1000.0f) {
    Serial.println("ERR no samples arrived from the ADC DMA; using nominal rate");
    fsOut = SAMPLE_RATE;
    return;
  }
  fsOut = (uint32_t)(flat / OVERSAMPLE + 0.5f);
}

static int rawToMv(int raw) {
  int mv = -1;                                        // -1 tells the PC script "not calibrated"
  if (caliHandle && adc_cali_raw_to_voltage(caliHandle, raw, &mv) != ESP_OK) mv = -1;
  return mv;
}

// INFO line: sample rate, pin, rest voltage (mV, -1 = unknown) and raw->mV calibration table
// at raw = 0, 256, ..., 3840, 4095. cal= stays the LAST token (older PC scripts expect that).
static void printInfo() {
  Serial.printf("INFO fs=%lu baud=%lu pin=GPIO%d atten=12dB block=%d os=%lu rest=%d cal=", (unsigned long)fsOut,
                (unsigned long)BAUD, ADC_GPIO, BLOCK, (unsigned long)OVERSAMPLE, rawToMv((int)restRaw));
  for (int i = 0; i <= 16; i++) {
    Serial.printf("%d%s", rawToMv(min(i * 256, 4095)), i < 16 ? "," : "\n");
  }
}

static void sendBlock(int n) {
  uint32_t t = micros();
  uint16_t ovf = overflows;
  pkt[0] = 0xA5;
  pkt[1] = 0x5A;
  pkt[2] = seq & 0xFF;
  pkt[3] = seq >> 8;
  pkt[4] = t & 0xFF;
  pkt[5] = (t >> 8) & 0xFF;
  pkt[6] = (t >> 16) & 0xFF;
  pkt[7] = t >> 24;
  pkt[8] = ovf & 0xFF;
  pkt[9] = ovf >> 8;
  pkt[10] = n & 0xFF;
  pkt[11] = n >> 8;
  uint8_t *p = pkt + 12;
  for (int k = 0; k < n; k += 2) {  // two 12-bit samples -> three bytes
    uint16_t a = blockBuf[k], b = blockBuf[k + 1];
    *p++ = a & 0xFF;
    *p++ = ((a >> 8) & 0x0F) | ((b & 0x0F) << 4);
    *p++ = (b >> 4) & 0xFF;
  }
  Serial.write(pkt, 12 + n * 3 / 2);
  seq++;
}

static void startStream() {
  seq = 0;
  blockN = 0;
  acc = accN = 0;
  overflows = 0;
  streaming = true;     // the ADC keeps running; data is just discarded while idle
}

static void stopStream() {
  streaming = false;
  sendBlock(0);         // empty block = end marker
}

void setup() {
  Serial.setTxBufferSize(8192);   // must come before begin(); lets loop() keep reading the ADC while USB drains
  Serial.begin(BAUD);
  delay(100);
  Serial.println("BOOT esp32_piezo_adc (calibrating ADC rate, ~3 s)");
  setupCalibration();
  setupAdc(SAMPLE_RATE * OVERSAMPLE);
  calibrateRate();      // takes about 1-2 seconds
  printInfo();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'S' && !streaming) startStream();
    else if (c == 'X' && streaming) stopStream();
    else if (c == 'I' && !streaming) printInfo();
  }

  size_t n = readAdc(20);
  if (n == 0) return;
  if (!streaming) return;                             // keep the DMA drained while idle

  for (size_t i = 0; i < n; i++) {
    acc += rd[i];
    if (++accN < OVERSAMPLE) continue;
    blockBuf[blockN++] = (acc + OVERSAMPLE / 2) / OVERSAMPLE;   // average -> one output sample
    acc = accN = 0;
    if (blockN == BLOCK) {
      sendBlock(BLOCK);
      blockN = 0;
    }
  }
}

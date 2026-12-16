/*
 * Wireless piezo needle sensor - LIVE streaming firmware (Arduino-ESP32 core 3.x, ESP-IDF 5.x drivers)
 *
 * DEFAULT = 3-wire build: amp OUT -> one ADC pin (A), 80 kSPS.          Wires: 3V3, GND, OUT -> A.
 * Optional DUAL_PIN 1: also read B = OUT through a 4.7k/10k divider (x0.68, never clips), 2 x 40 kSPS;
 * the laptop (receiver.py / live.py) then merges them: A where it is in range, scaled B where A would clip.
 *
 * Board is detected automatically:              A (direct)        B (divider)       robot trigger
 *   ESP32-C3 SuperMini                          GPIO3 (ADC1_CH3)  GPIO4 (ADC1_CH4)  GPIO10
 *   classic ESP32 (DevKit, WROOM-32)            GPIO34 (ADC1_CH6) GPIO35 (ADC1_CH7) GPIO27
 *   ESP32-S3 (DevKit, CAM, SuperMini)           GPIO1 (ADC1_CH0)  GPIO2 (ADC1_CH1)  GPIO13
 *     (S3 CAM boards: if your board has an LED on GPIO2, set S3_DIV_GPIO to 3 and wire the divider to GPIO3)
 *   (ESP32-C3: do NOT use GPIO2/8/9 for the signal - they are boot strapping pins)
 *
 * ADC_MODE 0 : internal 12-bit ADC, DMA (1 pin 80 kSPS, or 2 pins x 40 kSPS)    ADC_MODE 1 : PCM1808 24-bit over I2S (ESP32 / ESP32-S3 only)
 *
 * Low latency: 5 ms packets, acquisition task pinned to its own core on dual-core chips,
 * Wi-Fi power-save off, SoftAP (no router in the path). Typical sensor-to-laptop delay: ~10-20 ms.
 *
 * TWO ways to get the data (both work at the same time):
 *   USB cable: python software/live.py --serial COM5      (any port name; no battery or Wi-Fi needed)
 *   Wi-Fi    : join "NEEDLE-SENSOR" (password needle1234), then python software/live.py
 * Over USB each packet is sent as  uint16 length | packet  once the laptop has written "hello" to the port.
 *
 * Packet (little endian):  'N''D''L''1' | uint32 seq | uint32 fs | uint8 fmt | uint8 nch | uint8 trig | uint8 rsv | payload
 *   fmt 1 = uint16 raw 12-bit ADC codes     fmt 2 = int24 packed, interleaved channels
 */
#include <WiFi.h>
#include <WiFiUdp.h>

#define ADC_MODE 0            // 0 = internal ADC, 1 = PCM1808
#ifndef DUAL_PIN
  #define DUAL_PIN 0          // 0 = only pin A (3 wires: 3V3, GND, OUT->GPIO1 on the S3); 1 = A + divider on B
#endif

// ---------------- pins per chip ----------------
#if CONFIG_IDF_TARGET_ESP32
  #define ADC_CH_A    ADC_CHANNEL_6   // GPIO34 direct
  #define ADC_CH_B    ADC_CHANNEL_7   // GPIO35 via divider
  #define PIN_TRIG    27              // optional sync input from the robot (3.3 V, HIGH = inserting)
  #define PIN_MCLK    0               // PCM1808 SCK: classic ESP32 can output MCLK only on GPIO0/1/3
  #define PIN_BCK     26
  #define PIN_LRCK    25
  #define PIN_DIN     33
  #define ACQ_CORE    1
#elif CONFIG_IDF_TARGET_ESP32S3
  #define ADC_CH_A    ADC_CHANNEL_0   // GPIO1 direct
  #ifndef S3_DIV_GPIO
    #define S3_DIV_GPIO 2             // 2 (default) or 3 if GPIO2 drives an on-board LED
  #endif
  #if S3_DIV_GPIO == 3
    #define ADC_CH_B  ADC_CHANNEL_2   // GPIO3 via divider
  #else
    #define ADC_CH_B  ADC_CHANNEL_1   // GPIO2 via divider
  #endif
  #define PIN_TRIG    13              // GPIO13 exists on every S3 board incl. the SuperMini (no GPIO42 there)
  #define PIN_MCLK    38
  #define PIN_BCK     39
  #define PIN_LRCK    40
  #define PIN_DIN     41
  #define ACQ_CORE    1
#elif CONFIG_IDF_TARGET_ESP32C3
  #define ADC_CH_A    ADC_CHANNEL_3   // GPIO3 direct
  #define ADC_CH_B    ADC_CHANNEL_4   // GPIO4 via divider
  #define PIN_TRIG    10
  #define ACQ_CORE    0               // single core
  #if ADC_MODE == 1
    #error "PCM1808 mode is not set up for the ESP32-C3 (use ADC_MODE 0)"
  #endif
#else
  #error "Unsupported chip"
#endif

static const char *AP_SSID = "NEEDLE-SENSOR";
static const char *AP_PASS = "needle1234";
static const uint16_t PORT = 5005;

WiFiUDP udp;
IPAddress client;
volatile bool haveClient = false, serClient = false;
uint32_t lastSerHello = 0;
uint32_t seq = 0, lastHello = 0;
uint8_t pkt[1472];

static void putHeader(uint32_t fs, uint8_t fmt, uint8_t nch) {
  memcpy(pkt, "NDL1", 4);
  memcpy(pkt + 4, &seq, 4);
  memcpy(pkt + 8, &fs, 4);
  pkt[12] = fmt; pkt[13] = nch; pkt[14] = digitalRead(PIN_TRIG); pkt[15] = 0;
}

static void pollClient() {                       // laptop sends "hello" -> we stream to it
  int n = udp.parsePacket();
  if (n > 0) {
    char b[16]; udp.read(b, sizeof(b));
    client = udp.remoteIP(); haveClient = true; lastHello = millis();
  }
  if (haveClient && millis() - lastHello > 5000) haveClient = false;   // laptop gone
  if (Serial.available()) {                      // same "hello" over the USB cable -> stream over USB
    while (Serial.available()) Serial.read();
    serClient = true; lastSerHello = millis();
  }
  if (serClient && millis() - lastSerHello > 5000) serClient = false;
}

static void sendPacket(size_t len) {
  if (haveClient) {
    udp.beginPacket(client, PORT);
    udp.write(pkt, len);
    udp.endPacket();
  }
  if (serClient && Serial.availableForWrite() >= (int)len + 2) {   // never block the sampling
    uint16_t L = len;
    Serial.write((uint8_t *)&L, 2);
    Serial.write(pkt, len);
  }
  seq++;
}

#if ADC_MODE == 0
// ======================================================================== internal ADC, 1 or 2 channels (DMA)
#include "esp_adc/adc_continuous.h"
static const int NCH = DUAL_PIN ? 2 : 1;
static const uint32_t FS = 80000 / NCH;          // per channel: 80k conversions/s in total (C3 max is 83.3k)
static const int PAIRS_PER_PKT = 400 / NCH;      // 5 ms per packet, 800 bytes payload
adc_continuous_handle_t adc;
uint8_t raw[2 * PAIRS_PER_PKT * SOC_ADC_DIGI_RESULT_BYTES];
uint16_t bufA[2 * PAIRS_PER_PKT], bufB[2 * PAIRS_PER_PKT];
int nA = 0, nB = 0;                              // samples waiting (carried over between DMA frames)

void setupAcq() {
  adc_continuous_handle_cfg_t hc = {};
  hc.max_store_buf_size = 16 * sizeof(raw);
  hc.conv_frame_size = sizeof(raw);
  ESP_ERROR_CHECK(adc_continuous_new_handle(&hc, &adc));

  adc_digi_pattern_config_t pat[2] = {};
  const adc_channel_t ch[2] = {ADC_CH_A, ADC_CH_B};
  for (int i = 0; i < NCH; i++) {
    pat[i].atten = ADC_ATTEN_DB_12;
    pat[i].channel = ch[i];
    pat[i].unit = ADC_UNIT_1;
    pat[i].bit_width = SOC_ADC_DIGI_MAX_BITWIDTH;
  }
  adc_continuous_config_t cfg = {};
  cfg.pattern_num = NCH;
  cfg.adc_pattern = pat;
  cfg.sample_freq_hz = NCH * FS;                 // total conversions per second (alternating A, B if dual)
  cfg.conv_mode = ADC_CONV_SINGLE_UNIT_1;
#if CONFIG_IDF_TARGET_ESP32
  cfg.format = ADC_DIGI_OUTPUT_FORMAT_TYPE1;
#else
  cfg.format = ADC_DIGI_OUTPUT_FORMAT_TYPE2;
#endif
  ESP_ERROR_CHECK(adc_continuous_config(adc, &cfg));
  ESP_ERROR_CHECK(adc_continuous_start(adc));
}

void acquireAndSend() {
  uint32_t got = 0;
  if (adc_continuous_read(adc, raw, sizeof(raw), &got, 50) != ESP_OK) return;
  for (uint32_t i = 0; i + SOC_ADC_DIGI_RESULT_BYTES <= got; i += SOC_ADC_DIGI_RESULT_BYTES) {
    adc_digi_output_data_t *d = (adc_digi_output_data_t *)&raw[i];
#if CONFIG_IDF_TARGET_ESP32
    uint32_t chn = d->type1.channel, val = d->type1.data;
#else
    uint32_t chn = d->type2.channel, val = d->type2.data;
#endif
    if (chn == ADC_CH_A && nA < 2 * PAIRS_PER_PKT) bufA[nA++] = val;      // sorted by channel id, so a
    else if (chn == ADC_CH_B && nB < 2 * PAIRS_PER_PKT) bufB[nB++] = val; // frame starting mid-pair is fine
  }
  while (NCH == 1 && nA >= PAIRS_PER_PKT) {      // single pin: A only
    putHeader(FS, 1, 1);
    memcpy(pkt + 16, bufA, 2 * PAIRS_PER_PKT);
    sendPacket(16 + 2 * PAIRS_PER_PKT);
    memmove(bufA, bufA + PAIRS_PER_PKT, (nA - PAIRS_PER_PKT) * 2); nA -= PAIRS_PER_PKT;
  }
  while (NCH == 2 && nA >= PAIRS_PER_PKT && nB >= PAIRS_PER_PKT) {
    putHeader(FS, 1, 2);
    uint16_t *out = (uint16_t *)(pkt + 16);
    for (int k = 0; k < PAIRS_PER_PKT; k++) { out[2 * k] = bufA[k]; out[2 * k + 1] = bufB[k]; }
    sendPacket(16 + 4 * PAIRS_PER_PKT);
    memmove(bufA, bufA + PAIRS_PER_PKT, (nA - PAIRS_PER_PKT) * 2); nA -= PAIRS_PER_PKT;
    memmove(bufB, bufB + PAIRS_PER_PKT, (nB - PAIRS_PER_PKT) * 2); nB -= PAIRS_PER_PKT;
  }
}

#else
// ======================================================================== PCM1808 over I2S
#include "driver/i2s_std.h"
static const uint32_t FS = 48000;
static const int FRAMES_PER_PKT = 240;           // 5 ms, 2 ch x 3 bytes x 240 = 1440 bytes payload
i2s_chan_handle_t rx;
int32_t buf[FRAMES_PER_PKT * 2];

void setupAcq() {
  i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  cc.dma_desc_num = 8;
  cc.dma_frame_num = FRAMES_PER_PKT;
  ESP_ERROR_CHECK(i2s_new_channel(&cc, NULL, &rx));

  i2s_std_config_t sc = {};
  sc.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(FS);
  sc.clk_cfg.mclk_multiple = I2S_MCLK_MULTIPLE_256;          // 12.288 MHz system clock
  sc.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO);  // BCK = 64 fs
  sc.gpio_cfg.mclk = (gpio_num_t)PIN_MCLK;
  sc.gpio_cfg.bclk = (gpio_num_t)PIN_BCK;
  sc.gpio_cfg.ws = (gpio_num_t)PIN_LRCK;
  sc.gpio_cfg.dout = I2S_GPIO_UNUSED;
  sc.gpio_cfg.din = (gpio_num_t)PIN_DIN;
  ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx, &sc));
  ESP_ERROR_CHECK(i2s_channel_enable(rx));
}

void acquireAndSend() {
  size_t got = 0;
  if (i2s_channel_read(rx, buf, sizeof(buf), &got, 50) != ESP_OK) return;
  putHeader(FS, 2, 2);
  uint8_t *p = pkt + 16;
  int n = got / 4;
  for (int i = 0; i < n; i++) {
    int32_t s = buf[i] >> 8;                     // 24-bit sample, MSB-aligned in 32-bit slot
    *p++ = s & 0xFF; *p++ = (s >> 8) & 0xFF; *p++ = (s >> 16) & 0xFF;
  }
  sendPacket(16 + 3 * n);
}
#endif

// acquisition + sending runs in its own high-priority task (on its own core on dual-core chips)
static void acqTask(void *) {
  for (;;) {
    pollClient();
    acquireAndSend();
  }
}

void setup() {
  Serial.setTxBufferSize(16384);                 // ~50 ms of data: rides over USB hiccups
  Serial.begin(115200);                          // native USB: the real speed is USB full-speed, not 115200
  pinMode(PIN_TRIG, INPUT_PULLDOWN);
  setCpuFrequencyMhz(160);                       // 160 MHz is plenty (ADC/I2S run on DMA): ~20 mA less, longer battery life
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS, 6);              // channel 6; laptop connects directly, no router
  WiFi.setSleep(false);                          // no Wi-Fi power-save = no 100 ms stalls
  WiFi.setTxPower(WIFI_POWER_11dBm);             // short range is enough; less RF noise into the ADC
  udp.begin(PORT);
  setupAcq();
  xTaskCreatePinnedToCore(acqTask, "acq", 8192, NULL, 10, NULL, ACQ_CORE);
  Serial.printf("AP %s ready at %s, fs=%u Hz, mode %d\n", AP_SSID, WiFi.softAPIP().toString().c_str(),
                (unsigned)FS, ADC_MODE);
}

void loop() {
  vTaskDelay(1000);                              // all work happens in acqTask
}

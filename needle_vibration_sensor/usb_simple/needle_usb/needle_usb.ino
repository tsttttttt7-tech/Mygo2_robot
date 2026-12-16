/*
 * Needle piezo sensor - ESP32-S3 SuperMini - USB cable version (no battery, no Wi-Fi)
 *
 * Wires:  SuperMini 3V3 -> amp +3.3V    SuperMini GND -> amp GND    amp OUT -> SuperMini GPIO1
 *
 * Arduino IDE  (Tools menu):
 *   Board: "ESP32S3 Dev Module"   USB CDC On Boot: "Enabled"   Flash Size: 4MB   PSRAM: Disabled
 *   (Boards Manager: "esp32 by Espressif Systems" 3.x)
 *
 * What it does: reads GPIO1 with the ADC at 80 000 samples/s (DMA, no gaps) and sends the samples over the
 * USB cable to needle_usb.py. It starts sending after the PC writes "hello" (the Python script does that),
 * so the Serial Monitor only shows one text line.
 *
 * USB frame:  uint16 length | 'N''D''L''1' | uint32 seq | uint32 fs | uint8 fmt=1 | uint8 nch=1 | uint8 0 | uint8 0
 *             | 400 x uint16 raw 12-bit ADC codes (5 ms)
 */
#include "esp_adc/adc_continuous.h"

static const uint32_t FS = 80000;                // samples per second
static const int N = 400;                        // samples per frame = 5 ms
static const adc_channel_t ADC_CH = ADC_CHANNEL_0;   // ADC1 channel 0 = GPIO1 on the ESP32-S3

adc_continuous_handle_t adc;
uint8_t raw[N * SOC_ADC_DIGI_RESULT_BYTES];
uint16_t samples[2 * N];
int ns = 0;
uint8_t frame[2 + 16 + 2 * N];
uint32_t seq = 0, lastHello = 0;
bool streaming = false;

void setupAdc() {
  adc_continuous_handle_cfg_t hc = {};
  hc.max_store_buf_size = 16 * sizeof(raw);
  hc.conv_frame_size = sizeof(raw);
  ESP_ERROR_CHECK(adc_continuous_new_handle(&hc, &adc));

  adc_digi_pattern_config_t pat = {};
  pat.atten = ADC_ATTEN_DB_12;                   // 0 .. ~3.1 V input range
  pat.channel = ADC_CH;
  pat.unit = ADC_UNIT_1;
  pat.bit_width = SOC_ADC_DIGI_MAX_BITWIDTH;     // 12 bit

  adc_continuous_config_t cfg = {};
  cfg.pattern_num = 1;
  cfg.adc_pattern = &pat;
  cfg.sample_freq_hz = FS;
  cfg.conv_mode = ADC_CONV_SINGLE_UNIT_1;
  cfg.format = ADC_DIGI_OUTPUT_FORMAT_TYPE2;
  ESP_ERROR_CHECK(adc_continuous_config(adc, &cfg));
  ESP_ERROR_CHECK(adc_continuous_start(adc));
}

void checkPc() {                                  // PC writes "hello" about once a second while it listens
  if (Serial.available()) {
    while (Serial.available()) Serial.read();
    streaming = true;
    lastHello = millis();
  }
  if (streaming && millis() - lastHello > 5000) streaming = false;   // PC script stopped
}

void sendFrame() {
  uint16_t len = 16 + 2 * N;
  memcpy(frame, &len, 2);
  memcpy(frame + 2, "NDL1", 4);
  memcpy(frame + 6, &seq, 4);
  memcpy(frame + 10, &FS, 4);
  frame[14] = 1; frame[15] = 1; frame[16] = 0; frame[17] = 0;
  memcpy(frame + 18, samples, 2 * N);
  if (streaming && Serial.availableForWrite() >= (int)sizeof(frame))   // never block the sampling
    Serial.write(frame, sizeof(frame));
  seq++;                                          // counts every frame, so the PC can see any it missed
}

static void adcTask(void *) {
  for (;;) {
    checkPc();
    uint32_t got = 0;
    if (adc_continuous_read(adc, raw, sizeof(raw), &got, 50) != ESP_OK) continue;
    for (uint32_t i = 0; i + SOC_ADC_DIGI_RESULT_BYTES <= got; i += SOC_ADC_DIGI_RESULT_BYTES) {
      adc_digi_output_data_t *d = (adc_digi_output_data_t *)&raw[i];
      if (d->type2.channel == ADC_CH && ns < 2 * N) samples[ns++] = d->type2.data;
    }
    while (ns >= N) {
      sendFrame();
      memmove(samples, samples + N, (ns - N) * 2);
      ns -= N;
    }
  }
}

void setup() {
  Serial.setTxBufferSize(16384);                 // ~50 ms of data, rides over USB hiccups
  Serial.begin(115200);                          // native USB: real speed is USB full-speed
  setupAdc();
  xTaskCreatePinnedToCore(adcTask, "adc", 8192, NULL, 10, NULL, 1);
  delay(500);
  Serial.println("needle_usb ready: GPIO1, 80000 samples/s. Run needle_usb.py on the PC.");
}

void loop() {
  if (!streaming)                                // while waiting for the PC, say hello every 2 s
    Serial.println("needle_usb ready: GPIO1, 80000 samples/s. Run needle_usb.py on the PC.");
  vTaskDelay(2000);                              // the sampling work happens in adcTask
}

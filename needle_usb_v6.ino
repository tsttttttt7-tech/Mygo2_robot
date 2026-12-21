/*
 * Needle piezo sensor - ESP32-S3 SuperMini - USB cable version (no battery, no Wi-Fi)   v6
 *
 * v6 = v5 + the BOOT button is sent in every frame (trig byte, bit0 = held) -> MARK in test_1_3.py
 *      (press BOOT when the needle crosses into a new layer; `py test_1_3.py score` grades against it).
 *      Same frame layout as v5, so needle_usb_v5.py / needle_usb_v6.py keep working.
 *
 * Wires:  SuperMini 3V3 -> amp +3.3V    SuperMini GND -> amp GND    amp OUT -> SuperMini GPIO1
 *
 * Arduino IDE  (Tools menu):
 *   Board: "ESP32S3 Dev Module"   USB CDC On Boot: "Enabled"   Flash Size: 4MB   PSRAM: Disabled
 *   (Boards Manager: "esp32 by Espressif Systems" 3.x)
 *
 * What it does
 *   - reads GPIO1 with the ADC at 80 000 samples/s (DMA, no gaps) and sends every sample over the USB cable
 *   - starts sending after the PC writes "hello" (test_1_3.py and needle_usb_v6.py do that once a second)
 *   - every 2 s it also sends one text line with its factory ADC calibration (raw code -> millivolts),
 *     so the PC can show real millivolts. The PC skips text between the binary frames.
 *
 * USB frame:  uint16 length | 'N''D''L''1' | uint32 seq | uint32 fs | uint8 fmt=1 | uint8 nch=1
 *             | uint8 trig (bit0 = BOOT held) | uint8 ADC-overflow counter | 400 x uint16 raw 12-bit ADC codes (5 ms)
 * Text line:  "needle_usb v6 ready ... cal=<mV at code 0,256,...,3840,4095>"  (17 numbers)
 */
#if !CONFIG_IDF_TARGET_ESP32S3
#error "Wrong board: choose Tools > Board > esp32 > ESP32S3 Dev Module"
#endif
#if !ARDUINO_USB_CDC_ON_BOOT
#error "Set Tools > USB CDC On Boot > Enabled  (otherwise nothing comes out of the USB cable)"
#endif
#include "esp_adc/adc_continuous.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"

static const uint32_t FS = 80000;                // samples per second
static const int N = 400;                        // samples per frame = 5 ms
static const adc_channel_t ADC_CH = ADC_CHANNEL_0;   // ADC1 channel 0 = GPIO1 on the ESP32-S3
static const adc_atten_t ATTEN = ADC_ATTEN_DB_12;    // 0 .. ~3.1 V input range
static const int BOOT_PIN = 0;                   // BOOT button of the SuperMini (GPIO0, LOW when pressed)

adc_continuous_handle_t adc;
uint8_t raw[N * SOC_ADC_DIGI_RESULT_BYTES];
uint16_t samples[2 * N];
int ns = 0;
uint8_t frame[2 + 16 + 2 * N];
uint32_t seq = 0, lastHello = 0;
volatile bool streaming = false;
volatile uint8_t adcOverflows = 0;               // DMA pool overflows (should stay 0)
char calText[200] = "cal=none";
char adcError[80] = "";                          // filled if the ADC cannot start (shown in the ready line)

static bool IRAM_ATTR onPoolOvf(adc_continuous_handle_t, const adc_continuous_evt_data_t *, void *) {
  adcOverflows++;
  return false;
}

void makeCalText() {                             // factory calibration -> table of 17 points
  adc_cali_handle_t cali = NULL;
  adc_cali_curve_fitting_config_t cc = {};
  cc.unit_id = ADC_UNIT_1;
  cc.chan = ADC_CH;
  cc.atten = ATTEN;
  cc.bitwidth = ADC_BITWIDTH_12;
  if (adc_cali_create_scheme_curve_fitting(&cc, &cali) != ESP_OK) return;   // keep "cal=none"
  int p = snprintf(calText, sizeof(calText), "cal=");
  for (int i = 0; i <= 16; i++) {
    int code = i < 16 ? i * 256 : 4095, mv = 0;
    adc_cali_raw_to_voltage(cali, code, &mv);
    p += snprintf(calText + p, sizeof(calText) - p, i ? ",%d" : "%d", mv);
  }
  adc_cali_delete_scheme_curve_fitting(cali);
}

bool ok(esp_err_t e, const char *what) {          // report instead of rebooting, so the PC can show it
  if (e == ESP_OK) return true;
  snprintf(adcError, sizeof(adcError), "ADC ERROR in %s: %s", what, esp_err_to_name(e));
  return false;
}

bool setupAdc() {
  adc_continuous_handle_cfg_t hc = {};
  hc.max_store_buf_size = 16 * sizeof(raw);
  hc.conv_frame_size = sizeof(raw);
  if (!ok(adc_continuous_new_handle(&hc, &adc), "new_handle")) return false;

  adc_digi_pattern_config_t pat = {};
  pat.atten = ATTEN;
  pat.channel = ADC_CH;
  pat.unit = ADC_UNIT_1;
  pat.bit_width = SOC_ADC_DIGI_MAX_BITWIDTH;     // 12 bit

  adc_continuous_config_t cfg = {};
  cfg.pattern_num = 1;
  cfg.adc_pattern = &pat;
  cfg.sample_freq_hz = FS;
  cfg.conv_mode = ADC_CONV_SINGLE_UNIT_1;
  cfg.format = ADC_DIGI_OUTPUT_FORMAT_TYPE2;
  if (!ok(adc_continuous_config(adc, &cfg), "config")) return false;

  adc_continuous_evt_cbs_t cbs = {};
  cbs.on_pool_ovf = onPoolOvf;
  adc_continuous_register_event_callbacks(adc, &cbs, NULL);
  return ok(adc_continuous_start(adc), "start");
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
  frame[14] = 1; frame[15] = 1;
  frame[16] = digitalRead(BOOT_PIN) == LOW ? 1 : 0;   // trig bit0 = BOOT held (MARK on the PC)
  frame[17] = adcOverflows;
  memcpy(frame + 18, samples, 2 * N);
  if (streaming && Serial.availableForWrite() >= (int)sizeof(frame))   // never block the sampling
    Serial.write(frame, sizeof(frame));                                // one write = one whole frame
  seq++;                                          // counts every frame, so the PC sees any it missed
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

void sayReady() {                                 // one text line, written in ONE call (never splits a frame)
  static char line[300];
  int n = adcError[0]
      ? snprintf(line, sizeof(line), "\r\nneedle_usb %s\r\n", adcError)
      : snprintf(line, sizeof(line), "\r\nneedle_usb v6 ready: GPIO1, %u samples/s, %s\r\n", (unsigned)FS, calText);
  if (Serial.availableForWrite() >= n) Serial.write((uint8_t *)line, n);
}

void setup() {
  Serial.setTxBufferSize(16384);                 // ~50 ms of data, rides over USB hiccups
  Serial.begin(115200);                          // native USB: real speed is USB full-speed
  delay(300);
  Serial.print("\r\nneedle_usb v6 starting\r\n");
  pinMode(BOOT_PIN, INPUT_PULLUP);               // after boot GPIO0 is a normal input
  makeCalText();
  if (setupAdc()) xTaskCreatePinnedToCore(adcTask, "adc", 8192, NULL, 10, NULL, 1);
}

void loop() {
  sayReady();                                    // every 2 s (also while streaming: the PC reads the calibration)
  vTaskDelay(2000);
}

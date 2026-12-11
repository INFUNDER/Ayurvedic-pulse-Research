/*
 * hw_check.ino - bench test for ESP32 + TCA9548A + 3x MAX30102 + ADS1115 + FSRs.
 *
 * Prints '#' status lines at start-up (I2C scan behind every mux channel, chip IDs),
 * then one CSV line at 50 Hz:
 *   t_ms,ir0,red0,ir1,red1,ir2,red2,ads0,ads1,ads2,ads3,gpio34,gpio35,gpio32,gpio33,gpio36,gpio39
 * ads* are raw ADS1115 counts (GAIN_ONE, 0.125 mV/count); gpio* are raw ESP32 ADC counts.
 * FSRs may be wired to either, so both are read: the one that moves when an FSR is
 * pressed shows the wiring.
 */
#include <Wire.h>
#include "MAX30105.h"
#include <Adafruit_ADS1X15.h>

const int SDA_PIN = 21, SCL_PIN = 22;
const uint8_t TCA = 0x70, MAXA = 0x57, ADSA = 0x48;
const int GPIO_PINS[6] = {34, 35, 32, 33, 36, 39};

MAX30105 ppg[3];
bool ppgOk[3] = {false, false, false};
uint32_t lastIr[3] = {0}, lastRed[3] = {0};
Adafruit_ADS1115 ads;
bool adsOk = false;

void mux(uint8_t ch) { Wire.beginTransmission(TCA); Wire.write(ch < 8 ? (1 << ch) : 0); Wire.endTransmission(); }
bool ping(uint8_t a) { Wire.beginTransmission(a); return Wire.endTransmission() == 0; }

void scan(const char *where) {
  Serial.printf("# i2c %s:", where);
  for (uint8_t a = 1; a < 127; a++) if (a != TCA && ping(a)) Serial.printf(" 0x%02X", a);
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  delay(500);
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  analogReadResolution(12);
  Serial.println("# hw_check start");
  Serial.printf("# TCA9548A at 0x70: %s\n", ping(TCA) ? "yes" : "NO");
  mux(8);
  scan("main bus (mux off)");
  for (uint8_t ch = 0; ch < 3; ch++) {
    mux(ch);
    char w[16]; snprintf(w, sizeof w, "mux ch%u", ch); scan(w);
    if (ping(MAXA) && ppg[ch].begin(Wire, I2C_SPEED_FAST, MAXA)) {
      // 400 sps, 8x averaging -> 50 samples/s, IR+Red, 411 us, 16384 nA range
      ppg[ch].setup(0x1F, 8, 2, 400, 411, 16384);
      ppgOk[ch] = true;
      Serial.printf("# MAX30102 ch%u: OK, part id 0x%02X, rev %u, die temp %.1f C\n", ch,
                    ppg[ch].readPartID(), ppg[ch].getRevisionID(), ppg[ch].readTemperature());
    } else {
      Serial.printf("# MAX30102 ch%u: NOT FOUND\n", ch);
    }
  }
  mux(8);
  adsOk = ads.begin(ADSA, &Wire);
  if (adsOk) { ads.setGain(GAIN_ONE); ads.setDataRate(RATE_ADS1115_860SPS); }
  Serial.printf("# ADS1115 at 0x48: %s\n", adsOk ? "OK" : "NOT FOUND");
  Serial.println("t_ms,ir0,red0,ir1,red1,ir2,red2,ads0,ads1,ads2,ads3,gpio34,gpio35,gpio32,gpio33,gpio36,gpio39");
}

void loop() {
  static uint32_t next = 0;
  uint32_t now = millis();
  if ((int32_t)(now - next) < 0) return;
  next = now + 20;  // 50 Hz

  for (uint8_t ch = 0; ch < 3; ch++) {
    if (!ppgOk[ch]) continue;
    mux(ch);
    ppg[ch].check();
    while (ppg[ch].available()) {  // keep the newest sample
      lastIr[ch] = ppg[ch].getFIFOIR();
      lastRed[ch] = ppg[ch].getFIFORed();
      ppg[ch].nextSample();
    }
  }
  mux(8);
  int16_t a[4] = {0, 0, 0, 0};
  if (adsOk) for (uint8_t i = 0; i < 4; i++) a[i] = ads.readADC_SingleEnded(i);

  Serial.printf("%lu,%lu,%lu,%lu,%lu,%lu,%lu,%d,%d,%d,%d", (unsigned long)now,
                lastIr[0], lastRed[0], lastIr[1], lastRed[1], lastIr[2], lastRed[2], a[0], a[1], a[2], a[3]);
  for (int i = 0; i < 6; i++) Serial.printf(",%d", analogRead(GPIO_PINS[i]));
  Serial.println();
}

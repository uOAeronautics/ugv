#include <Arduino.h>
#include <ESP8266WiFi.h>
#include <ESP8266mDNS.h>

#include "clients.h"
#include "config.h"
#include "uplink.h"
#include "web.h"

static Config config;

void setup() {
  Serial.begin(115200);
  bool saved = configLoad(config);
  Serial.printf("\nugv esp repeater, config %s\n", saved ? "loaded" : "default");
  Serial.printf("reset: %s\n", ESP.getResetReason().c_str());
  uplinkStart(config);
  clientsBegin();
  webBegin(config);
  if (MDNS.begin("ugv-gateway")) {
    MDNS.addService("http", "tcp", 80);
  } else {
    Serial.println("mdns failed to start");
  }
  Serial.printf("dashboard http://%s/ as admin\n",
                WiFi.softAPIP().toString().c_str());
}

void loop() {
  MDNS.update();
  webLoop();
  uplinkLoop();

  static uint32_t lastReport = 0;
  if (millis() - lastReport >= 10000) {
    lastReport = millis();
    Serial.printf("uplink=%s reason=%d stations=%d heap=%u\n", uplinkState(),
                  uplinkReason(), WiFi.softAPgetStationNum(),
                  ESP.getFreeHeap());
  }
}

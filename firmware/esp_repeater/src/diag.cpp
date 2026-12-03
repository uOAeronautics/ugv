#include "diag.h"

#include <ESP8266Ping.h>
#include <ESP8266WiFi.h>

GatewayTest gatewayTest() {
  GatewayTest result = {-1, -1, -1};
  if (WiFi.status() != WL_CONNECTED) return result;

  if (Ping.ping(WiFi.gatewayIP(), 2)) result.gatewayMs = Ping.averageTime();

  IPAddress resolved;
  uint32_t started = millis();
  if (WiFi.hostByName("example.com", resolved)) {
    result.dnsMs = millis() - started;
  }

  // TCP rather than ping: campus and makerspace networks often drop ICMP.
  WiFiClient client;
  client.setTimeout(3000);
  started = millis();
  if (client.connect(IPAddress(1, 1, 1, 1), 443)) {
    result.internetMs = millis() - started;
    client.stop();
  }
  return result;
}

int pingMs(const IPAddress &target) {
  return Ping.ping(target, 2) ? Ping.averageTime() : -1;
}

#include "clients.h"

#include <ESP8266WiFi.h>

extern "C" {
#include "user_interface.h"
}

namespace {

constexpr int MAX_TRACKED = 8;

struct Joined {
  uint8_t mac[6];
  uint32_t at;
  bool used;
};

Joined joined[MAX_TRACKED];
WiFiEventHandler joinHandler;
WiFiEventHandler leaveHandler;

String macText(const uint8_t *mac) {
  char text[18];
  snprintf(text, sizeof text, "%02x:%02x:%02x:%02x:%02x:%02x", mac[0], mac[1],
           mac[2], mac[3], mac[4], mac[5]);
  return text;
}

Joined *find(const uint8_t *mac) {
  for (Joined &slot : joined) {
    if (slot.used && memcmp(slot.mac, mac, 6) == 0) return &slot;
  }
  return nullptr;
}

void remember(const uint8_t *mac) {
  Joined *slot = find(mac);
  if (!slot) {
    for (Joined &free : joined) {
      if (!free.used) {
        slot = &free;
        break;
      }
    }
  }
  if (!slot) return;
  memcpy(slot->mac, mac, 6);
  slot->at = millis();
  slot->used = true;
}

void forget(const uint8_t *mac) {
  Joined *slot = find(mac);
  if (slot) slot->used = false;
}

}  // namespace

void clientsBegin() {
  joinHandler = WiFi.onSoftAPModeStationConnected(
      [](const WiFiEventSoftAPModeStationConnected &event) {
        remember(event.mac);
      });
  leaveHandler = WiFi.onSoftAPModeStationDisconnected(
      [](const WiFiEventSoftAPModeStationDisconnected &event) {
        forget(event.mac);
      });
}

int clientsList(const Config &config, ClientInfo *out, int capacity) {
  int count = 0;
  for (station_info *station = wifi_softap_get_station_info();
       station && count < capacity; station = STAILQ_NEXT(station, next)) {
    ClientInfo &client = out[count++];
    client.mac = macText(station->bssid);
    client.ip = IPAddress(station->ip.addr).toString();
    client.name = labelFor(config, client.mac);
    Joined *slot = find(station->bssid);
    client.seconds = slot ? (millis() - slot->at) / 1000 : 0;
  }
  wifi_softap_free_station_info();
  return count;
}

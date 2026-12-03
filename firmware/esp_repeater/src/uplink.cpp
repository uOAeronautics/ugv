#include "uplink.h"

#include <ESP8266WiFi.h>
#include <lwip/napt.h>

extern "C" {
#include "user_interface.h"
#include "wpa2_enterprise.h"
}

static const int NAPT_ENTRIES = 500;
static const int NAPT_PORTS = 10;
static const int MAX_STATIONS = 4;
// Short on purpose: clients that joined before the uplink was up were handed the
// access point as DNS server, and only a renewal gives them the real one.
static const uint32_t DHCP_LEASE_MINUTES = 2;

static bool naptReady = false;
static bool wasUp = false;
static uint8_t lastReason = 0;
static WiFiEventHandler disconnectHandler;
static WiFiEventHandler connectHandler;
static WiFiEventHandler gotIpHandler;

static void startStation(const Config &c) {
  wifi_station_clear_enterprise_identity();
  wifi_station_clear_enterprise_username();
  wifi_station_clear_enterprise_password();
  if (c.upSsid.isEmpty()) return;

  if (c.upMode == "peap") {
    const String &outer = c.identity.isEmpty() ? c.username : c.identity;
    wifi_station_set_wpa2_enterprise_auth(1);
    wifi_station_set_enterprise_identity((uint8 *)outer.c_str(), outer.length());
    wifi_station_set_enterprise_username((uint8 *)c.username.c_str(),
                                         c.username.length());
    wifi_station_set_enterprise_password((uint8 *)c.upPass.c_str(),
                                         c.upPass.length());
    WiFi.begin(c.upSsid.c_str());
  } else {
    wifi_station_set_wpa2_enterprise_auth(0);
    WiFi.begin(c.upSsid.c_str(), c.upPass.c_str());
  }
}

// Named clients get fixed addresses: the pool hands out .100, .101 ... to the
// reserved MACs in the order they were named, whatever order devices join in.
static void reserveNamedClients(const Config &c) {
  int from = 0;
  while (from < (int)c.labels.length()) {
    int end = c.labels.indexOf('\n', from);
    if (end < 0) end = c.labels.length();
    String line = c.labels.substring(from, end);
    from = end + 1;
    unsigned parts[6];
    if (sscanf(line.c_str(), "%x:%x:%x:%x:%x:%x", &parts[0], &parts[1],
               &parts[2], &parts[3], &parts[4], &parts[5]) != 6) {
      continue;
    }
    uint8_t mac[6];
    for (int i = 0; i < 6; i++) mac[i] = parts[i];
    wifi_softap_add_dhcps_lease(mac);
  }
}

void uplinkStart(const Config &c) {
  WiFi.persistent(false);
  WiFi.mode(WIFI_AP_STA);
  WiFi.setAutoReconnect(true);

  IPAddress ip;
  if (!ip.fromString(c.apIp)) ip = IPAddress(192, 168, 8, 1);
  WiFi.softAPConfig(ip, ip, IPAddress(255, 255, 255, 0));
  WiFi.softAP(c.apSsid.c_str(), c.apPass.c_str(), UGV_AP_CHANNEL, false,
              MAX_STATIONS);

  // DHCP pool .100-.109, so the Pi lands near the address NETWORK.md lists.
  dhcps_lease lease;
  lease.enable = true;
  lease.start_ip.addr = IPAddress(ip[0], ip[1], ip[2], 100).v4();
  lease.end_ip.addr = IPAddress(ip[0], ip[1], ip[2], 109).v4();
  wifi_softap_dhcps_stop();
  wifi_softap_set_dhcps_lease(&lease);
  wifi_softap_dhcps_start();
  WiFi.softAPDhcpServer().setLeaseTime(DHCP_LEASE_MINUTES);
  reserveNamedClients(c);

  disconnectHandler = WiFi.onStationModeDisconnected(
      [](const WiFiEventStationModeDisconnected &event) {
        lastReason = event.reason;
        Serial.printf("uplink lost: reason %d\n", event.reason);
      });
  connectHandler = WiFi.onStationModeConnected(
      [](const WiFiEventStationModeConnected &event) {
        Serial.printf("uplink associated: %s ch%d\n", event.ssid.c_str(),
                      event.channel);
      });
  gotIpHandler = WiFi.onStationModeGotIP(
      [](const WiFiEventStationModeGotIP &event) {
        Serial.printf("uplink address %s gw %s\n", event.ip.toString().c_str(),
                      event.gw.toString().c_str());
      });
  uplinkScanReport();  // before connecting: a scan aborts a pending connect
  startStation(c);
}

// Espressif reason code of the last failed attempt: 201 no such network,
// 202 or 15 or 204 rejected login or handshake, 2 authentication expired.
int uplinkReason() { return lastReason; }

void uplinkScanReport() {
  int found = WiFi.scanNetworks();
  Serial.printf("scan: %d networks\n", found);
  for (int i = 0; i < found && i < 20; i++) {
    Serial.printf("  %-32s ch%-2d %4d dBm %s\n", WiFi.SSID(i).c_str(),
                  WiFi.channel(i), WiFi.RSSI(i),
                  WiFi.encryptionType(i) == ENC_TYPE_NONE ? "open" : "secured");
  }
  WiFi.scanDelete();
}

// The station address arrives after association, so NAT and the DNS handed to
// clients are set when the link first comes up and the DNS again on each return.
static void onUp() {
  // Clients get the uplink's DNS server; by default they would be pointed at
  // the access point itself, which does not answer DNS.
  WiFi.softAPDhcpServer().setDns(WiFi.dnsIP(0));
  if (naptReady) return;
  err_t r = ip_napt_init(NAPT_ENTRIES, NAPT_PORTS);
  if (r == ERR_OK) r = ip_napt_enable_no(SOFTAP_IF, 1);
  naptReady = (r == ERR_OK);
  Serial.printf("uplink %s ip %s napt %s\n", WiFi.SSID().c_str(),
                WiFi.localIP().toString().c_str(),
                naptReady ? "on" : "FAILED");
}

void uplinkLoop() {
  bool up = WiFi.status() == WL_CONNECTED;
  if (up && !wasUp) onUp();
  wasUp = up;
}

bool naptEnabled() { return naptReady; }

const char *uplinkState() {
  switch (WiFi.status()) {
    case WL_CONNECTED: return "connected";
    case WL_NO_SSID_AVAIL: return "ssid not found";
    case WL_CONNECT_FAILED: return "login rejected";
    case WL_WRONG_PASSWORD: return "wrong password";
    case WL_IDLE_STATUS: return "connecting";
    default: return "disconnected";
  }
}

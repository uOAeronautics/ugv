#include "web.h"

#include <ArduinoJson.h>
#include <ESP8266WebServer.h>
#include <ESP8266WiFi.h>

#include "clients.h"
#include "diag.h"
#include "page.h"
#include "uplink.h"

static ESP8266WebServer server(80);
static Config *cfg = nullptr;
static uint32_t rebootAt = 0;
static const int MAX_CLIENTS = 8;

static void sendJson(JsonDocument &doc, int code = 200) {
  String body;
  serializeJson(doc, body);
  server.send(code, "application/json", body);
}

static void sendError(int code, const char *message) {
  JsonDocument doc;
  doc["error"] = message;
  sendJson(doc, code);
}

static void handleStatus() {
  JsonDocument doc;
  doc["uplink"] = uplinkState();
  doc["ssid"] = WiFi.SSID();
  doc["ip"] = WiFi.localIP().toString();
  doc["gateway"] = WiFi.gatewayIP().toString();
  doc["rssi"] = WiFi.RSSI();
  doc["channel"] = WiFi.channel();
  doc["napt"] = naptEnabled();
  doc["apIp"] = WiFi.softAPIP().toString();
  doc["uptime"] = millis() / 1000;
  doc["heap"] = ESP.getFreeHeap();
  JsonArray clients = doc["clients"].to<JsonArray>();
  ClientInfo found[MAX_CLIENTS];
  int count = clientsList(*cfg, found, MAX_CLIENTS);
  for (int i = 0; i < count; i++) {
    JsonObject c = clients.add<JsonObject>();
    c["mac"] = found[i].mac;
    c["ip"] = found[i].ip;
    c["name"] = found[i].name;
    c["seconds"] = found[i].seconds;
  }
  sendJson(doc);
}

// Secrets are write-only: the form shows whether one is set, never its value.
static void handleGetConfig() {
  JsonDocument doc;
  doc["upSsid"] = cfg->upSsid;
  doc["upMode"] = cfg->upMode;
  doc["identity"] = cfg->identity;
  doc["username"] = cfg->username;
  doc["upPassSet"] = !cfg->upPass.isEmpty();
  doc["apSsid"] = cfg->apSsid;
  doc["apIp"] = cfg->apIp;
  sendJson(doc);
}

static void handleScan() {
  int found = WiFi.scanComplete();
  if (found == WIFI_SCAN_FAILED) {
    WiFi.scanNetworks(true);
    found = WIFI_SCAN_RUNNING;
  }
  JsonDocument doc;
  doc["scanning"] = found < 0;
  JsonArray list = doc["networks"].to<JsonArray>();
  for (int i = 0; i < found; i++) {
    JsonObject n = list.add<JsonObject>();
    n["ssid"] = WiFi.SSID(i);
    n["rssi"] = WiFi.RSSI(i);
    n["channel"] = WiFi.channel(i);
    n["open"] = WiFi.encryptionType(i) == ENC_TYPE_NONE;
  }
  if (found >= 0) WiFi.scanDelete();
  sendJson(doc);
}

static void handleSaveConfig() {
  Config next = *cfg;
  next.upSsid = server.arg("upSsid");
  next.upMode = server.arg("upMode") == "peap" ? "peap" : "psk";
  next.identity = server.arg("identity");
  next.username = server.arg("username");
  next.apSsid = server.arg("apSsid");
  if (!server.arg("upPass").isEmpty()) next.upPass = server.arg("upPass");
  if (!server.arg("apPass").isEmpty()) next.apPass = server.arg("apPass");
  if (!server.arg("adminPass").isEmpty()) {
    next.adminPass = server.arg("adminPass");
  }

  IPAddress parsed;
  if (next.apSsid.isEmpty() || next.apSsid.length() > 32) {
    return sendError(400, "Access point name must be 1-32 characters.");
  }
  if (next.apPass.length() < 8 || next.apPass.length() > 63) {
    return sendError(400, "Access point password must be 8-63 characters.");
  }
  if (next.adminPass.length() < 4) {
    return sendError(400, "Admin password needs at least 4 characters.");
  }
  if (next.upMode == "peap" && next.username.isEmpty()) {
    return sendError(400, "PEAP needs a username.");
  }
  if (!server.arg("apIp").isEmpty()) {
    if (!parsed.fromString(server.arg("apIp"))) {
      return sendError(400, "Access point address is not an IPv4 address.");
    }
    next.apIp = server.arg("apIp");
  }

  if (!configSave(next)) return sendError(500, "Could not write the config.");
  *cfg = next;
  rebootAt = millis() + 1500;
  JsonDocument doc;
  doc["saved"] = true;
  sendJson(doc);
}

static void handleLabel() {
  String mac = server.arg("mac");
  mac.toLowerCase();
  if (mac.length() != 17) return sendError(400, "Bad MAC address.");
  Config next = *cfg;
  if (!labelSet(next, mac, server.arg("name"))) {
    return sendError(400, "Too many saved names; clear one first.");
  }
  if (!configSave(next)) return sendError(500, "Could not write the config.");
  *cfg = next;
  JsonDocument doc;
  doc["saved"] = true;
  sendJson(doc);
}

static void handleTest() {
  GatewayTest result = gatewayTest();
  JsonDocument doc;
  doc["gatewayMs"] = result.gatewayMs;
  doc["dnsMs"] = result.dnsMs;
  doc["internetMs"] = result.internetMs;
  sendJson(doc);
}

// Only addresses on the access point's own /24: this checks clients, it is not
// a general-purpose ping.
static void handlePing() {
  IPAddress target;
  IPAddress ap = WiFi.softAPIP();
  if (!target.fromString(server.arg("ip")) || target[0] != ap[0] ||
      target[1] != ap[1] || target[2] != ap[2]) {
    return sendError(400, "Address must be on the access point network.");
  }
  JsonDocument doc;
  doc["ms"] = pingMs(target);
  sendJson(doc);
}

static void handleReboot() {
  rebootAt = millis() + 500;
  JsonDocument doc;
  doc["rebooting"] = true;
  sendJson(doc);
}

static void handleFactoryReset() {
  configErase();
  handleReboot();
}

// Registers a handler behind the admin login.
static void route(const char *uri, HTTPMethod method, void (*handler)()) {
  server.on(uri, method, [handler]() {
    if (!server.authenticate("admin", cfg->adminPass.c_str())) {
      return server.requestAuthentication();
    }
    handler();
  });
}

static void handlePage() { server.send_P(200, "text/html", PAGE); }

void webBegin(Config &config) {
  cfg = &config;
  route("/", HTTP_GET, handlePage);
  route("/api/status", HTTP_GET, handleStatus);
  route("/api/config", HTTP_GET, handleGetConfig);
  route("/api/config", HTTP_POST, handleSaveConfig);
  route("/api/scan", HTTP_GET, handleScan);
  route("/api/label", HTTP_POST, handleLabel);
  route("/api/test", HTTP_GET, handleTest);
  route("/api/ping", HTTP_GET, handlePing);
  route("/api/reboot", HTTP_POST, handleReboot);
  route("/api/reset", HTTP_POST, handleFactoryReset);
  server.begin();
}

void webLoop() {
  server.handleClient();
  if (rebootAt && (int32_t)(millis() - rebootAt) >= 0) ESP.restart();
}

#include "config.h"

#include <ArduinoJson.h>
#include <LittleFS.h>

static const char *PATH = "/config.json";

static String field(JsonDocument &d, const char *key, const String &fallback) {
  if (!d[key].is<const char *>()) return fallback;
  return String(d[key].as<const char *>());
}

bool configLoad(Config &c) {
  if (!LittleFS.begin()) return false;
  File f = LittleFS.open(PATH, "r");
  if (!f) return false;
  JsonDocument d;
  DeserializationError err = deserializeJson(d, f);
  f.close();
  if (err) return false;
  c.upSsid = field(d, "upSsid", c.upSsid);
  c.upMode = field(d, "upMode", c.upMode);
  c.upPass = field(d, "upPass", c.upPass);
  c.identity = field(d, "identity", c.identity);
  c.username = field(d, "username", c.username);
  c.apSsid = field(d, "apSsid", c.apSsid);
  c.apPass = field(d, "apPass", c.apPass);
  c.adminPass = field(d, "adminPass", c.adminPass);
  c.apIp = field(d, "apIp", c.apIp);
  c.labels = field(d, "labels", c.labels);
  return true;
}

bool configSave(const Config &c) {
  if (!LittleFS.begin()) return false;
  File f = LittleFS.open(PATH, "w");
  if (!f) return false;
  JsonDocument d;
  d["upSsid"] = c.upSsid;
  d["upMode"] = c.upMode;
  d["upPass"] = c.upPass;
  d["identity"] = c.identity;
  d["username"] = c.username;
  d["apSsid"] = c.apSsid;
  d["apPass"] = c.apPass;
  d["adminPass"] = c.adminPass;
  d["apIp"] = c.apIp;
  d["labels"] = c.labels;
  bool ok = serializeJson(d, f) > 0;
  f.close();
  return ok;
}

void configErase() {
  if (LittleFS.begin()) LittleFS.remove(PATH);
}

String labelFor(const Config &c, const String &mac) {
  const String prefix = mac + "=";
  int from = 0;
  while (from < (int)c.labels.length()) {
    int end = c.labels.indexOf('\n', from);
    if (end < 0) end = c.labels.length();
    String line = c.labels.substring(from, end);
    if (line.startsWith(prefix)) return line.substring(prefix.length());
    from = end + 1;
  }
  return "";
}

bool labelSet(Config &c, const String &mac, String name) {
  const int MAX_LABELS = 12;
  name.replace("\n", " ");
  name.trim();
  if (name.length() > 20) name = name.substring(0, 20);

  String kept;
  int count = 0;
  int from = 0;
  while (from < (int)c.labels.length()) {
    int end = c.labels.indexOf('\n', from);
    if (end < 0) end = c.labels.length();
    String line = c.labels.substring(from, end);
    if (!line.startsWith(mac + "=") && line.length()) {
      kept += line + "\n";
      count++;
    }
    from = end + 1;
  }
  if (!name.isEmpty()) {
    if (count >= MAX_LABELS) return false;
    kept += mac + "=" + name + "\n";
  }
  c.labels = kept;
  return true;
}

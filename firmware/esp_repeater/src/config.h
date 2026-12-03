#pragma once
#include <Arduino.h>

// First-boot values come from .env through env.py (see .env.example). Anything
// saved from the dashboard is stored on the device and wins afterwards.
#ifndef UGV_AP_IP
#define UGV_AP_IP "192.168.8.1"
#endif
#ifndef UGV_AP_CHANNEL
#define UGV_AP_CHANNEL 6
#endif
#ifndef UGV_UPLINK_MODE
#define UGV_UPLINK_MODE "psk"
#endif
#ifndef UGV_UPLINK_SSID
#define UGV_UPLINK_SSID ""
#endif
#ifndef UGV_UPLINK_PASSWORD
#define UGV_UPLINK_PASSWORD ""
#endif
#ifndef UGV_UPLINK_USERNAME
#define UGV_UPLINK_USERNAME ""
#endif
#ifndef UGV_UPLINK_IDENTITY
#define UGV_UPLINK_IDENTITY ""
#endif
#if !defined(UGV_AP_SSID) || !defined(UGV_AP_PASSWORD) || \
    !defined(UGV_ADMIN_PASSWORD)
#error "Build through PlatformIO with a .env: copy .env.example to .env"
#endif

struct Config {
  String upSsid = UGV_UPLINK_SSID;
  String upMode = UGV_UPLINK_MODE;  // "psk" (SSID + password) or "peap"
  String upPass = UGV_UPLINK_PASSWORD;    // PSK, or the PEAP password
  String identity = UGV_UPLINK_IDENTITY;  // PEAP outer identity; username if empty
  String username = UGV_UPLINK_USERNAME;  // PEAP inner username
  String apSsid = UGV_AP_SSID;
  String apPass = UGV_AP_PASSWORD;
  String adminPass = UGV_ADMIN_PASSWORD;
  String apIp = UGV_AP_IP;  // /24; must differ from the uplink subnet
  String labels;            // "mac=name" lines naming known clients
};

// Names for clients, kept by MAC address. labelSet with an empty name removes
// one; it returns false when the list is full.
String labelFor(const Config &c, const String &mac);
bool labelSet(Config &c, const String &mac, String name);

// Returns true when a saved file was read; otherwise c keeps its defaults.
bool configLoad(Config &c);
bool configSave(const Config &c);
void configErase();

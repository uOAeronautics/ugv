#pragma once
#include "config.h"

struct ClientInfo {
  String mac;
  String ip;
  String name;       // label saved from the dashboard, empty if none
  uint32_t seconds;  // time since it joined the access point
};

// Starts recording when each station joins, so "connected for" is accurate even
// when nobody has the dashboard open.
void clientsBegin();

// Fills out[] with the stations on the access point; returns how many.
int clientsList(const Config &config, ClientInfo *out, int capacity);

#pragma once
#include "config.h"

// Brings up the access point and the station link, then turns on NAT once the
// station has an address. Call uplinkLoop() from loop().
void uplinkStart(const Config &c);
void uplinkLoop();
bool naptEnabled();
const char *uplinkState();
int uplinkReason();
void uplinkScanReport();  // lists visible networks on serial

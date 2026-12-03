#pragma once
#include "config.h"

// Dashboard on port 80, HTTP basic auth (user "admin", password = adminPass).
// The reference must outlive the server; saving a change reboots the device.
void webBegin(Config &config);
void webLoop();

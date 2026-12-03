#pragma once
#include <IPAddress.h>

// Round-trip times in milliseconds; -1 means that check failed.
struct GatewayTest {
  int gatewayMs;   // ping to the uplink's router
  int dnsMs;       // resolving a public name through the uplink's DNS
  int internetMs;  // TCP connect to 1.1.1.1:443, beyond the router
};

// Blocks for a few seconds. The router ping can fail on a network that drops
// ICMP while everything else works; the TCP connect is the real internet check.
GatewayTest gatewayTest();

// Ping one address from the ESP; returns milliseconds, or -1 on no reply.
int pingMs(const IPAddress &target);

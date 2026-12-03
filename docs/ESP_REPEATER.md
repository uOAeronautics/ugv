# ESP8266 link repeater

Firmware in `firmware/esp_repeater/` (PlatformIO, Arduino core). An ESP8266 joins an uplink Wi-Fi as a
station and serves its own WPA2-PSK access point with NAT, so the Mac and the Pi share one subnet
behind it. Config and status live on a web dashboard. It does not touch the car, the Pi or any
motion path: safety level `S0`.

## Board

LOLIN(WEMOS) D1 R2 & mini clone (AliExpress), PlatformIO `board = d1_mini`. Probed with
`uvx esptool flash_id`: ESP8266EX, 4 MB flash, 26 MHz crystal. A clone with another chip or flash
size needs a different `board` in `platformio.ini`; probe first.

## What it does

- Uplink: plain SSID + password, or WPA2-Enterprise (PEAP/MSCHAPv2, e.g. eduroam) with username and
  password. No server certificate is checked.
- Access point: `UGV_AP_SSID` on `192.168.8.1/24` (same subnet as `NETWORK.md`), 4 clients, DHCP pool
  `.100-.109`, NAT (500 entries). Clients receive the uplink's DNS server; the DHCP lease is 2 minutes so
  a client that joined before the uplink was up picks it up on renewal. Clients named in the dashboard
  are reserved by MAC and get `.100`, `.101`, ... in the order named (applied at the next restart).
- Dashboard `http://192.168.8.1/`, user `admin`: status (uplink state, address, signal, NAT), client
  table (name, address, MAC, time connected; click a name to label a device, saved by MAC), a gateway
  test (ping to the uplink router, DNS lookup, TCP connect to 1.1.1.1:443), scan, uplink and AP settings,
  restart, factory reset. Per-client signal and traffic are not available from the ESP8266 SDK.
- mDNS: the ESP answers as `ugv-gateway.local` (and advertises its http service). Multicast between
  stations already passes through the access point, so Pis resolve as `<hostname>.local` (Pi OS runs
  avahi); verified 2026-12-02 from the Mac to `ugv-gateway.local` and `adv034-2.local`.
- Serial log (115200): boot reason, a scan of visible networks, uplink events with Espressif reason
  codes (3 deauth by the AP, 15 or 204 handshake failure, 201 network not found), then
  `uplink=… stations=… heap=…` every 10 s.

## Configuration: `.env`

`cp firmware/esp_repeater/.env.example firmware/esp_repeater/.env` and fill it in. `env.py` turns it
into build macros; a missing `.env`, a missing required key or a password under 8 characters fails the
build. `.env` is gitignored, `.env.example` lists every key. The values are first-boot defaults only:
whatever is saved from the dashboard is stored on the device (LittleFS `/config.json`) and wins
afterwards. To fall back to `.env`: `uvx platformio run -t erase`, then upload again. Secrets are
write-only in the dashboard.

## Flash

```sh
firmware/esp_repeater/setup.sh [port]     # new board: probe, create .env, build, flash
cd firmware/esp_repeater && uvx platformio run -t upload   # after editing .env or the code
```

`firmware/esp_repeater/monitor.sh` is a serial monitor with DTR and RTS held low. A tool that asserts
them resets this clone repeatedly and looks like a boot loop; it is not one.

## First use

1. Join `UGV_AP_SSID`, open `http://192.168.8.1/`, log in as `admin`.
2. Scan, pick the uplink, choose Password or WPA2-Enterprise, fill the fields, save. The device
   restarts and joins the uplink. Or set `UGV_UPLINK_*` in `.env` before flashing.
3. Put the Mac and the Pi on the access point. Repoint the Pi's Wi-Fi profile only when
   [`STATE.md`](STATE.md) allows contact with the Pi.

## Limits

- 2.4 GHz only, about 3-6 Mbps through NAT, so not for the camera stream.
- The access point address must differ from the uplink's subnet; change it in the dashboard if the
  uplink also uses `192.168.8.x`.
- The access point follows the uplink's channel once connected.
- Free heap is about 20 kB with NAT on (500 entries) and two clients.
- The CBY-Makerspace uplink drops ICMP, so the router ping in the gateway test fails; the TCP check is
  the one that matters.
- Verified on the board: flashes, boots, joins a WPA2-PSK uplink (CBY-Makerspace, 2026-12-02) and
  enables NAT. Not yet verified: the client table and gateway test in a browser, PEAP login, NAT
  throughput.

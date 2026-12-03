#!/usr/bin/env bash
# First-time setup for a new ESP8266 board: probe it, create .env, build, flash.
# usage: firmware/esp_repeater/setup.sh [serial-port]
#
# Creates .env from .env.example with generated passwords if there is none, and prints
# them once. Re-running with a .env present just rebuilds and flashes.
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob

port=${1:-}
if [[ -z "$port" ]]; then
  ports=(/dev/cu.usbserial* /dev/cu.wchusbserial* /dev/cu.SLAB* /dev/ttyUSB*)
  [[ ${#ports[@]} -eq 1 ]] || { echo "found ${#ports[@]} serial ports (${ports[*]:-none}); pass one" >&2; exit 1; }
  port=${ports[0]}
fi
echo "== probing $port"
probe=$(uvx esptool --port "$port" flash-id 2>&1) || { echo "$probe" >&2; exit 1; }
echo "$probe" | grep -E "Chip type|Crystal|Detected flash size"
echo "$probe" | grep -q "Chip type:.*ESP8266" || { echo "not an ESP8266: platformio.ini needs another board" >&2; exit 1; }
echo "$probe" | grep -q "Detected flash size: 4MB" || echo "WARNING: flash is not 4 MB; set a matching board in platformio.ini (d1_mini assumes 4 MB)"

if [[ ! -f .env ]]; then
  cp .env.example .env
  ap_password=$(openssl rand -hex 8)
  admin_password=$(openssl rand -hex 6)
  sed -i.bak -e "s/^UGV_AP_PASSWORD=.*/UGV_AP_PASSWORD=$ap_password/" \
             -e "s/^UGV_ADMIN_PASSWORD=.*/UGV_ADMIN_PASSWORD=$admin_password/" .env && rm .env.bak
  echo "== created .env (gitignored). access point password: $ap_password   dashboard admin password: $admin_password"
  echo "   edit .env for the access point name and uplink, then re-run to apply"
fi

echo "== build and flash"
uvx platformio run -t upload --upload-port "$port"
echo "done. watch it with firmware/esp_repeater/monitor.sh $port"

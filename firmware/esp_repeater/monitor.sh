#!/usr/bin/env bash
# Serial monitor for the ESP8266 with DTR and RTS held low. On these D1-style boards a
# tool that asserts them resets the chip over and over, which looks like a boot loop.
# usage: firmware/esp_repeater/monitor.sh [serial-port]   (Ctrl-] to quit)
set -euo pipefail
shopt -s nullglob
port=${1:-}
if [[ -z "$port" ]]; then
  ports=(/dev/cu.usbserial* /dev/cu.wchusbserial* /dev/cu.SLAB* /dev/ttyUSB*)
  [[ ${#ports[@]} -eq 1 ]] || { echo "found ${#ports[@]} serial ports; pass one" >&2; exit 1; }
  port=${ports[0]}
fi
exec uvx --from pyserial python -m serial.tools.miniterm --dtr 0 --rts 0 "$port" 115200

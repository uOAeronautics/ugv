#!/usr/bin/env bash
# Read-only report on a Pi: model, OS, what is installed, what hardware is attached.
# usage: tools/pi/survey.sh <alias>
# Changes nothing, so it is safe at any safety level (S0).
set -euo pipefail

alias_name=${1:?usage: survey.sh <alias>}

ssh -o BatchMode=yes "$alias_name" 'bash -s' <<'REMOTE'
export PATH="$HOME/.local/bin:$PATH"
have() { command -v "$1" >/dev/null 2>&1 && echo yes || echo no; }
echo "host        $(hostname) ($(tr -d '\0' < /proc/device-tree/model))"
echo "os          $(. /etc/os-release && echo "$PRETTY_NAME") $(uname -m)"
echo "memory      $(free -m | awk 'NR==2{print $2" MB, "$7" MB available"}')"
echo "disk        $(df -h / | awk 'NR==2{print $4" free of "$2}')"
echo "network     $(nmcli -g GENERAL.CONNECTION dev show wlan0 2>/dev/null) $(hostname -I)"
echo "dns         $(nmcli -g IP4.DNS dev show wlan0 2>/dev/null)  resolves: $(getent hosts example.com >/dev/null && echo yes || echo NO)"
echo "python      $(python3 --version 2>&1)   uv: $(have uv)   git: $(have git)   rsync: $(have rsync)"
echo "repo        $(cat ~/ugv/.deployed-commit 2>/dev/null || echo 'not deployed')   venv: $([ -x ~/ugv/.venv/bin/python ] && echo yes || echo no)"
echo "service     $(systemctl is-enabled ugv-dashboard.service 2>&1 | head -1) / $(systemctl is-active ugv-dashboard.service 2>&1 | head -1)"
echo "i2c         $(ls /dev/i2c-* 2>/dev/null | tr '\n' ' ')$([ -e /dev/i2c-1 ] || echo 'none (enable with raspi-config, then attach the car board)')"
if [ -e /dev/i2c-1 ] && command -v i2cdetect >/dev/null; then
  echo "i2c addrs   $(i2cdetect -y 1 | awk 'NR>1{for(i=2;i<=NF;i++) if($i!="--") printf "0x%s ",$i}')"
fi
echo "imu serial  $(ls /dev/ttyACM* 2>/dev/null | tr '\n' ' ')$(ls /dev/ttyACM* >/dev/null 2>&1 || echo none)"
echo "camera      $(v4l2-ctl --list-devices 2>/dev/null | grep -A1 -i unicam | tail -1 | tr -d '\t ' || true)"
echo "groups      $(id -nG)"
REMOTE

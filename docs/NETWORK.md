# Network & SSH

Single source of truth for Pi network access and dashboard endpoint.

- **Pi SSH**: `ssh pi` (`advanced@192.168.8.100` via the `glinet` jump host, configured in `~/.ssh/config`).
- **Pi checkout**: `/home/advanced/ugv`; **service**: `ugv-dashboard.service` on port `8765`.
- **Dashboard URL**: `http://192.168.8.100:8765` (port `8765`; forward or access via the `glinet` LAN).
- **Stale addresses**: prior `192.168.8.169`, `192.168.8.170`, and `ssh advanced` aliases are retired.

## Car network gateway (ESP8266) and the second Pi

- **Gateway**: an ESP8266 (D1 mini clone) serves `FillMeUpLink` on `192.168.8.1/24`, NATs to the
  uplink (currently `CBY-Makerspace`) and has a dashboard at `http://192.168.8.1/`
  ([`ESP_REPEATER.md`](ESP_REPEATER.md)). Credentials are in the gitignored
  `firmware/esp_repeater/.env`.
- **Fixed addresses**: devices named in the ESP dashboard keep an address from `.100` in the order
  named. `.100` is the second Pi (`adv034-2`); unnamed devices take what is left.
- **Second Pi**: Raspberry Pi 3 Model B, ssh alias `adv034-2` (`adv034-2@192.168.8.100`, own key and
  pinned host key from `tools/pi/enroll.sh`). It is not the car's Pi 4B `adv034`; `ssh pi` and
  `ssh advanced` still mean the old one. Bootstrap steps: [`BOOTSTRAP.md`](BOOTSTRAP.md).

## NM profile hardening

- `FillMeUpLink` -> DHCP on `wlan0`.
- `autoconnect=yes`; priority `100`; retries `0` (forever).
- Wi-Fi power save `disabled` -> fewer idle/link-drop failures.
- Route metric: Wi-Fi `600`, Ethernet `100` -> Ethernet preferred when cabled, Wi-Fi remains fallback.
- Observed boot association + DHCP ≈ 8 s.

## Reconnect & credential invariants

- Dashboard safety is independent of network reconnect: browser sends fresh drive intent every `150 ms`; hardware guard brakes after `600 ms` without a fresh drive message. Generic WebSocket heartbeat never renews motion.
- No password or private key is stored in this repository.

# Network & SSH

Single source of truth for Pi network access and dashboard endpoints.

## Two Pis, two ways to connect

| | `adv034` (the car) | `adv034-2` (camera body) |
|---|---|---|
| Hardware | Raspberry Pi 4B, Freenove PCB, IMU, UC-788 camera | Raspberry Pi 3 Model B, UC-788 camera, no motor board yet |
| ssh | `ssh pi` (`advanced@`, via the `glinet` jump host) | `ssh adv034-2` (`adv034-2@`, own key, pinned host key) |
| Checkout | `/home/advanced/ugv` | `~/ugv` |
| Dashboard | `http://192.168.8.100:8765` | `http://adv034-2.local:8765` (motors off) |
| Status | paused for charging, see [`STATE.md`](STATE.md) | free to use, `S0` |

Both Pis join the same `192.168.8.0/24` car network and both have been given `.100`, so **only one
of them is on a given network at a time**. Check which one answers before touching `.100`: the pinned
host keys refuse the wrong one (`Host key verification failed` means the other Pi has the address).
Prefer the `.local` names, which do not depend on the address.

Two interchangeable gateways provide that network. Use either, not both at once:

- **Mini router (GL.iNet, `glinet`)**: the original setup, `192.168.8.1`. `adv034` and the Mac use it.
- **ESP8266 gateway**: serves `FillMeUpLink` on `192.168.8.1/24` and NATs to an uplink (currently
  `CBY-Makerspace`), dashboard at `http://192.168.8.1/` ([`ESP_REPEATER.md`](ESP_REPEATER.md)). It needs
  no router. Devices named in its dashboard get fixed addresses from `.100` in the order named, so
  name the Pi there. mDNS: `ugv-gateway.local`. Credentials are in the gitignored
  `firmware/esp_repeater/.env`. Behind it downloads are slow (about 90 kB/s from the Pi), so build
  dependencies on the Mac: [`BOOTSTRAP.md`](BOOTSTRAP.md).

Switching gateways means the Pi and the Mac rejoin the other network; nothing on a Pi is changed
except which Wi-Fi profile it joins.

## `adv034` (the car's Pi)

- **Pi SSH**: `ssh pi` (`advanced@192.168.8.100` via the `glinet` jump host, configured in `~/.ssh/config`).
- **Pi checkout**: `/home/advanced/ugv`; **service**: `ugv-dashboard.service` on port `8765`.
- **Dashboard URL**: `http://192.168.8.100:8765` (port `8765`; forward or access via the `glinet` LAN).
- **Stale addresses**: prior `192.168.8.169`, `192.168.8.170`, and `ssh advanced` aliases are retired.

## `adv034-2` (camera body)

- **ssh**: `ssh adv034-2`, created by `tools/pi/enroll.sh`; hostname `adv034-2`, so `adv034-2.local`
  resolves on either gateway through mDNS (avahi on the Pi).
- **Runtime**: installed by `tools/pi/bootstrap.sh adv034-2 --no-motors`, service installed and
  started by hand, not enabled at boot. Camera and detector notes: [`BOOTSTRAP.md`](BOOTSTRAP.md).

## NM profile hardening

- `FillMeUpLink` -> DHCP on `wlan0`.
- `autoconnect=yes`; priority `100`; retries `0` (forever).
- Wi-Fi power save `disabled` -> fewer idle/link-drop failures.
- Route metric: Wi-Fi `600`, Ethernet `100` -> Ethernet preferred when cabled, Wi-Fi remains fallback.
- Observed boot association + DHCP ≈ 8 s.

## Reconnect & credential invariants

- Dashboard safety is independent of network reconnect: browser sends fresh drive intent every `150 ms`; hardware guard brakes after `600 ms` without a fresh drive message. Generic WebSocket heartbeat never renews motion.
- No password or private key is stored in this repository.

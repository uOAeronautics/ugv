# BOOTSTRAP

Bringing a new device into the setup. The repository has two Pis (`adv034`, the car, and `adv034-2`,
the camera body) and two interchangeable gateways (the GL.iNet mini router or the ESP8266); see
[`NETWORK.md`](NETWORK.md). Everything here is safety level `S0`: nothing starts a motor.
Network facts (addresses, aliases) live in [`NETWORK.md`](NETWORK.md); the ESP firmware in
[`ESP_REPEATER.md`](ESP_REPEATER.md).

## New Raspberry Pi

1. Flash Raspberry Pi OS (Debian 13, 64-bit), enable ssh and Wi-Fi in the imager, and join the
   Pi to the car network (the ESP's `FillMeUpLink`, or the mini router's Wi-Fi, see `NETWORK.md`).
2. Find its address on the ESP dashboard (`http://192.168.8.1/`, Clients). Click its name to label
   it: labelled devices get a fixed address, `.100` for the first one named, after the next
   ESP restart.
3. Enroll ssh (asks for the Pi's password once, stores nothing):

```sh
tools/pi/enroll.sh <alias> <user>@<ip>
```

   It creates `~/.ssh/id_ed25519_<alias>`, pins the Pi's host key in `~/.ssh/known_hosts.<alias>`
   after you compare the fingerprint, adds the `Host <alias>` block and installs the key.
4. Look before changing anything:

```sh
tools/pi/survey.sh <alias>
```

5. Install the runtime. Behind the ESP the Pi's own downloads crawl (measured 2026-12-02: about
   90 kB/s Pi to internet, 250 kB/s Mac to Pi through the ESP), so build the dependencies on the
   Mac first, on a normal network (the script refuses to run on `FillMeUpLink`):

```sh
tools/pi/wheelhouse.sh        # normal Wi-Fi: aarch64 / CPython 3.13 wheels in runs/cache, needs docker (colima start)
tools/pi/bootstrap.sh <alias> # on FillMeUpLink: apt prerequisites, repo, wheelhouse, offline install, unit file
```

   `bootstrap.sh` flags: `--skip-env` (do not touch the Python environment), `--online` (install
   through the Pi from the internet, slow behind the ESP), `--wheelhouse DIR`, `--enable-i2c`. It
   skips the environment and the transfer by itself when `~/ugv/.venv/.lock-sha256` matches the
   deployed `uv.lock`. Rebuild the wheelhouse after `uv.lock` changes; a stale one is refused. The
   compiled packages (`spidev`, `rpi-ws281x`) are built in an arm64 container, so the Pi needs no
   compiler. A wired Ethernet link to the Pi would move the wheelhouse far faster than the ESP's
   radio (untested).
   The sudo password comes from `UGV_SUDO_PASSWORD_<ALIAS>` (alias upper-cased, `-` and `.` as `_`) or
   `UGV_SUDO_PASSWORD`, set in the shell or the gitignored repo `.env` (`.env.example`); it is sent
   over ssh to `sudo -S`, never stored by the script. Safe to re-run. It leaves
   `ugv-dashboard.service` installed but disabled and stopped, and does not install the camera
   drop-in `vision-camera.conf`. Starting the dashboard on a Pi with the car attached is the `S4`
   gate in [`SAFETY.md`](SAFETY.md), not part of bootstrap.
6. Give it a unique hostname so mDNS works (`raspberrypi.local` collides between Pis). Set it with
   `sudo hostnamectl set-hostname <alias>`, change the `127.0.1.1` line of `/etc/hosts` to match
   (otherwise `sudo` warns and is slow) and restart `avahi-daemon`. Then `<alias>.local` resolves from
   the Mac; the ESP itself is `ugv-gateway.local`.
7. Record the Pi in `NETWORK.md` and, if it is a car, in `STATE.md`.

## Camera-only body (no motor board yet)

`tools/pi/bootstrap.sh <alias> --no-motors --enable-i2c` installs a drop-in with `UGV_MOTORS=off`.
The dashboard then never opens the I2C bus: it serves the page and the camera stream, the state shows
`reason: motors-off`, and every drive command refuses ("I2C unavailable"). Without it the dashboard
exits at startup on a Pi with no PCA9685. When the Freenove PCB is attached, delete
`/etc/systemd/system/ugv-dashboard.service.d/motors-off.conf`, restart the service, and pass the `S4`
gate in [`SAFETY.md`](SAFETY.md) before any motion. The code change is in `RobotController.start`
(`src/ugv/web.py`, test `tests/test_motors_off.py`).

### Camera: Arducam UC-788 (Pivariety) on CSI

No kernel build is needed: the stock Raspberry Pi kernel (6.18) ships `arducam-pivariety.ko` and the
overlay. In `/boot/firmware/config.txt` set `camera_auto_detect=0` and add `dtoverlay=arducam-pivariety`
under `[all]` (back up first: `config.txt.pre-uc788`), reboot, then read the kernel log:

```sh
ssh <alias> 'dmesg | grep -i pivariety; rpicam-hello --list-cameras'
```

- `arducam-pivariety 10-000c: probe failed` with `Reading register 0x103 failed`, and an empty
  `sudo i2cdetect -y 10`, means nothing on the CSI ribbon answers: reseat the cable (Pi powered off,
  15-pin camera port not the display port, contacts the right way round) and check the camera's power.
- Kernel level works when `dmesg | grep pivariety` shows `firmware version: 0x10002`, `i2cdetect -y 10`
  shows `0c`, and `/dev/video0` exists under `unicam`. Seen on adv034-2 2026-12-02 once the ribbon made
  contact (a reboot is needed after connecting: CSI is not hot-pluggable).
- `rpicam-hello --list-cameras` says `No cameras available!` with the stock `rpicam-apps`: the
  Pivariety userspace is Arducam's libcamera/rpicam build. Done on adv034-2 2026-12-02 (Debian 13,
  kernel 6.18, arm64) from `install_pivariety_pkgs.sh -p libcamera_dev` / `-p libcamera_apps`, which
  for trixie only fetch `.deb` files listed in Arducam's `*_trixie_links.txt` (release
  `libcamera-v0.0.5` / `libcamera-apps-v0.0.5` of `ArduCAM/Arducam-Pivariety-V4L2-Driver`). Behind the
  ESP, download them on the Mac (about 2 MB) and install four on the Pi: `libcamera0.8`,
  `libcamera-ipa` (both `0.8.0+rpt20261106-2`), `librpicam-app1` and `rpicam-apps-core` (`1.15.0-2`,
  inside the `rpicam-apps_1.15.0-2_arm64_trixie.zip`), with `apt-get install --reinstall ./*.deb`. They
  have no maintainer scripts. Take the newest entry of the links file that matches the Pi's installed
  `libcamera0.x` version. Result: `rpicam-hello --list-cameras` lists `arducam-pivariety`
  (1600x1300 mono, up to 120 fps at 1280x720), `rpicam-still` captures, the dashboard reports
  `camera_fps` 29.9.
- A standard Raspberry Pi camera needs the original `camera_auto_detect=1` instead.

### Plane (airframe) detector on a new Pi

The bootstrap deploys code only; `runs/` is not synced and holds no weights in git. Copy a model
directory (`model.onnx`, `meta.json`) to `~/ugv/runs/pose_train/` on the Pi, for example
`rsync -a runs/pose_train/<tag> adv034-2:ugv/runs/pose_train/`. The dashboard's default tag may not be
the one you copied: send `{"type":"plane","enabled":true,"model":"<tag>"}` on the `/ws` socket (the
Plane switch in the page does the same). The switch is not persistent across a dashboard restart. On
the Pi 3 (adv034-2) inference with `yolo26n-pose-v1-416-int8` takes about 450 ms, so about 2 fps
(2026-12-02). See [`yolo-pose-pi`](../.agents/skills/yolo-pose-pi/SKILL.md).

## New ESP8266 board

```sh
firmware/esp_repeater/setup.sh [port]
```

Probes the chip and flash size, creates `.env` with generated passwords (printed once), builds and
flashes. Edit `.env` (access point name, uplink) and re-run to apply. `monitor.sh` is the serial
monitor with DTR and RTS held low.

## Things that went wrong once

- **Host key changed.** An address reused by another Pi trips `Host key verification failed`. That
  is the pin working. Check which device holds the address (ESP dashboard, Clients) before
  anything else. Never delete the old Pi's `known_hosts` line.
- **Passphrase-protected ssh key.** A script cannot sign with it, so each host gets its own
  passphrase-less key from `enroll.sh`.
- **Addresses moved after an ESP restart.** Unlabelled clients take addresses in join order.
  Label the Pi in the dashboard so it keeps `.100`.
- **Wheelhouse build fails on the first run.** Colima only shares the home directory into its VM, so
  anything staged under `/var/folders` is invisible to the container. The script stages under
  `runs/cache`.
- **No DNS on the Pi.** A client that joins before the ESP has its uplink is given the ESP as DNS
  server. The ESP uses a 2 minute DHCP lease, so the client picks up the real DNS on its next
  renewal.
- **`ping` fails but the network works.** The CBY-Makerspace uplink drops ICMP. Test with TCP
  (`curl http://1.1.1.1`).
- **Serial monitor looks like a boot loop.** A tool that asserts DTR/RTS resets the D1 clone
  repeatedly. Use `monitor.sh`.
- **`.env` change has no effect.** Whatever was saved from the dashboard is stored on the device
  and wins. `uvx platformio run -t erase`, then flash, to go back to `.env`.

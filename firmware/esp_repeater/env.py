# ruff: noqa: F821  (Import and env are injected by SCons)
"""PlatformIO pre-build script: turn .env into C macros.

Secrets stay out of the source. .env is read at build time and is gitignored;
.env.example lists every key. The values are only first-boot defaults: whatever
is saved from the dashboard on the device wins afterwards.
"""

from pathlib import Path

Import("env")

REQUIRED = ("UGV_AP_SSID", "UGV_AP_PASSWORD", "UGV_ADMIN_PASSWORD")
OPTIONAL = (
    "UGV_AP_IP",
    "UGV_UPLINK_MODE",
    "UGV_UPLINK_SSID",
    "UGV_UPLINK_PASSWORD",
    "UGV_UPLINK_USERNAME",
    "UGV_UPLINK_IDENTITY",
)
INTEGERS = ("UGV_AP_CHANNEL",)


def fail(message):
    print(f"\n.env error: {message}\n")
    env.Exit(1)


def read_values(path):
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


path = Path(env["PROJECT_DIR"]) / ".env"
if not path.exists():
    fail("copy .env.example to .env and fill it in (firmware/esp_repeater/.env)")

values = read_values(path)
for key in REQUIRED:
    if not values.get(key):
        fail(f"{key} is required")
if len(values["UGV_AP_PASSWORD"]) < 8:
    fail("UGV_AP_PASSWORD needs 8 or more characters (WPA2)")
if values.get("UGV_UPLINK_MODE", "psk") not in ("psk", "peap"):
    fail("UGV_UPLINK_MODE must be psk or peap")
if values.get("UGV_UPLINK_MODE") == "peap" and not values.get("UGV_UPLINK_USERNAME"):
    fail("UGV_UPLINK_MODE=peap needs UGV_UPLINK_USERNAME")

for key in REQUIRED + OPTIONAL:
    if key in values:
        env.Append(CPPDEFINES=[(key, env.StringifyMacro(values[key]))])
for key in INTEGERS:
    if key in values:
        env.Append(CPPDEFINES=[(key, int(values[key]))])

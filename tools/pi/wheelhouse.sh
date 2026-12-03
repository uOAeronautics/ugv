#!/usr/bin/env bash
# Build an offline wheelhouse for the Pi runtime: every dependency of committed HEAD as an
# aarch64 / CPython 3.13 wheel, plus the build backend and uv itself, so a Pi installs with
# nothing from the internet. Compiled packages (spidev, rpi-ws281x) are built here in an
# arm64 Linux container, so the Pi needs no compiler either.
# usage: tools/pi/wheelhouse.sh [output-dir]      (default runs/cache/wheelhouse-cp313-aarch64)
#
# Run it on a normal fast network, not on FillMeUpLink: the ESP link is under 1 Mbit/s. Then
# rejoin FillMeUpLink and run tools/pi/bootstrap.sh. Needs docker (colima start) and uv.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
out=${1:-$repo/runs/cache/wheelhouse-cp313-aarch64}

gateway=$(route -n get default 2>/dev/null | awk '/gateway/{print $2}')
if [[ "$gateway" == "192.168.8.1" ]]; then
  echo "this Mac is on FillMeUpLink (the ESP, under 1 Mbit/s). Join a normal network, run this, then rejoin." >&2
  exit 1
fi
docker info >/dev/null 2>&1 || { echo "docker is not running: colima start" >&2; exit 1; }

# Staged under the repo: colima shares only the home directory into its VM, not /var/folders.
mkdir -p "$repo/runs/cache"
src=$(mktemp -d "$repo/runs/cache/wheelhouse-src.XXXXXX")
trap 'rm -rf "$src"' EXIT
git -C "$repo" archive HEAD pyproject.toml uv.lock README.md .python-version src | tar -x -C "$src"
(cd "$src" && uv export --frozen --no-dev --no-emit-project --no-hashes --no-header -o requirements.txt)

mkdir -p "$out"
# The image is Debian 12, older than the Pi's Debian 13, so what it builds runs there too.
docker run --rm --platform linux/arm64 -v "$out:/out" -v "$src:/src:ro" python:3.13-bookworm bash -euc '
  python - > /tmp/build-requires.txt <<PY
import tomllib
print(*tomllib.load(open("/src/pyproject.toml", "rb"))["build-system"]["requires"], sep="\n")
PY
  pip wheel --quiet --wheel-dir /out -r /src/requirements.txt -r /tmp/build-requires.txt uv
'

cp "$src/requirements.txt" "$out/requirements.txt"
shasum -a 256 "$src/uv.lock" | cut -d' ' -f1 > "$out/uv.lock.sha256"
echo "wheelhouse: $(ls "$out"/*.whl | wc -l | tr -d ' ') wheels, $(du -sh "$out" | cut -f1), for uv.lock $(cut -c1-12 "$out/uv.lock.sha256")"
echo "next: rejoin FillMeUpLink, then tools/pi/bootstrap.sh <alias>"

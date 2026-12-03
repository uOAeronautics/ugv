#!/usr/bin/env bash
# Put the ugv runtime on a Pi that already has an ssh alias (see enroll.sh). Safe to re-run.
# usage: tools/pi/bootstrap.sh <alias> [--wheelhouse DIR | --online] [--skip-env] [--no-motors] [--enable-i2c]
#
# - Deploys committed HEAD, never the working tree, so what is on the Pi is a known commit
#   (written to ~/ugv/.deployed-commit).
# - Offline by default when a wheelhouse exists (tools/pi/wheelhouse.sh): the Pi downloads
#   nothing, needs no compiler, and only the wheelhouse crosses the ESP link. --online
#   installs from the internet through the Pi instead (slow behind the ESP).
# - Skips the environment install, and so the wheelhouse transfer, when the Pi already has one
#   built from this uv.lock (marker ~/ugv/.venv/.lock-sha256), or with --skip-env.
# - Installs the dashboard unit but leaves it disabled and stopped: nothing here can move a
#   motor. Enabling it is a hardware change and needs the gate in docs/SAFETY.md.
# - --no-motors installs a drop-in for a camera-only body (UGV_MOTORS=off, no brake step).
# - Does not install the camera drop-in vision-camera.conf (per car).
# sudo on the Pi: passwordless works as is; otherwise set UGV_SUDO_PASSWORD_<ALIAS> or
# UGV_SUDO_PASSWORD in the shell or in the repo's .env (see .env.example). It is sent over
# the ssh channel to `sudo -S`, never put on a command line or written to disk.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
# shellcheck source=../lib/env.sh
source "$repo/tools/lib/env.sh"
load_env "$repo/.env"

alias_name=${1:?usage: bootstrap.sh <alias> [--wheelhouse DIR | --online] [--skip-env] [--no-motors] [--enable-i2c]}
shift
wheelhouse="$repo/runs/cache/wheelhouse-cp313-aarch64"
online=false
skip_env=false
no_motors=false
enable_i2c=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wheelhouse) wheelhouse=${2:?--wheelhouse needs a directory}; shift 2 ;;
    --online) online=true; shift ;;
    --skip-env) skip_env=true; shift ;;
    --no-motors) no_motors=true; shift ;;
    --enable-i2c) enable_i2c=true; shift ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
done
offline=false
if ! $online && [[ -f "$wheelhouse/requirements.txt" ]]; then offline=true; fi
if ! $online && ! $offline; then
  echo "no wheelhouse at $wheelhouse: installing online (slow behind the ESP). Build one with tools/pi/wheelhouse.sh" >&2
fi

sudo_pw=$(sudo_password_for "$alias_name")
remote() { ssh -o BatchMode=yes "$alias_name" "$@"; }
rsudo() {
  if [[ -n "$sudo_pw" ]]; then
    printf '%s\n' "$sudo_pw" | remote "sudo -S -p '' $*"
  else
    remote "sudo -n $*"
  fi
}

commit=$(git -C "$repo" rev-parse --short HEAD)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
paths=()
for path in pyproject.toml uv.lock README.md .python-version src config; do
  git -C "$repo" ls-files --error-unmatch "$path" >/dev/null 2>&1 && paths+=("$path")
done
git -C "$repo" archive HEAD "${paths[@]}" | tar -x -C "$stage"

lock_sha=$(shasum -a 256 "$stage/uv.lock" | cut -d' ' -f1)
need_env=true
if $skip_env; then
  need_env=false
elif [[ "$(remote 'cat ~/ugv/.venv/.lock-sha256 2>/dev/null || true')" == "$lock_sha" ]] \
  && remote 'cd ~/ugv && .venv/bin/python -c "import ugv"' >/dev/null 2>&1; then
  need_env=false
  echo "environment on the Pi already matches uv.lock: nothing to transfer"
fi
if $need_env && $offline; then
  [[ "$lock_sha" == "$(cat "$wheelhouse/uv.lock.sha256" 2>/dev/null)" ]] \
    || { echo "wheelhouse was built for a different uv.lock than HEAD: rebuild with tools/pi/wheelhouse.sh" >&2; exit 1; }
fi
if remote 'pgrep -x uv >/dev/null'; then
  echo "another uv is still running on the Pi; wait for it to finish and re-run" >&2
  exit 1
fi

echo "== prerequisites"
packages="git rsync curl i2c-tools v4l-utils"
if $need_env && ! $offline; then packages="$packages build-essential python3-dev"; fi
rsudo true || { echo "sudo needs a password on this Pi: set UGV_SUDO_PASSWORD_<ALIAS> in .env" >&2; exit 1; }
if ! remote "dpkg -s $packages >/dev/null 2>&1"; then
  rsudo apt-get update -qq
  rsudo env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $packages
fi
if $enable_i2c; then rsudo raspi-config nonint do_i2c 0; fi

echo "== sync committed HEAD"
rsync -az --delete --exclude .venv --exclude runs --exclude .deployed-commit \
  -e "ssh -o BatchMode=yes" "$stage/" "$alias_name:ugv/"
echo "$commit" | remote 'cat > ~/ugv/.deployed-commit'

if ! $need_env; then
  echo "== environment: skipped"
elif $offline; then
  echo "== wheelhouse to the Pi (resumable)"
  remote 'mkdir -p ~/wheelhouse'
  rsync -a --partial --delete --progress -e "ssh -o BatchMode=yes" "$wheelhouse/" "$alias_name:wheelhouse/"

  echo "== uv and environment (offline)"
  remote 'bash -s' <<'REMOTE'
set -euo pipefail
mkdir -p ~/.local/bin
python3 - <<'PY'
import glob, os, zipfile

wheel = sorted(glob.glob(os.path.expanduser("~/wheelhouse/uv-*.whl")))[-1]
with zipfile.ZipFile(wheel) as archive:
    member = next(name for name in archive.namelist() if name.endswith("/scripts/uv"))
    target = os.path.expanduser("~/.local/bin/uv")
    with open(target, "wb") as handle:
        handle.write(archive.read(member))
    os.chmod(target, 0o755)
PY
export PATH="$HOME/.local/bin:$PATH"
cd ~/ugv
uv venv --python /usr/bin/python3 --allow-existing .venv
uv pip install --python .venv/bin/python --no-index --find-links ~/wheelhouse -r ~/wheelhouse/requirements.txt
uv pip install --python .venv/bin/python --no-index --find-links ~/wheelhouse --no-deps -e .
REMOTE
else
  echo "== uv and environment (online)"
  remote 'export PATH="$HOME/.local/bin:$PATH"; command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh'
  remote 'export PATH="$HOME/.local/bin:$PATH"; cd ~/ugv && uv sync --frozen --no-dev'
fi

if $need_env; then
  echo "$lock_sha" | remote 'cat > ~/ugv/.venv/.lock-sha256'
fi

echo "== service unit (installed, not enabled, not started)"
user=$(remote whoami)
sed "s#@USER@#$user#g" "$here/ugv-dashboard.service.in" | remote 'cat > /tmp/ugv-dashboard.service'
rsudo install -m 644 /tmp/ugv-dashboard.service /etc/systemd/system/ugv-dashboard.service
remote 'rm /tmp/ugv-dashboard.service'
if $no_motors; then
  remote 'cat > /tmp/motors-off.conf' < "$here/ugv-dashboard-motors-off.conf"
  rsudo mkdir -p /etc/systemd/system/ugv-dashboard.service.d
  rsudo install -m 644 /tmp/motors-off.conf /etc/systemd/system/ugv-dashboard.service.d/motors-off.conf
  remote 'rm /tmp/motors-off.conf'
fi
rsudo systemctl daemon-reload

echo "== verify"
remote 'cd ~/ugv && .venv/bin/python -c "import ugv, ugv.parking; print(\"ugv imports ok\")"'
echo "deployed $commit to $alias_name. Next: tools/pi/survey.sh $alias_name"

#!/usr/bin/env bash
# Enroll a new Pi for ssh: a dedicated key, a pinned host key and an ssh alias.
# usage: tools/pi/enroll.sh <alias> <user>@<ip> [--fingerprint SHA256:...]
#
# Asks for the Pi's password once (ssh-copy-id) and never stores it. The host key is
# pinned in ~/.ssh/known_hosts.<alias>, not in known_hosts: an address reused by another
# Pi then fails loudly instead of being trusted, and the old Pi's entry is left alone.
# Get the fingerprint on the Pi with: ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
set -euo pipefail

alias_name=${1:?usage: enroll.sh <alias> <user>@<ip> [--fingerprint SHA256:...]}
target=${2:?usage: enroll.sh <alias> <user>@<ip> [--fingerprint SHA256:...]}
expected=""
[[ "${3:-}" == "--fingerprint" ]] && expected=${4:?--fingerprint needs a value}
user=${target%@*}
host=${target#*@}
key="$HOME/.ssh/id_ed25519_$alias_name"
known="$HOME/.ssh/known_hosts.$alias_name"

[[ -f "$key" ]] || ssh-keygen -q -t ed25519 -N "" -C "$(whoami)@$(hostname -s)->$alias_name" -f "$key"

scan=$(ssh-keyscan -t ed25519 "$host" 2>/dev/null || true)
[[ -n "$scan" ]] || { echo "no ed25519 host key from $host: is ssh enabled on the Pi?" >&2; exit 1; }
seen=$(ssh-keygen -lf <(echo "$scan") | awk '{print $2}')
echo "host key fingerprint: $seen"
if [[ -n "$expected" ]]; then
  [[ "$expected" == "$seen" ]] || { echo "fingerprint mismatch, expected $expected" >&2; exit 1; }
else
  read -r -p "Does this match the one on the Pi? [y/N] " answer
  [[ "$answer" == "y" ]] || exit 1
fi
echo "$scan" > "$known"

if ! grep -q "^Host $alias_name\$" "$HOME/.ssh/config" 2>/dev/null; then
  cat >> "$HOME/.ssh/config" <<EOF

Host $alias_name
    HostName $host
    User $user
    IdentityFile $key
    IdentitiesOnly yes
    UserKnownHostsFile $known
    StrictHostKeyChecking yes
EOF
fi

ssh-copy-id -i "$key.pub" -o UserKnownHostsFile="$known" -o StrictHostKeyChecking=yes "$target"
ssh -o BatchMode=yes "$alias_name" 'echo enrolled: $(hostname) as $(whoami)'

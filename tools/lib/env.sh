#!/usr/bin/env bash
# Load KEY=VALUE lines from a .env file into the environment, without executing it.
# Values are taken literally (a $ or ! in a password is fine), surrounding quotes are
# dropped, and variables already set in the environment win over the file.
# usage: source tools/lib/env.sh; load_env /path/to/.env
load_env() {
  local file=$1 key value
  [[ -f "$file" ]] || return 0
  while IFS='=' read -r key value || [[ -n "$key" ]]; do
    key=${key//[[:space:]]/}
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    if [[ "$value" =~ ^\"(.*)\"$ || "$value" =~ ^\'(.*)\'$ ]]; then value=${BASH_REMATCH[1]}; fi
    [[ -n "${!key+x}" ]] || export "$key=$value"
  done < "$file"
}

# The sudo password for one Pi: UGV_SUDO_PASSWORD_<ALIAS> (alias upper-cased, - and . as _),
# else UGV_SUDO_PASSWORD, else empty.
sudo_password_for() {
  local name="UGV_SUDO_PASSWORD_$(printf '%s' "$1" | tr 'a-z.-' 'A-Z__')"
  printf '%s' "${!name:-${UGV_SUDO_PASSWORD:-}}"
}

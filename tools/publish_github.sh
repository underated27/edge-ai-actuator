#!/bin/sh
# Publish this reviewed repository privately using the user's authenticated GitHub CLI.
set -eu
cd "$(dirname "$0")/.."
GH_BIN=${GH_BIN:-gh}
REPO_NAME=${REPO_NAME:-edge-ai-actuator}
"$GH_BIN" auth status --hostname github.com
OWNER=$("$GH_BIN" api user --jq .login)
if [ "$(git branch --show-current)" != main ]; then
  printf '%s\n' 'Expected the reviewed main branch; no publication performed.' >&2
  exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
  printf '%s\n' 'Commit reviewed changes before publication; no publication performed.' >&2
  exit 1
fi
if git remote get-url origin >/dev/null 2>&1; then
  printf '%s\n' 'An origin remote already exists. Review it before any further push.' >&2
  exit 1
fi
"$GH_BIN" repo create "$OWNER/$REPO_NAME" --private --source . --remote origin --push \
  --description 'Multisensor robotic actuator monitoring: Python signal processing, ESP32/Wokwi inference, live hardware, and recorded-data research.'
"$GH_BIN" repo view "$OWNER/$REPO_NAME" --json url,visibility,nameWithOwner

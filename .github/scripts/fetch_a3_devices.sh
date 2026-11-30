#!/usr/bin/env bash
# Fetch the A3 device list snapshot used by manual, scheduled and fork-PR CI.
#
# The source is FIXED: tile-ai/tilelang-ascend's ci-config branch,
# a3-devices.json, from the official GitHub endpoints. Environment variables
# cannot redirect it; a failed fetch stops the job before tests start and
# never falls back to a local value or a single device. A2 and non-A3
# runners do not call this script (guarded in ci_cd.yml).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./a3_config_fetch.sh
. "${SCRIPT_DIR}/a3_config_fetch.sh"

a3_config_fetch_main \
  "tile-ai/tilelang-ascend" \
  "ci-config" \
  "a3-devices.json" \
  "https://api.github.com" \
  "https://raw.githubusercontent.com" \
  65536
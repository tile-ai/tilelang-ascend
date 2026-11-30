#!/usr/bin/env bash
# Fetch the A3 device list snapshot from the fixed configuration source.
#
# Used by ci_cd.yml for manual, scheduled and fork-PR runs alike. The source
# is always tile-ai/tilelang-ascend's ci-config branch (never PR-controlled
# owner/URL/ref). The branch head SHA is resolved first and the file is then
# read at that exact SHA, so one job consumes one immutable snapshot.
#
# Environment:
#   CONFIG_OWNER_REPO  (default: tile-ai/tilelang-ascend)
#   CONFIG_BRANCH      (default: ci-config)
#   CONFIG_FILE        (default: a3-devices.json)
#   GITHUB_TOKEN       optional read-only token to avoid API rate limits
#   OUT_KEY            GITHUB_OUTPUT key to write the device list to
#
# Exits non-zero (failing the job before any test starts) when the source is
# unreachable, the file is missing, the JSON is malformed, or the device list
# is invalid. Never falls back to a local or single-device default.

set -euo pipefail

CONFIG_OWNER_REPO="${CONFIG_OWNER_REPO:-tile-ai/tilelang-ascend}"
CONFIG_BRANCH="${CONFIG_BRANCH:-ci-config}"
CONFIG_FILE="${CONFIG_FILE:-a3-devices.json}"
OUT_KEY="${OUT_KEY:-devices}"
API_BASE="${CONFIG_API_BASE:-https://api.github.com}"
RAW_BASE="${CONFIG_RAW_BASE:-https://raw.githubusercontent.com}"
MAX_FILE_BYTES=65536

AUTH_ARGS=()
if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  AUTH_ARGS=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
fi

CURL=(curl -fsSL --connect-timeout 10 --max-time 30 --retry 3 --retry-delay 2)

# 1. Resolve the config branch commit SHA (single snapshot per job).
if ! ref_json="$("${CURL[@]}" "${AUTH_ARGS[@]}" \
     "${API_BASE}/repos/${CONFIG_OWNER_REPO}/git/ref/heads/${CONFIG_BRANCH}" 2>/dev/null)"; then
  echo "::error::unable to resolve config branch ${CONFIG_BRANCH} of ${CONFIG_OWNER_REPO}"
  exit 1
fi

if ! CONFIG_SHA="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["object"]["sha"])' <<<"${ref_json}")"; then
  echo "::error::malformed response while resolving config branch"
  exit 1
fi
if [[ ! "${CONFIG_SHA}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "::error::unexpected config SHA format"
  exit 1
fi

# 2. Read the published file at that exact SHA.
if ! raw_file="$("${CURL[@]}" "${RAW_BASE}/${CONFIG_OWNER_REPO}/${CONFIG_SHA}/${CONFIG_FILE}" 2>/dev/null)"; then
  echo "::error::config file ${CONFIG_FILE} missing or unreachable at ${CONFIG_SHA}"
  exit 1
fi

size_bytes="$(printf '%s' "${raw_file}" | wc -c)"
if (( size_bytes > MAX_FILE_BYTES )); then
  echo "::error::config file exceeds size limit (${size_bytes} bytes)"
  exit 1
fi

# 3. Parse the JSON and validate the device list (strict data parsing, no eval).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! devices="$(printf '%s' "${raw_file}" | python3 "${SCRIPT_DIR}/validate_a3_devices.py" 2>/dev/null)"; then
  echo "::error::config file failed validation"
  exit 1
fi

if [[ ! "${devices}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "::error::invalid device list '${devices}'"
  exit 1
fi

if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
  printf '%s\n' "${OUT_KEY}=${devices}" >> "${GITHUB_OUTPUT}"
fi
echo "config source: ${CONFIG_OWNER_REPO}@${CONFIG_BRANCH} (${CONFIG_SHA}) file ${CONFIG_FILE}"
echo "device list: ${devices} (count: $(awk -F, '{print NF}' <<<"${devices}"))"

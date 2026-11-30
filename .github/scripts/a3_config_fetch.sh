#!/usr/bin/env bash
# Library of functions for fetching the A3 device config snapshot.
#
# Functions only: sourcing this file has no side effects. All source
# locations are explicit parameters of a3_config_fetch_main(); nothing is
# read from the ambient environment except GITHUB_TOKEN (optional read-only
# auth, sent ONLY to the API endpoint) and GITHUB_OUTPUT (GitHub Actions
# output plumbing).
#
# Test boundary: verification suites source this file and call
# a3_config_fetch_main() with mock endpoints. The production entry point
# fetch_a3_devices.sh hardcodes the official endpoints and has no overrides.

a3_config_fetch_main() {
  local owner_repo="${1:?owner/repo}"
  local branch="${2:?branch}"
  local file="${3:?file}"
  local api_base="${4:?api base}"
  local raw_base="${5:?raw base}"
  local max_bytes="${6:-65536}"

  local token="${GITHUB_TOKEN:-}"
  local auth_args=()
  if [[ -n "${token}" ]]; then
    auth_args=(-H "Authorization: Bearer ${token}")
  fi

  local curl_cmd=(curl -fsSL --connect-timeout 10 --max-time 30 --retry 3 --retry-delay 2)
  local ref_json config_sha raw_file devices size_bytes target_dir

  # 1. Resolve the config branch commit SHA: one job, one immutable snapshot.
  if ! ref_json="$("${curl_cmd[@]}" "${auth_args[@]}" \
       "${api_base}/repos/${owner_repo}/git/ref/heads/${branch}" 2>/dev/null)"; then
    echo "::error::unable to resolve config branch ${branch} of ${owner_repo}"
    return 1
  fi

  if ! config_sha="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["object"]["sha"])' <<<"${ref_json}")"; then
    echo "::error::malformed response while resolving config branch"
    return 1
  fi
  if [[ ! "${config_sha}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "::error::unexpected config SHA format"
    return 1
  fi

  # 2. Read the published file at that exact SHA (no auth header on this host).
  if ! raw_file="$("${curl_cmd[@]}" \
       "${raw_base}/${owner_repo}/${config_sha}/${file}" 2>/dev/null)"; then
    echo "::error::config file ${file} missing or unreachable at ${config_sha}"
    return 1
  fi

  size_bytes="$(printf '%s' "${raw_file}" | wc -c)"
  if (( size_bytes > max_bytes )); then
    echo "::error::config file exceeds size limit (${size_bytes} bytes)"
    return 1
  fi

  # 3. Strict data parsing with the shared validator (no source/eval).
  target_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if ! devices="$(printf '%s' "${raw_file}" | python3 "${target_dir}/validate_a3_devices.py" 2>/dev/null)"; then
    echo "::error::config file failed validation"
    return 1
  fi
  if [[ ! "${devices}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "::error::invalid device list '${devices}'"
    return 1
  fi

  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    printf 'devices=%s\n' "${devices}" >> "${GITHUB_OUTPUT}"
  fi
  echo "config source: ${owner_repo}@${branch} (${config_sha}) file ${file}"
  echo "device list: ${devices} (count: $(awk -F, '{print NF}' <<<"${devices}"))"
  return 0
}
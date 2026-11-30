#!/usr/bin/env bash
# Local verification for the A3 CI config sync change (hardened revision 2).
#
# Runs the REAL production implementation files against local mocks
# (file:// bare repos, local HTTP servers bound to 127.0.0.1:0 with reported
# ports, recording fake curl). No fixed ports are killed or probed: services
# not started by this script are never touched. NPU not required. Local
# simulation only: this is NOT GitHub production end-to-end verification.
set -u
VERIFY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$VERIFY_DIR/.." && pwd)"
SCRIPTS="$ROOT/.github/scripts"
LOG="$VERIFY_DIR/verification.log"
WORK="$(mktemp -d)"
MOCK_PID=""; MOCK_PID2=""; MOCK_PID3=""; STUB_PID=""; STUB_PID2=""
# Terminate-and-await for processes started by this script only. Uses a
# bounded kill/poll loop instead of the wait builtin: under some shells the
# wait builtin never returns when SIGCHLD delivery is delayed, and this suite
# must not hang on its own mock cleanup.
stop_child() { # pid
  local pid="$1" i
  [ -n "$pid" ] || return 0
  kill "$pid" 2>/dev/null || true
  for i in $(seq 1 50); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.1
  done
  kill -9 "$pid" 2>/dev/null || true
  for i in $(seq 1 20); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.1
  done
  return 0
}
cleanup() {
  stop_child "$MOCK_PID"
  stop_child "$MOCK_PID2"
  stop_child "$MOCK_PID3"
  stop_child "$STUB_PID"
  stop_child "$STUB_PID2"
}
trap cleanup EXIT
pass=0; fail=0
check() {
  if [ "$2" = "ok" ]; then pass=$((pass+1)); echo "PASS: $1" | tee -a "$LOG"
  else fail=$((fail+1)); echo "FAIL: $1" | tee -a "$LOG"; fi
}
: > "$LOG"
PY="python3"

wait_http() { # $1=portfile $2=probe-path
  local i p=""
  for i in $(seq 1 40); do
    [ -s "$1" ] && p="$(cat "$1")"
    if [ -n "$p" ] && curl -fsSL -o /dev/null "http://127.0.0.1:${p}$2" 2>/dev/null; then
      return 0
    fi
    sleep 0.25
  done
  return 1
}

echo "=== 0a. unrelated stub services occupy the legacy fixed ports ===" | tee -a "$LOG"
# These stubs stand in for unrelated test services. They are started BY this
# script (so they may be stopped by it) and must survive the whole suite:
# the suite must never kill or rely on fixed ports.
stub() {
  "$PY" -c '
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
try:
    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
except OSError:
    pass
' "$1"
}
stub 38129 & STUB_PID=$!
stub 38130 & STUB_PID2=$!

echo "=== 0. syntax and no-backdoor static checks ===" | tee -a "$LOG"
$PY -c 'import yaml,sys
for f in sys.argv[1:]:
    yaml.safe_load(open(f))
print("workflow YAML OK")' \
  "$ROOT/.github/workflows/ci_cd.yml" "$ROOT/.github/workflows/sync_ci_config.yml" \
  >"$WORK/y1.log" 2>&1
check "workflow YAML syntax" "$(grep -q 'workflow YAML OK' "$WORK/y1.log" && echo ok || echo FAIL)"
bash -n "$SCRIPTS/fetch_a3_devices.sh" && check "fetch entry bash syntax" ok || check "fetch entry bash syntax" FAIL
bash -n "$SCRIPTS/a3_config_fetch.sh" && check "fetch lib bash syntax" ok || check "fetch lib bash syntax" FAIL
$PY -m py_compile "$SCRIPTS/sync_ci_config.py" "$SCRIPTS/ci_config_sync.py" "$SCRIPTS/validate_a3_devices.py" \
  && check "python scripts compile" ok || check "python scripts compile" FAIL
if grep -nE 'CONFIG_(OWNER_REPO|BRANCH|FILE|API_BASE|RAW_BASE)' "$SCRIPTS/fetch_a3_devices.sh"; then
  check "fetch entry has no source override backdoor" FAIL
else
  check "fetch entry has no source override backdoor" ok
fi
if grep -nE 'CONFIG_(REMOTE_URL_TEMPLATE|BRANCH|FILE)|GITHUB_REPOSITORY' "$SCRIPTS/sync_ci_config.py"; then
  check "sync entry has no target override backdoor" FAIL
else
  check "sync entry has no target override backdoor" ok
fi
grep -q 'tile-ai/tilelang-ascend' "$SCRIPTS/fetch_a3_devices.sh" \
  && grep -q 'https://api.github.com' "$SCRIPTS/fetch_a3_devices.sh" \
  && grep -q 'https://raw.githubusercontent.com' "$SCRIPTS/fetch_a3_devices.sh" \
  && check "fetch entry pins official endpoints" ok || check "fetch entry pins official endpoints" FAIL
grep -q 'tile-ai/tilelang-ascend' "$SCRIPTS/sync_ci_config.py" \
  && grep -q 'https://github.com/' "$SCRIPTS/sync_ci_config.py" \
  && check "sync entry pins production target" ok || check "sync entry pins production target" FAIL
set +e
GITHUB_TOKEN= A3_CI_DEVICE_LIST=0,1 $PY "$SCRIPTS/sync_ci_config.py" >"$WORK/e1.log" 2>&1; r1=$?
GITHUB_TOKEN=dummy A3_CI_DEVICE_LIST= $PY "$SCRIPTS/sync_ci_config.py" >"$WORK/e2.log" 2>&1; r2=$?
GITHUB_TOKEN=dummy A3_CI_DEVICE_LIST=0,x $PY "$SCRIPTS/sync_ci_config.py" >"$WORK/e3.log" 2>&1; r3=$?
set -e
check "sync entry: missing token rejected" "$([ "$r1" = 1 ] && grep -q 'GITHUB_TOKEN' "$WORK/e1.log" && echo ok || echo FAIL)"
check "sync entry: empty variable rejected" "$([ "$r2" = 1 ] && grep -q 'empty' "$WORK/e2.log" && echo ok || echo FAIL)"
check "sync entry: invalid variable rejected" "$([ "$r3" = 1 ] && grep -q 'invalid' "$WORK/e3.log" && echo ok || echo FAIL)"

echo "=== 0b. validate_a3_devices.py strict schema ===" | tee -a "$LOG"
val() { printf '%s' "$1" | $PY "$SCRIPTS/validate_a3_devices.py" >"$WORK/out" 2>"$WORK/err"; echo $?; }
val_ok() { [ "$(val "$1")" = "0" ]; }
val_bad() { [ "$(val "$1")" != "0" ]; }
check "schema 1 valid, order preserved" "$(val_ok '{"schema_version":1,"a3_devices":[0,2,1]}' && [ "$(cat $WORK/out)" = "0,2,1" ] && echo ok || echo FAIL)"
check "schema 1 valid single device" "$(val_ok '{"schema_version":1,"a3_devices":[8]}' && echo ok || echo FAIL)"
check "missing schema_version rejected" "$(val_bad '{"a3_devices":[0,1]}' && echo ok || echo FAIL)"
check "schema_version 99 rejected" "$(val_bad '{"schema_version":99,"a3_devices":[0,1]}' && echo ok || echo FAIL)"
check "schema_version true rejected" "$(val_bad '{"schema_version":true,"a3_devices":[0,1]}' && echo ok || echo FAIL)"
check "schema_version \"1\" rejected" "$(val_bad '{"schema_version":"1","a3_devices":[0,1]}' && echo ok || echo FAIL)"
check "schema_version 1.0 rejected" "$(val_bad '{"schema_version":1.0,"a3_devices":[0,1]}' && echo ok || echo FAIL)"
check "schema_version null rejected" "$(val_bad '{"schema_version":null,"a3_devices":[0,1]}' && echo ok || echo FAIL)"
check "empty raw fails" "$(printf '' | $PY "$SCRIPTS/validate_a3_devices.py" >/dev/null 2>&1 && echo FAIL || echo ok)"
check "non-numeric fails" "$(val_bad '{"schema_version":1,"a3_devices":[0,"x"]}' && echo ok || echo FAIL)"
check "negative fails" "$(val_bad '{"schema_version":1,"a3_devices":[-1]}' && echo ok || echo FAIL)"
check "float fails" "$(val_bad '{"schema_version":1,"a3_devices":[1.5]}' && echo ok || echo FAIL)"
check "bool fails" "$(val_bad '{"schema_version":1,"a3_devices":[1,true]}' && echo ok || echo FAIL)"
check "duplicate fails" "$(val_bad '{"schema_version":1,"a3_devices":[0,1,1]}' && echo ok || echo FAIL)"
check "missing field fails" "$(val_bad '{"schema_version":1}' && echo ok || echo FAIL)"
check "malformed json fails" "$(val_bad '{not json' && echo ok || echo FAIL)"
check "non-dict fails" "$(val_bad '[0,1]' && echo ok || echo FAIL)"
check "empty list fails" "$(val_bad '{"schema_version":1,"a3_devices":[]}' && echo ok || echo FAIL)"
check "newline injection fails" "$(val_bad '{"schema_version":1,"a3_devices":["0\n1"]}' && echo ok || echo FAIL)"

echo "=== 1. sync publish regressions (sync_tests.py) ===" | tee -a "$LOG"
$PY "$VERIFY_DIR/sync_tests.py" 2>&1 | tee -a "$LOG" >/dev/null
check "sync publish regression driver" "$(grep -q 'SYNC TESTS: pass=.*fail=0' "$LOG" && echo ok || echo FAIL)"

echo "=== 2. fetch lib (a3_config_fetch.sh) via local http mock ===" | tee -a "$LOG"
git init -q --bare "$WORK/bare.git"
$PY -c "
import sys
sys.path.insert(0, '$SCRIPTS')
import ci_config_sync
rc = ci_config_sync.sync_publish('5,6', token='', remote_url='file://$WORK/bare.git',
                                 branch='ci-config', file='a3-devices.json')
sys.exit(rc)" >"$WORK/seed.log" 2>&1
check "seed publish via library" "$(git --git-dir="$WORK/bare.git" show-ref --verify --quiet refs/heads/ci-config && echo ok || echo FAIL)"
MOCK="$WORK/mock"; mkdir -p "$MOCK"
cat > "$WORK/mock_server.py" <<'MOCKPY'
import json, os, subprocess, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

mock, bare, portfile = sys.argv[1], sys.argv[2], sys.argv[3]
sha = subprocess.run(["git", "--git-dir", bare, "rev-parse", "ci-config"],
                     capture_output=True, text=True).stdout.strip()
os.makedirs(os.path.join(mock, sha), exist_ok=True)
src = subprocess.run(["git", "--git-dir", bare, "show", "ci-config:a3-devices.json"],
                     capture_output=True, text=True).stdout
open(os.path.join(mock, sha, "a3-devices.json"), "w").write(src)
open(os.path.join(mock, "sha.txt"), "w").write(sha)

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        with open(os.path.join(mock, "req.log"), "a") as fh:
            fh.write(self.path + "\n")
        if self.path.endswith("/git/ref/heads/ci-config"):
            body = json.dumps({"ref": "refs/heads/ci-config",
                               "object": {"sha": open(os.path.join(mock, "sha.txt")).read()}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
            return
        rel = self.path.lstrip("/").split("/", 2)[-1]
        if os.path.isfile(os.path.join(mock, os.path.dirname(rel), "__500")):
            self.send_response(500)
            self.end_headers()
            return
        f = os.path.join(mock, rel)
        if os.path.isfile(f):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(open(f, "rb").read())
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *a):
        pass

srv = HTTPServer(("127.0.0.1", 0), H)
open(portfile, "w").write(str(srv.server_address[1]))
srv.serve_forever()
MOCKPY
"$PY" "$WORK/mock_server.py" "$MOCK" "$WORK/bare.git" "$WORK/port_mock" &
MOCK_PID=$!
if ! wait_http "$WORK/port_mock" "/repos/tile-ai/tilelang-ascend/git/ref/heads/ci-config"; then
  echo "FATAL: mock server failed to start"; exit 1
fi
PORT_MOCK="$(cat "$WORK/port_mock")"

lib_run() {
  bash -c ". '$SCRIPTS/a3_config_fetch.sh'; a3_config_fetch_main 'tile-ai/tilelang-ascend' 'ci-config' 'a3-devices.json' 'http://127.0.0.1:$PORT_MOCK' 'http://127.0.0.1:$PORT_MOCK' 65536"
}

export GITHUB_OUTPUT="$WORK/github_output"
lib_run >"$WORK/fetch.log" 2>&1
check "fetch success + device list log" "$(grep -q 'device list: 5,6' "$WORK/fetch.log" && echo ok || echo FAIL)"
check "fetch writes GITHUB_OUTPUT devices" "$(grep -q '^devices=5,6$' "$WORK/github_output" && echo ok || echo FAIL)"
SHA_CUR="$(cat "$MOCK/sha.txt")"
check "raw fetch pinned to resolved SHA" "$(grep -q "/$SHA_CUR/a3-devices.json" "$MOCK/req.log" && echo ok || echo FAIL)"
rm -f "$WORK/github_output"
A3_CI_DEVICE_LIST="9,9,9" CONFIG_OWNER_REPO="evil/evil" CONFIG_BRANCH="evilbr" \
  CONFIG_FILE="evil.json" CONFIG_API_BASE="http://evil.local" CONFIG_RAW_BASE="http://evil.local" \
  lib_run >"$WORK/fetch_pr.log" 2>&1
check "legacy env vars ignored (test entry)" "$(awk -F= '/^devices=/{print $2}' "$WORK/github_output" | grep -q '^5,6$' && echo ok || echo FAIL)"

rm -rf "$MOCK/$SHA_CUR"
set +e
lib_run >"$WORK/fetch_miss.log" 2>&1; rc_miss=$?
set -e
check "missing file fails" "$([ "$rc_miss" != 0 ] && echo ok || echo FAIL)"
check "missing file error message" "$(grep -q 'missing or unreachable' "$WORK/fetch_miss.log" && echo ok || echo FAIL)"

mkdir -p "$MOCK/$SHA_CUR"
touch "$MOCK/$SHA_CUR/__500"
set +e
lib_run >"$WORK/fetch_500.log" 2>&1; rc500=$?
set -e
check "HTTP 500 on raw file fails" "$([ "$rc500" != 0 ] && echo ok || echo FAIL)"
check "HTTP 500 error message" "$(grep -q 'missing or unreachable' "$WORK/fetch_500.log" && echo ok || echo FAIL)"
rm -f "$MOCK/$SHA_CUR/__500"

$PY -c "import sys; sys.stdout.write('x'*70000)" > "$MOCK/$SHA_CUR/a3-devices.json"
set +e
lib_run >"$WORK/fetch_big.log" 2>&1; rc_big=$?
set -e
check "oversized file fails" "$([ "$rc_big" != 0 ] && grep -q 'size limit' "$WORK/fetch_big.log" && echo ok || echo FAIL)"

echo '{"schema_version":99,"a3_devices":[5,6],"updated_at":"2026-01-01T00:00:00+00:00"}' > "$MOCK/$SHA_CUR/a3-devices.json"
rm -f "$WORK/github_output"
set +e
lib_run >"$WORK/fetch_schema99.log" 2>&1; rc_s99=$?
set -e
check "lib rejects schema_version 99" "$([ "$rc_s99" != 0 ] && grep -q 'failed validation' "$WORK/fetch_schema99.log" && echo ok || echo FAIL)"
check "lib writes no devices on schema 99" "$([ ! -s "$WORK/github_output" ] || ! grep -q '^devices=' "$WORK/github_output" && echo ok || echo FAIL)"
git --git-dir="$WORK/bare.git" show ci-config:a3-devices.json > "$MOCK/$SHA_CUR/a3-devices.json"

set +e
timeout 70 bash -c ". '$SCRIPTS/a3_config_fetch.sh'; a3_config_fetch_main 'tile-ai/tilelang-ascend' 'ci-config' 'a3-devices.json' 'http://127.0.0.1:$PORT_MOCK' 'http://10.255.255.1:9' 65536" \
  >"$WORK/fetch_unreach.log" 2>&1; rc_unreach=$?
set -e
check "unreachable raw source fails" "$([ "$rc_unreach" != 0 ] && echo ok || echo FAIL)"

echo "=== 3. production fetch entry: fixed source + strict schema ===" | tee -a "$LOG"
export REAL_CURL="$(command -v curl)"
mkdir -p "$WORK/bin"
cat > "$WORK/bin/curl" <<'FAKECURL'
#!/usr/bin/env bash
url="${@: -1}"
echo "$url" >> "${CURL_LOG}"
if [[ " $* " == *" Authorization: Bearer "* ]]; then
  echo "auth $url" >> "${AUTH_LOG}"
fi
case "$url" in
  *api.github.com*)
    exec "$REAL_CURL" -fsSL "http://127.0.0.1:${FIXED_PORT}/api-fixed" ;;
  *raw.githubusercontent.com*)
    exec "$REAL_CURL" -fsSL "http://127.0.0.1:${FIXED_PORT}/raw-fixed" ;;
  *)
    echo "refused: $url" >&2
    exit 1 ;;
esac
FAKECURL
chmod +x "$WORK/bin/curl"
cat > "$WORK/mock_fixed.py" <<'MOCKFIXED'
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

sha, payload_path, portfile = sys.argv[1], sys.argv[2], sys.argv[3]
payload = open(payload_path, "rb").read()

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api-fixed":
            body = json.dumps({"ref": "refs/heads/ci-config", "object": {"sha": sha}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/raw-fixed":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *a):
        pass

srv = HTTPServer(("127.0.0.1", 0), H)
open(portfile, "w").write(str(srv.server_address[1]))
srv.serve_forever()
MOCKFIXED

export CURL_LOG="$WORK/curl_urls.log" AUTH_LOG="$WORK/curl_auth.log"
rm -f "$CURL_LOG" "$AUTH_LOG" "$WORK/github_output"
"$PY" "$WORK/mock_fixed.py" "$SHA_CUR" "$MOCK/$SHA_CUR/a3-devices.json" "$WORK/port_fix1" &
MOCK_PID2=$!
if ! wait_http "$WORK/port_fix1" "/api-fixed"; then echo "FATAL: fixed mock failed"; exit 1; fi
FIXED_PORT="$(cat "$WORK/port_fix1")"
export FIXED_PORT
set +e
PATH="$WORK/bin:$PATH" GITHUB_TOKEN=test-token \
  CONFIG_OWNER_REPO="evil/evil" CONFIG_BRANCH="evilbr" CONFIG_FILE="evil.json" \
  CONFIG_API_BASE="http://evil.local" CONFIG_RAW_BASE="http://evil.local" \
  A3_CI_DEVICE_LIST="1,1,1" \
  GITHUB_OUTPUT="$WORK/github_output" \
  bash "$SCRIPTS/fetch_a3_devices.sh" >"$WORK/fetch_entry.log" 2>&1; rc_entry=$?
set -e
check "production entry exits 0 despite hostile env" "$([ "$rc_entry" = 0 ] && echo ok || echo FAIL)"
check "production entry outputs published devices" "$(grep -q '^devices=5,6$' "$WORK/github_output" && echo ok || echo FAIL)"
check "every request hit the official hosts" "$(awk '{print}' "$CURL_LOG" | grep -Ev '^https://(api\.github\.com|raw\.githubusercontent\.com)/' | grep -q . && echo FAIL || echo ok)"
check "no request to redirected host" "$(grep -vqi 'evil' "$CURL_LOG" && echo ok || echo FAIL)"
check "token only sent to API host" "$(grep -q . "$AUTH_LOG" && [ "$(grep -c '^auth' "$AUTH_LOG")" = "$(grep -c 'api.github.com' "$AUTH_LOG")" ] && echo ok || echo FAIL)"

stop_child "$MOCK_PID2"; MOCK_PID2=""
echo '{"schema_version":99,"a3_devices":[5,6],"updated_at":"2026-01-01T00:00:00+00:00"}' > "$WORK/payload99.json"
"$PY" "$WORK/mock_fixed.py" "$SHA_CUR" "$WORK/payload99.json" "$WORK/port_fix2" &
MOCK_PID2=$!
if ! wait_http "$WORK/port_fix2" "/api-fixed"; then echo "FATAL: fixed mock 2 failed"; exit 1; fi
FIXED_PORT="$(cat "$WORK/port_fix2")"; export FIXED_PORT
rm -f "$WORK/github_output"
set +e
PATH="$WORK/bin:$PATH" GITHUB_TOKEN=test-token \
  GITHUB_OUTPUT="$WORK/github_output" \
  bash "$SCRIPTS/fetch_a3_devices.sh" >"$WORK/fetch_entry99.log" 2>&1; rc_entry99=$?
set -e
check "production entry rejects schema 99 (nonzero)" "$([ "$rc_entry99" != 0 ] && echo ok || echo FAIL)"
check "production entry writes no devices on schema 99" "$([ ! -s "$WORK/github_output" ] || ! grep -q '^devices=' "$WORK/github_output" && echo ok || echo FAIL)"
check "production entry error names validation" "$(grep -q 'failed validation' "$WORK/fetch_entry99.log" && echo ok || echo FAIL)"
stop_child "$MOCK_PID2"; MOCK_PID2=""
stop_child "$MOCK_PID"; MOCK_PID=""

echo "=== 4. ci_cd.yml checks ===" | tee -a "$LOG"
$PY "$VERIFY_DIR/check_fetch_block.py" && rc_syn=0 || rc_syn=1
check "fetch step inner shell syntax + no trigger gate" "$([ "$rc_syn" = 0 ] && echo ok || echo FAIL)"
$PY "$VERIFY_DIR/check_build_block.py" && rc_bld=0 || rc_bld=1
check "build step outer shell + docker argv" "$([ "$rc_bld" = 0 ] && echo ok || echo FAIL)"
grep -q 'steps.a3-config.outputs.devices' "$ROOT/.github/workflows/ci_cd.yml" && check "snapshot wired into device list" ok || check "snapshot wired into device list" FAIL
if grep -q 'A3_CI_DEVICE_LIST:-' "$ROOT/.github/workflows/ci_cd.yml"; then check "no local override fallback" FAIL; else check "no local override fallback" ok; fi
if grep -q 'vars.A3_CI_DEVICE_LIST' "$ROOT/.github/workflows/ci_cd.yml"; then check "no vars injection in ci_cd" FAIL; else check "no vars injection in ci_cd" ok; fi
grep -q 'bash .github/scripts/fetch_a3_devices.sh' "$ROOT/.github/workflows/ci_cd.yml" && check "fetch script wired" ok || check "fetch script wired" FAIL
grep -q 'not an A3 runner' "$ROOT/.github/workflows/ci_cd.yml" && check "non-A3 no-request path present" ok || check "non-A3 no-request path present" FAIL
if grep -q 'pull_request_target' "$ROOT/.github/workflows/ci_cd.yml"; then check "no PR code execution via pull_request_target" FAIL; else check "no PR code execution via pull_request_target" ok; fi
if grep -nE 'fuser[[:space:]]+-[k]|pkil[l]' "$VERIFY_DIR/run_local_verification.sh"; then
  check "no process-killing calls in verify suite" FAIL
else
  check "no process-killing calls in verify suite" ok
fi

echo "=== 5. legacy-port stub services survived the whole suite ===" | tee -a "$LOG"
sleep 0.5
check "unrelated service on legacy port 38129 alive" "$(curl -fsSL -o /dev/null -w '%{http_code}' http://127.0.0.1:38129/ 2>/dev/null | grep -q '^200$' && echo ok || echo FAIL)"
check "unrelated service on legacy port 38130 alive" "$(curl -fsSL -o /dev/null -w '%{http_code}' http://127.0.0.1:38130/ 2>/dev/null | grep -q '^200$' && echo ok || echo FAIL)"

echo "" | tee -a "$LOG"
echo "RESULT: pass=$pass fail=$fail" | tee -a "$LOG"
[ "$fail" -eq 0 ]
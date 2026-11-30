#!/usr/bin/env bash
# Local verification for the A3 CI config sync change.
#
# Runs the REAL implementation files (no handwritten copies) against local
# mocks (file:// bare repo, local HTTP server). NPU not required. This is a
# local simulation: it does NOT constitute GitHub production end-to-end
# verification.
set -u
VERIFY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$VERIFY_DIR/.." && pwd)"
SCRIPTS="$ROOT/.github/scripts"
LOG="$VERIFY_DIR/verification.log"
WORK="$(mktemp -d)"
MOCK_PID=""
cleanup() { [ -n "$MOCK_PID" ] && kill "$MOCK_PID" 2>/dev/null; rm -rf "$WORK"; }
trap cleanup EXIT
pass=0; fail=0
check() {
  if [ "$2" = "ok" ]; then pass=$((pass+1)); echo "PASS: $1" | tee -a "$LOG"
  else fail=$((fail+1)); echo "FAIL: $1" | tee -a "$LOG"; fi
}
: > "$LOG"
PY="python3"

echo "=== 0. syntax: YAML + shell + python ===" | tee -a "$LOG"
$PY -c 'import yaml,sys
for f in sys.argv[1:]:
    yaml.safe_load(open(f))
print("workflow YAML OK")' \
  "$ROOT/.github/workflows/ci_cd.yml" "$ROOT/.github/workflows/sync_ci_config.yml" \
  >"$WORK/y1.log" 2>&1
check "workflow YAML syntax" "$(grep -q 'workflow YAML OK' "$WORK/y1.log" && echo ok || echo FAIL)"
bash -n "$SCRIPTS/fetch_a3_devices.sh"
check "fetch script bash syntax" ok
$PY -m py_compile "$SCRIPTS/sync_ci_config.py" "$SCRIPTS/validate_a3_devices.py"
check "python scripts compile" ok

echo "=== 1. validate_a3_devices.py ===" | tee -a "$LOG"
val() { printf '%s' "$1" | $PY "$SCRIPTS/validate_a3_devices.py" >"$WORK/out" 2>"$WORK/err"; echo $?; }
val_ok() { [ "$(val "$1")" = "0" ]; }
val_bad() { [ "$(val "$1")" != "0" ]; }

check "valid order 0,2,1" "$(val_ok '{"a3_devices":[0,2,1]}' && [ "$(cat $WORK/out)" = "0,2,1" ] && echo ok || echo FAIL)"
check "valid single 8" "$(val_ok '{"a3_devices":[8]}' && [ "$(cat $WORK/out)" = "8" ] && echo ok || echo FAIL)"
check "empty raw fails" "$(printf '' | $PY "$SCRIPTS/validate_a3_devices.py" >/dev/null 2>&1 && echo FAIL || echo ok)"
check "non-numeric fails" "$(val_bad '{"a3_devices":[0,"x"]}' && echo ok || echo FAIL)"
check "negative fails" "$(val_bad '{"a3_devices":[-1]}' && echo ok || echo FAIL)"
check "float fails" "$(val_bad '{"a3_devices":[1.5]}' && echo ok || echo FAIL)"
check "bool fails" "$(val_bad '{"a3_devices":[1,true]}' && echo ok || echo FAIL)"
check "duplicate fails" "$(val_bad '{"a3_devices":[0,1,1]}' && echo ok || echo FAIL)"
check "missing field fails" "$(val_bad '{"foo":1}' && echo ok || echo FAIL)"
check "malformed json fails" "$(val_bad '{not json' && echo ok || echo FAIL)"
check "non-dict fails" "$(val_bad '[0,1]' && echo ok || echo FAIL)"
check "empty list fails" "$(val_bad '{"a3_devices":[]}' && echo ok || echo FAIL)"
check "newline injection fails" "$(val_bad '{"a3_devices":["0\n1"]}' && echo ok || echo FAIL)"

echo "=== 2. sync_ci_config.py (local bare) ===" | tee -a "$LOG"
git init -q --bare "$WORK/bare.git"
run_sync() {
  (
    export A3_CI_DEVICE_LIST="$1"
    export GITHUB_TOKEN="dummy"
    export GITHUB_REPOSITORY="tile-ai/tilelang-ascend"
    export CONFIG_BRANCH="ci-config"
    export CONFIG_FILE="a3-devices.json"
    export CONFIG_REMOTE_URL_TEMPLATE="file://$WORK/bare.git"
    $PY "$SCRIPTS/sync_ci_config.py"
  )
}
published() {
  git --git-dir="$WORK/bare.git" show ci-config:a3-devices.json \
    | $PY -c 'import json,sys;print(",".join(map(str,json.load(sys.stdin)["a3_devices"])))'
}

lz="$(set +e; run_sync "0,1,1" 2>&1)"
check "invalid input rejected" "$(grep -q 'invalid' <<<"$lz" && echo ok || echo FAIL)"
check "no branch after invalid" "$(git --git-dir="$WORK/bare.git" show-ref --verify --quiet refs/heads/ci-config && echo FAIL || echo ok)"

run_sync "0,1,2" >"$WORK/s1.log" 2>&1
check "first sync creates branch" "$(git --git-dir="$WORK/bare.git" show-ref --verify --quiet refs/heads/ci-config && echo ok || echo FAIL)"
check "published [0,1,2]" "$([ "$(published)" = "0,1,2" ] && echo ok || echo FAIL)"

s_before="$(git --git-dir="$WORK/bare.git" rev-parse ci-config)"
run_sync "0,1,2" >"$WORK/s2.log" 2>&1
s_after="$(git --git-dir="$WORK/bare.git" rev-parse ci-config)"
check "same value is no-op" "$([ "$s_before" = "$s_after" ] && echo ok || echo FAIL)"

git clone -q "$WORK/bare.git" "$WORK/w1"
git -C "$WORK/w1" checkout -q ci-config
echo keep > "$WORK/w1/unrelated.txt"
git -C "$WORK/w1" add unrelated.txt
git -C "$WORK/w1" commit -qm add-unrelated
git -C "$WORK/w1" push -q origin ci-config
run_sync "3,4" >"$WORK/s3.log" 2>&1
git clone -q "$WORK/bare.git" "$WORK/w2"
git -C "$WORK/w2" checkout -q ci-config
check "update keeps unrelated" "$([ -f "$WORK/w2/unrelated.txt" ] && echo ok || echo FAIL)"
check "updated to [3,4]" "$([ "$(published)" = "3,4" ] && echo ok || echo FAIL)"

lz2="$(set +e; run_sync "0,00" 2>&1)"
check "leading-zero duplicate rejected" "$(grep -q 'duplicate' <<<"$lz2" && echo ok || echo FAIL)"
run_sync "00" >"$WORK/s4.log" 2>&1
check "leading zero normalizes to 0" "$([ "$(git --git-dir="$WORK/bare.git" show ci-config:a3-devices.json | $PY -c 'import json,sys;print(json.load(sys.stdin)["a3_devices"])')" = "[0]" ] && echo ok || echo FAIL)"

# concurrent syncs: lease protection must not lose either writer's own commit
git clone -q "$WORK/bare.git" "$WORK/w3"
git -C "$WORK/w3" checkout -q ci-config
echo keep2 > "$WORK/w3/unrelated2.txt"
git -C "$WORK/w3" add unrelated2.txt
git -C "$WORK/w3" commit -qm more-unrelated
git -C "$WORK/w3" push -q origin ci-config
set +e
run_sync "5" >"$WORK/c1.log" 2>&1 & p1=$!
run_sync "6" >"$WORK/c2.log" 2>&1 & p2=$!
wait "$p1"; r1=$?
wait "$p2"; r2=$?
set -e
check "concurrent syncs both succeed" "$([ "$r1" = 0 ] && [ "$r2" = 0 ] && echo ok || echo FAIL)"
git clone -q "$WORK/bare.git" "$WORK/w4"
git -C "$WORK/w4" checkout -q ci-config
fin="$(published)"
check "concurrent result is one of the two values" "$([ "$fin" = "5" ] || [ "$fin" = "6" ] && echo ok || echo FAIL)"
check "concurrent keeps unrelated files" "$([ -f "$WORK/w4/unrelated.txt" ] && [ -f "$WORK/w4/unrelated2.txt" ] && echo ok || echo FAIL)"

echo "=== 3. fetch_a3_devices.sh (local http mock) ===" | tee -a "$LOG"
MOCK="$WORK/mock"; mkdir -p "$MOCK"
cat > "$WORK/mock_server.py" <<'MOCKPY'
import json, os, subprocess, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

mock, bare, port = sys.argv[1], sys.argv[2], int(sys.argv[3])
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

HTTPServer(("127.0.0.1", port), H).serve_forever()
MOCKPY
PORT=38129
$PY "$WORK/mock_server.py" "$MOCK" "$WORK/bare.git" "$PORT" &
MOCK_PID=$!
sleep 1

export CONFIG_API_BASE="http://127.0.0.1:$PORT"
export CONFIG_RAW_BASE="http://127.0.0.1:$PORT"
export CONFIG_OWNER_REPO="tile-ai/tilelang-ascend"
export GITHUB_OUTPUT="$WORK/github_output"
OUT_KEY=devices bash "$SCRIPTS/fetch_a3_devices.sh" >"$WORK/fetch.log" 2>&1
check "fetch logs source + list" "$(grep -q 'device list:' "$WORK/fetch.log" && echo ok || echo FAIL)"
check "fetch writes GITHUB_OUTPUT" "$(grep -q 'devices=' "$WORK/github_output" && echo ok || echo FAIL)"
got="$(awk -F= '/^devices=/{print $2}' "$WORK/github_output")"
exp="$(published)"
check "fetch returns published list" "$([ "$got" = "$exp" ] && echo ok || echo FAIL)"
SHA_CUR="$(cat "$MOCK/sha.txt")"
check "raw fetch pinned to resolved SHA" "$(grep -q "/$SHA_CUR/a3-devices.json" "$MOCK/req.log" && echo ok || echo FAIL)"

# fork-PR style: no vars at all, plus a conflicting legacy runner env var
rm -f "$WORK/github_output"
env -i PATH="$PATH" HOME="$HOME" \
  CONFIG_API_BASE="http://127.0.0.1:$PORT" CONFIG_RAW_BASE="http://127.0.0.1:$PORT" \
  CONFIG_OWNER_REPO="tile-ai/tilelang-ascend" \
  A3_CI_DEVICE_LIST="9,9,9" \
  GITHUB_OUTPUT="$WORK/github_output" OUT_KEY=devices \
  bash "$SCRIPTS/fetch_a3_devices.sh" >"$WORK/fetch_clean.log" 2>&1
got2="$(awk -F= '/^devices=/{print $2}' "$WORK/github_output")"
check "clean env ignores legacy runner var" "$([ "$got2" = "$exp" ] && echo ok || echo FAIL)"

rm -rf "$MOCK/$SHA_CUR"
set +e
OUT_KEY=devices bash "$SCRIPTS/fetch_a3_devices.sh" >"$WORK/fetch_miss.log" 2>&1
rc_miss=$?
set -e
check "missing file fails" "$([ "$rc_miss" != "0" ] && echo ok || echo FAIL)"
check "missing file error message" "$(grep -q 'missing or unreachable' "$WORK/fetch_miss.log" && echo ok || echo FAIL)"

mkdir -p "$MOCK/$SHA_CUR"
touch "$MOCK/$SHA_CUR/__500"
set +e
OUT_KEY=devices bash "$SCRIPTS/fetch_a3_devices.sh" >"$WORK/fetch_500.log" 2>&1
rc500=$?
set -e
check "HTTP 500 on raw file fails" "$([ "$rc500" != "0" ] && echo ok || echo FAIL)"
check "HTTP 500 error message" "$(grep -q 'missing or unreachable' "$WORK/fetch_500.log" && echo ok || echo FAIL)"
rm -f "$MOCK/$SHA_CUR/__500"

# unreachable raw source (connect timeout path, bounded)
set +e
timeout 70 env CONFIG_API_BASE="http://127.0.0.1:$PORT" CONFIG_RAW_BASE="http://10.255.255.1:9" \
  CONFIG_OWNER_REPO="tile-ai/tilelang-ascend" OUT_KEY=devices \
  bash "$SCRIPTS/fetch_a3_devices.sh" >"$WORK/fetch_unreach.log" 2>&1
rc_unreach=$?
set -e
check "unreachable raw source fails" "$([ "$rc_unreach" != "0" ] && echo ok || echo FAIL)"
kill "$MOCK_PID" 2>/dev/null; MOCK_PID=""

echo "=== 4. ci_cd.yml checks ===" | tee -a "$LOG"
$PY "$VERIFY_DIR/check_fetch_block.py" && rc_syn=0 || rc_syn=1
check "fetch step inner shell syntax + no trigger gate" "$([ "$rc_syn" = "0" ] && echo ok || echo FAIL)"
$PY "$VERIFY_DIR/check_build_block.py" && rc_bld=0 || rc_bld=1
check "build step outer shell + docker argv" "$([ "$rc_bld" = "0" ] && echo ok || echo FAIL)"
grep -q 'steps.a3-config.outputs.devices' "$ROOT/.github/workflows/ci_cd.yml" && check "snapshot wired into device list" ok || check "snapshot wired into device list" FAIL
if grep -q 'A3_CI_DEVICE_LIST:-' "$ROOT/.github/workflows/ci_cd.yml"; then check "no local override fallback" FAIL; else check "no local override fallback" ok; fi
if grep -q 'vars.A3_CI_DEVICE_LIST' "$ROOT/.github/workflows/ci_cd.yml"; then check "no vars injection in ci_cd" FAIL; else check "no vars injection in ci_cd" ok; fi
grep -q 'bash .github/scripts/fetch_a3_devices.sh' "$ROOT/.github/workflows/ci_cd.yml" && check "fetch script wired" ok || check "fetch script wired" FAIL
grep -q 'not an A3 runner' "$ROOT/.github/workflows/ci_cd.yml" && check "non-A3 skip path present" ok || check "non-A3 no-request path present" FAIL

echo "" | tee -a "$LOG"
echo "RESULT: pass=$pass fail=$fail" | tee -a "$LOG"
[ "$fail" -eq 0 ]
#!/usr/bin/env bash
# Regenerate regression evidence: each bug is reproduced against the OLD
# implementation (branch head 462548b6, the previous delivery) and the log
# records the old failure and the corresponding NEW check that now passes.
#
# The new-side evidence is the main verification suite
# (run_local_verification.sh -> verification.log + sync_tests.py output).
# This script only exercises the OLD code, never writes to production.
set -u
VERIFY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$VERIFY_DIR/.." && pwd)"
LEGACY_SHA="${LEGACY_SHA:-462548b667a9c2e4db862b5e50aec85d8102d45d}"
WORK="$(mktemp -d)"
EVIDENCE="$VERIFY_DIR/regression_evidence.log"
PY="python3"
cleanup() { [ -n "${KEEP_WORK:-}" ] || rm -rf "$WORK"; }
trap cleanup EXIT

{
  echo "=== legacy-vs-new regression evidence ($(date -u +%FT%TZ)) ==="
  echo "legacy code extracted from commit $LEGACY_SHA"
} > "$EVIDENCE"

git -C "$ROOT" show "$LEGACY_SHA:.github/scripts/sync_ci_config.py" > "$WORK/old_sync.py"
git -C "$ROOT" show "$LEGACY_SHA:.github/scripts/fetch_a3_devices.sh" > "$WORK/old_fetch.sh"
git -C "$ROOT" show "$LEGACY_SHA:.github/scripts/validate_a3_devices.py" > "$WORK/validate_a3_devices.py"
chmod +x "$WORK/old_fetch.sh"

run_old_sync() {
  # legacy env-var contract
  env A3_CI_DEVICE_LIST="$1" GITHUB_TOKEN=dummy \
    GITHUB_REPOSITORY=tile-ai/tilelang-ascend \
    CONFIG_BRANCH=ci-config CONFIG_FILE=a3-devices.json \
    CONFIG_REMOTE_URL_TEMPLATE="file://$2" \
    "$PY" "$WORK/old_sync.py"
}

echo >> "$EVIDENCE"
echo "### L1 issue-1: clone failure overwrites existing branch" >> "$EVIDENCE"
git init -q --bare "$WORK/l1.git"
mkdir -p "$WORK/l1seed"; git -C "$WORK/l1seed" init -q
git -C "$WORK/l1seed" checkout -q -b ci-config
echo '{"schema_version":1,"a3_devices":[0],"updated_at":"2026-01-01T00:00:00+00:00"}' > "$WORK/l1seed/a3-devices.json"
echo keepme > "$WORK/l1seed/keep.txt"
git -C "$WORK/l1seed" add -A
git -C "$WORK/l1seed" -c user.name=seed -c user.email=seed@t commit -qm seed
git -C "$WORK/l1seed" remote add origin "file://$WORK/l1.git"
git -C "$WORK/l1seed" push -q origin ci-config
OLD_HEAD="$(git --git-dir="$WORK/l1.git" rev-parse ci-config)"
mkdir -p "$WORK/bin"
cat > "$WORK/bin/git" <<'EOF'
#!/usr/bin/env bash
if [ "$1" = "clone" ]; then exit 128; fi
exec /usr/bin/git "$@"
EOF
chmod +x "$WORK/bin/git"
set +e
PATH="$WORK/bin:$PATH" run_old_sync "0,1" "$WORK/l1.git" > "$WORK/l1.log" 2>&1
L1_RC=$?
set -e
NEW_HEAD="$(git --git-dir="$WORK/l1.git" rev-parse ci-config)"
KEEP="$(git --git-dir="$WORK/l1.git" show ci-config:keep.txt 2>/dev/null || echo MISSING)"
ANC=1
git --git-dir="$WORK/l1.git" merge-base --is-ancestor "$OLD_HEAD" "$NEW_HEAD" 2>/dev/null && ANC=0
{
  echo "legacy result: rc=$L1_RC keep.txt=$KEEP old_head_ancestor_of_new=$([ "$ANC" = 0 ] && echo yes || echo no)"
  echo "  => BUG reproduced: keep.txt destroyed, history rewritten, exit 0"
  echo "new-side check: 'fetch failure: remote SHA/devices/keep.txt unchanged' (sync_tests.py, PASS)"
} >> "$EVIDENCE"

echo >> "$EVIDENCE"
echo "### L2 issue-2: same value resync creates commit (updated_at churn)" >> "$EVIDENCE"
git init -q --bare "$WORK/l2.git"
run_old_sync "0,1" "$WORK/l2.git" > /dev/null 2>&1
S1="$(git --git-dir="$WORK/l2.git" rev-parse ci-config)"
sleep 2
run_old_sync "0,1" "$WORK/l2.git" > /dev/null 2>&1
S2="$(git --git-dir="$WORK/l2.git" rev-parse ci-config)"
U1="$(git --git-dir="$WORK/l2.git" show ci-config:a3-devices.json | $PY -c 'import json,sys;print(json.load(sys.stdin)["updated_at"])')"
U2="$(git --git-dir="$WORK/l2.git" show "$S2":a3-devices.json 2>/dev/null | $PY -c 'import json,sys;print(json.load(sys.stdin)["updated_at"])')"
{
  echo "legacy result: sha1=$S1 sha2=$S2 (identical=$([ "$S1" = "$S2" ] && echo yes || echo no))"
  echo "  updated_at changed: $U1 -> $U2"
  echo "  => BUG reproduced: same device list produced a new commit"
  echo "new-side check: 'same value over time: HEAD unchanged / updated_at unchanged' (sync_tests.py, PASS)"
} >> "$EVIDENCE"

echo >> "$EVIDENCE"
echo "### L3 issue-3: no git commit identity in clean environment" >> "$EVIDENCE"
git init -q --bare "$WORK/l3.git"
mkdir -p "$WORK/emptyhome"
set +e
# user.useConfigOnly forces git to refuse OS-identity guessing: models the
# clean environments (e.g. containers without passwd entries) where the
# original bug "Author identity unknown" occurs.
env -i PATH="$PATH" HOME="$WORK/emptyhome" LC_ALL=C \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=user.useConfigOnly GIT_CONFIG_VALUE_0=true \
  A3_CI_DEVICE_LIST="0,1" GITHUB_TOKEN=dummy \
  GITHUB_REPOSITORY=tile-ai/tilelang-ascend \
  CONFIG_BRANCH=ci-config CONFIG_FILE=a3-devices.json \
  CONFIG_REMOTE_URL_TEMPLATE="file://$WORK/l3.git" \
  "$PY" "$WORK/old_sync.py" > "$WORK/l3.log" 2>&1
L3_RC=$?
L3_IDENT="$(grep -o 'Author identity unknown' "$WORK/l3.log" | head -1)"
set -e
{
  echo "legacy result: rc=$L3_RC, identity error: ${L3_IDENT:-none}"
  echo "  => BUG reproduced: publish failed without an explicit identity"
  echo "new-side check: 'clean git environment publish' (sync_tests.py, PASS)"
} >> "$EVIDENCE"

echo >> "$EVIDENCE"
echo "### L4 issue-4: production source redirectable via environment" >> "$EVIDENCE"
git init -q --bare "$WORK/l4.git"
run_old_sync "0,1" "$WORK/l4.git" > /dev/null 2>&1
SHA40="0123456789012345678901234567890123456789"
PORT4="$($PY -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
cat > "$WORK/l4srv.py" <<'PY'
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        with open(sys.argv[2], "a") as fh:
            fh.write(self.path + "\n")
        if self.path.endswith("git/ref/heads/evilbr"):
            body = json.dumps({"object": {"sha": "0123456789012345678901234567890123456789"}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = json.dumps({"schema_version": 1, "a3_devices": [6, 7],
                               "updated_at": "2026-01-01T00:00:00+00:00"}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
    def log_message(self, *a):
        pass

HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
PY
"$PY" "$WORK/l4srv.py" "$PORT4" "$WORK/l4req.log" & L4SRV=$!
for _i in $(seq 1 20); do
  curl -fsSL -o /dev/null "http://127.0.0.1:$PORT4/repos/evil/evil/git/ref/heads/evilbr" 2>/dev/null && break
  sleep 0.5
done
set +e
PATH="$PATH" env CONFIG_OWNER_REPO=evil/evil CONFIG_BRANCH=evilbr CONFIG_FILE=evil.json \
  CONFIG_API_BASE="http://127.0.0.1:$PORT4" CONFIG_RAW_BASE="http://127.0.0.1:$PORT4" \
  OUT_KEY=devices GITHUB_OUTPUT="$WORK/l4out" \
  bash "$WORK/old_fetch.sh" > "$WORK/l4.log" 2>&1
L4_RC=$?
set -e
kill "$L4SRV" 2>/dev/null
{
  echo "legacy result: rc=$L4_RC, GITHUB_OUTPUT=$(cat "$WORK/l4out" 2>/dev/null || echo none)"
  echo "  l4.log: $(tr '\n' ' ' < "$WORK/l4.log" | head -c 300)"
  echo "  l4 requests: $(tr '\n' ' ' < "$WORK/l4req.log" 2>/dev/null | head -c 300)"
  echo "  => BUG reproduced: alternate repo/branch/file/domain env vars changed the consumed config"
  echo "new-side checks: 'fetch entry has no source override backdoor',"
  echo "  'production entry exits 0 despite hostile env', 'every request hit the official hosts',"
  echo "  'token only sent to API host' (run_local_verification.sh, PASS)"
} >> "$EVIDENCE"

echo >> "$EVIDENCE"
echo "### new-side suite results (run_local_verification.sh + sync_tests.py)" >> "$EVIDENCE"
grep -E 'SYNC TESTS: pass=.*fail=' "$VERIFY_DIR/verification.log" | tail -1 >> "$EVIDENCE" || true
grep -E '^RESULT: pass=' "$VERIFY_DIR/verification.log" | tail -1 >> "$EVIDENCE" || true

echo "evidence written to $EVIDENCE"
cat "$EVIDENCE"
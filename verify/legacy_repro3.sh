#!/usr/bin/env bash
# Regenerate round-3 regression evidence against the PREVIOUS delivery
# (c6064f92...) and the current working tree:
# - publish E3/E4 via publish_round3_tests.py (sync library);
# - harness cleanup/reaping via cleanup_eof_tests.py against helpers
#   extracted from the OLD run_local_verification.sh (function-shell stub).
# Never writes to production; local only.
set -u
set -m
VERIFY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$VERIFY_DIR/.." && pwd)"
LEGACY_SHA="${LEGACY_SHA:-c6064f92f0e0815333a7f72d37e5b9f7b4949a62}"
PY="python3"
WORK="$(mktemp -d)"
EVIDENCE="$VERIFY_DIR/regression_evidence_round3.log"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

{
  echo "=== round-3 regression evidence ($(date -u +%FT%TZ)) ==="
  echo "legacy code extracted from commit $LEGACY_SHA"
} > "$EVIDENCE"

mkdir -p "$WORK/legacy"
git -C "$ROOT" show "$LEGACY_SHA:.github/scripts/ci_config_sync.py" > "$WORK/legacy/ci_config_sync.py"
git -C "$ROOT" show "$LEGACY_SHA:verify/run_local_verification.sh" > "$WORK/legacy/suite.sh"

# Rebuild the OLD helpers (function-shell stub, wait-based stop_child) so the
# cleanup driver runs against the legacy cleanup logic.
"$PY" - "$WORK/legacy/suite.sh" "$WORK/legacy/old_helpers.sh" <<'PYEOF'
import re
import sys

src = open(sys.argv[1]).read()

def grab(name):
    m = re.search(r"(?m)^%s\(\) \{.*?^\}" % re.escape(name), src, re.S)
    if not m:
        raise SystemExit("function %s not found" % name)
    return m.group(0)

out = grab("stop_child") + "\n" + grab("stub").replace("stub()", "start_stub()") + "\n"
open(sys.argv[2], "w").write(out)
print("legacy helpers extracted")
PYEOF

{
  echo
  echo "### E3/E4 publish against LEGACY ($LEGACY_SHA)"
} >> "$EVIDENCE"
"$PY" "$VERIFY_DIR/publish_round3_tests.py" "$WORK/legacy" >> "$EVIDENCE" 2>&1

{
  echo
  echo "### cleanup/reaping against LEGACY helpers (function-shell stub)"
} >> "$EVIDENCE"
# The legacy helpers leave the python child orphaned (the bug being
# reproduced). Run the driver in its own process group and reap the whole
# group afterwards so this repro never leaks services into later sections.
"$PY" "$VERIFY_DIR/cleanup_eof_tests.py" "$WORK/legacy/old_helpers.sh" >> "$EVIDENCE" 2>&1 &
DRV=$!
for _i in $(seq 1 180); do kill -0 "$DRV" 2>/dev/null || break; sleep 0.5; done
kill -TERM -- "-$DRV" 2>/dev/null || true
sleep 0.5
kill -KILL -- "-$DRV" 2>/dev/null || true

{
  echo
  echo "### E3/E4 publish against CURRENT working tree"
} >> "$EVIDENCE"
"$PY" "$VERIFY_DIR/publish_round3_tests.py" "$ROOT/.github/scripts" >> "$EVIDENCE" 2>&1

{
  echo
  echo "### cleanup/reaping against CURRENT helpers"
} >> "$EVIDENCE"
"$PY" "$VERIFY_DIR/cleanup_eof_tests.py" "$ROOT/verify/harness_helpers.sh" >> "$EVIDENCE" 2>&1

{
  echo
  echo "### new-side suite results (run_local_verification.sh + sync_tests.py)"
} >> "$EVIDENCE"
grep -E 'SYNC TESTS: pass=.*fail=' "$VERIFY_DIR/verification.log" | tail -1 >> "$EVIDENCE" || true
grep -E '^RESULT: pass=' "$VERIFY_DIR/verification.log" | tail -1 >> "$EVIDENCE" || true
grep -E 'CLEANUP TESTS: pass=.*fail=' "$VERIFY_DIR/verification.log" | tail -1 >> "$EVIDENCE" || true

echo "evidence written to $EVIDENCE"
cat "$EVIDENCE"
#!/usr/bin/env bash
# Regenerate round-2 regression evidence: the two newly found publish
# counter-examples are run against the PREVIOUS delivery
# (c1500138efce6edbb4e332bff1dd986fb9bb8ade) and against the current
# working tree. Never writes to production; local file:// remotes only.
set -u
VERIFY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$VERIFY_DIR/.." && pwd)"
LEGACY_SHA="${LEGACY_SHA:-c1500138efce6edbb4e332bff1dd986fb9bb8ade}"
PY="python3"
WORK="$(mktemp -d)"
EVIDENCE="$VERIFY_DIR/regression_evidence_round2.log"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

{
  echo "=== round-2 regression evidence ($(date -u +%FT%TZ)) ==="
  echo "legacy library extracted from commit $LEGACY_SHA"
} > "$EVIDENCE"

mkdir -p "$WORK/legacy"
git -C "$ROOT" show "$LEGACY_SHA:.github/scripts/ci_config_sync.py" > "$WORK/legacy/ci_config_sync.py"

{
  echo
  echo "### E1/E2 against LEGACY ($LEGACY_SHA)"
} >> "$EVIDENCE"
"$PY" "$VERIFY_DIR/publish_round2_tests.py" "$WORK/legacy" >> "$EVIDENCE" 2>&1

{
  echo
  echo "### E1/E2 against CURRENT working tree"
} >> "$EVIDENCE"
"$PY" "$VERIFY_DIR/publish_round2_tests.py" "$ROOT/.github/scripts" >> "$EVIDENCE" 2>&1

{
  echo
  echo "### new-side suite results (run_local_verification.sh + sync_tests.py)"
} >> "$EVIDENCE"
grep -E 'SYNC TESTS: pass=.*fail=' "$VERIFY_DIR/verification.log" | tail -1 >> "$EVIDENCE" || true
grep -E '^RESULT: pass=' "$VERIFY_DIR/verification.log" | tail -1 >> "$EVIDENCE" || true

echo "evidence written to $EVIDENCE"
cat "$EVIDENCE"
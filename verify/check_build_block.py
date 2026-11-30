"""Verify the 'Build and Test in Local Container' step of ci_cd.yml.

- extracts the step's run block, substitutes ${{ }} expressions with a
  placeholder and bash -n's it (outer shell syntax);
- asserts the device list reaches the docker argv from the config snapshot
  and that no runner-local override / single-device fallback remains.
"""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
yml = open(os.path.join(ROOT, ".github", "workflows", "ci_cd.yml")).read()

m = re.search(r"- name: Build and Test in Local Container\n(?:[ \t].*\n)*?\s+run: \|\n", yml)
if m is None:
    print("build step not found", file=sys.stderr)
    sys.exit(1)

body_lines = []
for raw in yml[m.end():].splitlines(keepends=True):
    line = raw.rstrip("\n")
    if line == "":
        body_lines.append("")
        continue
    leading = len(line) - len(line.lstrip(" "))
    if leading >= 8:
        body_lines.append(line[8:])
    else:
        body_lines.append("")
        break
body = "\n".join(body_lines).rstrip() + "\n"
assert_body = body

shell_body = re.sub(r"\$\{\{.*?\}\}", "EXPR", body)
with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
    fh.write(shell_body)
    path = fh.name
proc = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
os.unlink(path)
if proc.returncode != 0:
    print("build step outer bash fail:", proc.stderr[:300], file=sys.stderr)
    sys.exit(1)

for needle, what in [
    ('A3_DEVICE_LIST="${{ steps.a3-config.outputs.devices }}"',
     "device list sourced from snapshot output"),
    ('-e A3_DEVICE_LIST="$A3_DEVICE_LIST"', "A3_DEVICE_LIST passed into docker argv"),
    ('-e A3_MULTICARD="$A3_MULTICARD"', "A3_MULTICARD passed into docker argv"),
]:
    if needle not in assert_body:
        print("missing:", what, file=sys.stderr)
        sys.exit(1)
for bad, what in [
    ("A3_CI_DEVICE_LIST_REPO", "stale vars injection"),
    ("A3_CI_DEVICE_LIST:-", "runner-local override fallback"),
    ("${A3_CI_DEVICE_LIST:-${A3_CI_DEVICE_LIST_REPO:-0}}", "old fallback chain"),
]:
    if bad in assert_body:
        print("forbidden construct present:", what, file=sys.stderr)
        sys.exit(1)
print("build step outer shell syntax OK; docker argv wired to snapshot")

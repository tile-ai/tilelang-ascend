"""Verify the 'Fetch A3 device config snapshot' step of ci_cd.yml.

- extracts the step's run block and bash -n's it;
- asserts the step is not gated on a specific trigger (manual, scheduled and
  PR must share this code path);
- asserts the network fetch is guarded to A3 runners only.
"""
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
yml = open(os.path.join(ROOT, ".github", "workflows", "ci_cd.yml")).read()

step = re.search(r"- name: Fetch A3 device config snapshot\n(?:[ \t].*\n)*?\s+run: \|\n", yml)
if step is None:
    print("fetch step not found", file=sys.stderr)
    sys.exit(1)

step_region = yml[step.start():]
nxt = re.search(r"\n      - name: ", step_region)
if nxt:
    step_region = step_region[:nxt.start()]
if re.search(r"\n\s+if:.*github\.event_name", step_region):
    print("fetch step gated on event trigger - must be shared by manual/scheduled/PR", file=sys.stderr)
    sys.exit(1)

body_lines = []
for raw in yml[step.end():].splitlines(keepends=True):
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

if '"${RUNNER_NAME:-}" == "ascend_cicd_a3"' not in body:
    print("fetch not guarded to A3 runners", file=sys.stderr)
    sys.exit(1)

with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
    fh.write(body)
    path = fh.name
proc = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
os.unlink(path)
if proc.returncode != 0:
    print("fetch step bash fail:", proc.stderr[:300], file=sys.stderr)
    sys.exit(1)
print("fetch step inner shell syntax OK (no trigger gate, A3-guarded)")

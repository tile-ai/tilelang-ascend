#!/usr/bin/env python3
"""Validate the published a3-devices.json payload on stdin.

Prints the normalized comma-separated device list on success; exits non-zero
with an error message otherwise.
"""
import json
import re
import sys


def main():
    payload = sys.stdin.read()
    try:
        doc = json.loads(payload)
    except json.JSONDecodeError as exc:
        print("::error::config file is not valid JSON: %s" % exc, file=sys.stderr)
        return 1
    if not isinstance(doc, dict) or "a3_devices" not in doc:
        print("::error::config file missing a3_devices field", file=sys.stderr)
        return 1
    raw = doc["a3_devices"]
    if not isinstance(raw, list) or not raw:
        print("::error::a3_devices must be a non-empty list", file=sys.stderr)
        return 1
    out = []
    seen = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            print("::error::a3_devices must be non-negative integers", file=sys.stderr)
            return 1
        if item in seen:
            print("::error::a3_devices contains duplicate %d" % item, file=sys.stderr)
            return 1
        seen.add(item)
        out.append(item)
    print(",".join(str(v) for v in out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

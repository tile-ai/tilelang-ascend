#!/usr/bin/env python3
"""Validate the published a3-devices.json payload on stdin.

Prints the normalized comma-separated device list on success; exits non-zero
with an error message otherwise. Schema rules:
- schema_version must be exactly the plain JSON integer 1 (bool is not
  accepted, even though Python treats it as an int subclass; missing,
  unknown, string and float versions are rejected);
- a3_devices must be a non-empty list of non-negative integers, without
  duplicates and in the published order.
"""
import json
import sys


def validate_doc(doc):
    """Return the normalized device list or raise ValueError with a reason."""
    if not isinstance(doc, dict) or "a3_devices" not in doc:
        raise ValueError("missing a3_devices field")
    if type(doc.get("schema_version")) is not int or doc.get("schema_version") != 1:
        raise ValueError("unsupported schema_version %r" % (doc.get("schema_version"),))
    raw = doc["a3_devices"]
    if not isinstance(raw, list) or not raw:
        raise ValueError("a3_devices must be a non-empty list")
    out = []
    seen = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError("a3_devices must be non-negative integers")
        if item in seen:
            raise ValueError("a3_devices contains duplicate %d" % item)
        seen.add(item)
        out.append(item)
    return out


def main():
    payload = sys.stdin.read()
    try:
        doc = json.loads(payload)
    except json.JSONDecodeError as exc:
        print("::error::config file is not valid JSON: %s" % exc, file=sys.stderr)
        return 1
    try:
        devices = validate_doc(doc)
    except ValueError as exc:
        print("::error::config file failed validation: %s" % exc, file=sys.stderr)
        return 1
    print(",".join(str(v) for v in devices))
    return 0


if __name__ == "__main__":
    sys.exit(main())
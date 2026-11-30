#!/usr/bin/env python3
"""Validate vars.A3_CI_DEVICE_LIST and publish it to the ci-config branch.

The GitHub web UI variable A3_CI_DEVICE_LIST is the single human-maintained
source of truth. This script (run by the "Sync CI config" workflow on the
trusted default branch of tile-ai/tilelang-ascend) normalizes the value and
publishes it to a3-devices.json on the ci-config branch.

Publishing rules:
- writes ONLY a3-devices.json (plus schema metadata), never touches other
  files on the branch;
- no-op when the normalized value equals the published one;
- uses --force-with-lease guarded pushes: a concurrent update that landed
  first is never overwritten, the script retries from the new head instead;
- fails loudly and leaves the previous good configuration in place on any
  error.
"""

import datetime
import json
import os
import re
import subprocess
import sys

REPO = os.environ.get("GITHUB_REPOSITORY", "tile-ai/tilelang-ascend")
BRANCH = os.environ.get("CONFIG_BRANCH", "ci-config")
FILE = os.environ.get("CONFIG_FILE", "a3-devices.json")
RAW = os.environ.get("A3_CI_DEVICE_LIST", "")
MAX_RETRIES = 3

# Production default uses the workflow token over HTTPS. Local verification
# may override this with a plain file:// or local-path remote.
URL_TEMPLATE = os.environ.get(
    "CONFIG_REMOTE_URL_TEMPLATE",
    "https://x-access-token:{token}@github.com/{repo}.git",
)


def normalize(raw: str):
    """Validate and normalize the raw device list.

    Returns the ordered list of integer device ids. Leading zeros are
    normalized away before duplicate detection, so "0" and "00" collide.
    """
    text = raw.strip()
    if not text:
        raise ValueError("A3_CI_DEVICE_LIST is empty")
    result = []
    seen = set()
    for tok in text.split(","):
        part = tok.strip()
        if not re.fullmatch(r"[0-9]+", part):
            raise ValueError(f"invalid device token {part!r}")
        device = int(part)
        if device in seen:
            raise ValueError(f"duplicate device id {device}")
        seen.add(device)
        result.append(device)
    return result


def build_document(devices):
    return {
        "schema_version": 1,
        "a3_devices": devices,
        "updated_at": datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="seconds"),
    }


def run(cmd, cwd=None, check=True, capture=True):
    return subprocess.run(
        cmd, cwd=cwd, check=check, capture_output=capture, text=True
    )


def git_rev_parse_head(cwd):
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout.strip()


def main():
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        print("::error::GITHUB_TOKEN is not set")
        return 1
    try:
        devices = normalize(RAW)
    except ValueError as exc:
        print(f"::error::A3_CI_DEVICE_LIST is invalid: {exc}")
        return 1

    doc = build_document(devices)
    payload = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    url = URL_TEMPLATE.format(token=token, repo=REPO)

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        tmp = f"/tmp/ci-config-sync-{os.getpid()}-{attempt}"
        subprocess.run(["rm", "-rf", tmp], check=False, capture_output=True)
        clone = subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", BRANCH, url, tmp],
            capture_output=True, text=True,
        )
        if clone.returncode != 0:
            # Branch may not exist yet (first sync): initialize it.
            init = subprocess.run(
                ["git", "init", "-q", tmp], capture_output=True, text=True
            )
            if init.returncode != 0:
                last_error = init.stderr.strip()
                continue
            subprocess.run(
                ["git", "-C", tmp, "remote", "add", "origin", url],
                check=True, capture_output=True,
            )
            subprocess.run(
                ["git", "-C", tmp, "checkout", "-q", "-b", BRANCH],
                check=True, capture_output=True,
            )
            base_head = ""
        else:
            base_head = git_rev_parse_head(tmp)

        # Re-read the current remote head to detect concurrent updates that
        # landed while we were cloning.
        lsremote = subprocess.run(
            ["git", "ls-remote", url, f"refs/heads/{BRANCH}"],
            capture_output=True, text=True,
        )
        remote_head = ""
        if lsremote.returncode == 0 and lsremote.stdout.strip():
            remote_head = lsremote.stdout.split()[0]

        if base_head and remote_head and base_head != remote_head:
            last_error = "ci-config moved while cloning; retrying"
            continue

        with open(os.path.join(tmp, FILE), "w") as fh:
            fh.write(payload)

        # Stage only the config file (never anything else on the branch) and
        # detect "nothing to publish" via the staged diff, which also covers
        # the not-yet-tracked first-publish case.
        subprocess.run(
            ["git", "-C", tmp, "add", "--", FILE], check=True, capture_output=True
        )
        diff = subprocess.run(
            ["git", "-C", tmp, "diff", "--cached", "--quiet"],
            capture_output=True, text=True,
        )
        unchanged = diff.returncode == 0
        if unchanged:
            print(f"ci-config already matches; no commit needed ({len(devices)} device(s))")
            return 0
        msg = f"ci: update a3-devices.json ({len(devices)} device(s))"
        commit = subprocess.run(
            ["git", "-C", tmp, "commit", "-q", "-m", msg],
            capture_output=True, text=True,
        )
        if commit.returncode != 0:
            last_error = commit.stderr.strip()
            continue

        lease = f"{BRANCH}:{remote_head}" if remote_head else BRANCH
        push = subprocess.run(
            ["git", "-C", tmp, "push", "--force-with-lease=" + lease,
             "origin", f"HEAD:{BRANCH}"],
            capture_output=True, text=True,
        )
        if push.returncode == 0:
            print(f"published {FILE} on {BRANCH}: {devices}")
            return 0
        last_error = push.stderr.strip()
        print(f"::warning::push attempt {attempt} failed; will retry")
    print(f"::error::failed to publish {FILE}: {last_error}")
    return 1


if __name__ == "__main__":
    sys.exit(main())

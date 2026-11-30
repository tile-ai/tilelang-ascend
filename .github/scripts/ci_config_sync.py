#!/usr/bin/env python3
"""Library implementing the ci-config branch publish logic.

Production entry point: sync_ci_config.py (hardcodes the production target).
Tests import this module and call sync_publish() directly with an explicit
remote_url and, if needed, an injected subprocess runner — that is the only
supported test boundary. There is NO environment variable that can redirect
the publish target of the production entry point.

Publish semantics:
- The remote state is decided by `git ls-remote --exit-code` ONLY:
  rc 0 = branch exists, rc 2 = branch provably absent, anything else is a
  transport/auth error. Only a provably absent branch may be initialized; a
  failed clone/fetch NEVER falls back to creating a new history.
- Updates are pushed with a plain fast-forward push. A rejected push is
  re-evaluated from the current remote head:
    * if the concurrent update only touched unrelated files, this config is
      re-applied on top of the new head;
    * if the published device config changed concurrently, a conflict is
      reported and nothing is overwritten.
- Same-value resyncs are semantic no-ops: equal normalized device list and
  schema_version mean the snapshot (head SHA and updated_at) stays untouched.
- Commits carry a fixed bot identity set locally in the temporary repository;
  no global git configuration or ambient identity is used.
- The token travels in an http extraHeader, never in URLs, and every printed
  error line is sanitized so tokens cannot leak into logs.
"""

import base64
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

BOT_NAME = "tilelang-ci-config-sync[bot]"
BOT_EMAIL = "tilelang-ci-config-sync[bot]@users.noreply.github.com"

_DEVICE_RE = re.compile(r"[0-9]+")


def normalize_devices(raw):
    """Validate and normalize the raw device list.

    Returns the ordered list of integer device ids. Leading zeros are
    normalized away before duplicate detection, so "0" and "00" collide,
    while "0,1" and "00,01" describe the same configuration.
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("A3_CI_DEVICE_LIST is empty")
    result = []
    seen = set()
    for tok in text.split(","):
        part = tok.strip()
        if not _DEVICE_RE.fullmatch(part):
            raise ValueError("invalid device token %r" % part)
        device = int(part)
        if device in seen:
            raise ValueError("duplicate device id %d" % device)
        seen.add(device)
        result.append(device)
    return result


def build_document(devices, now):
    return {
        "schema_version": 1,
        "a3_devices": devices,
        "updated_at": now().isoformat(timespec="seconds"),
    }


def parse_published(path):
    """Parse the published config file.

    Returns (status, devices_tuple_or_None, detail) where status is one of:
    - "missing": file absent
    - "corrupt": malformed JSON / wrong types / duplicates
    - "migrate": valid structure but schema_version != 1
    - "valid":   well-formed, current schema; devices tuple set
    """
    if not os.path.isfile(path):
        return ("missing", None, "config file is missing")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    try:
        doc = json.loads(text)
    except ValueError as exc:
        return ("corrupt", None, "not valid JSON: %s" % exc)
    if not isinstance(doc, dict) or "a3_devices" not in doc:
        return ("corrupt", None, "missing a3_devices field")
    if doc.get("schema_version") != 1:
        return ("migrate", None, "unsupported schema_version %r" % (doc.get("schema_version"),))
    raw_list = doc["a3_devices"]
    if not isinstance(raw_list, list) or not raw_list:
        return ("corrupt", None, "a3_devices must be a non-empty list")
    devs = []
    seen = set()
    for item in raw_list:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            return ("corrupt", None, "a3_devices must be non-negative integers")
        if item in seen:
            return ("corrupt", None, "a3_devices contains duplicate %d" % item)
        seen.add(item)
        devs.append(item)
    return ("valid", tuple(devs), "")


def git_base_command(token):
    """Base git argv. The token (if any) is passed as an http extraHeader so
    the remote URL itself never contains credentials."""
    cmd = ["git"]
    if token:
        cred = base64.b64encode(("x-access-token:%s" % token).encode()).decode()
        cmd += ["-c", "http.extraHeader=AUTHORIZATION: basic %s" % cred]
    return cmd


def sync_publish(raw, *, token, remote_url, branch="ci-config",
                 file="a3-devices.json", retries=4, ps=subprocess.run,
                 now=None, git_base=None):
    """Publish `raw` (normalized) to `file` on `branch` of `remote_url`.

    Returns the process exit code (0 = published or semantic no-op).
    """
    if git_base is None:
        git_base = git_base_command(token)
    if now is None:
        now = lambda: datetime.datetime.now(datetime.timezone.utc)

    secret = ""
    if token:
        secret = base64.b64encode(("x-access-token:%s" % token).encode()).decode()

    def sanitize(text):
        text = text or ""
        if secret:
            text = text.replace(secret, "***")
        return (" ".join(text.split()))[:400]

    def run(args, cwd=None):
        return ps(git_base + args, cwd=cwd, capture_output=True, text=True)

    try:
        devices = normalize_devices(raw)
    except ValueError as exc:
        print("::error::A3_CI_DEVICE_LIST is invalid: %s" % exc)
        return 1
    desired = tuple(devices)

    tmp = tempfile.mkdtemp(prefix="ci-config-sync-")
    prev_pushed = False
    prev_state = None
    last_error = "unknown error"
    try:
        for _attempt in range(retries):
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp, exist_ok=True)

            # 1. Authoritative remote state. rc 0 = exists, rc 2 = absent,
            #    anything else = transport/auth failure (retry, never init).
            ls = run(["ls-remote", "--exit-code", remote_url, "refs/heads/" + branch])
            if ls.returncode == 0:
                remote_sha = ls.stdout.split()[0]
                exists = True
            elif ls.returncode == 2:
                remote_sha = ""
                exists = False
            else:
                last_error = sanitize(ls.stderr) or "ls-remote failed (rc=%d)" % ls.returncode
                continue

            run(["init", "-q", tmp])
            run(["remote", "add", "origin", remote_url], cwd=tmp)

            if exists:
                # Fetch the actual branch head and verify it matches what
                # ls-remote just reported. A fetch failure is a hard error:
                # it must never silently turn into a fresh history.
                fet = run(["fetch", "-q", "--depth", "1", "origin",
                           "refs/heads/%s:refs/heads/work" % branch], cwd=tmp)
                if fet.returncode != 0:
                    last_error = sanitize(fet.stderr) or "fetch failed"
                    continue
                run(["checkout", "-q", "work"], cwd=tmp)
                head = run(["rev-parse", "HEAD"], cwd=tmp)
                if head.returncode != 0:
                    last_error = sanitize(head.stderr) or "rev-parse failed"
                    continue
                if head.stdout.strip() != remote_sha:
                    last_error = "config branch moved between ls-remote and fetch"
                    continue
                status, cur_state, detail = parse_published(os.path.join(tmp, file))
            else:
                # Branch provably absent: initialize it. A concurrent creation
                # is still protected by the plain (non-force) push below.
                run(["checkout", "-q", "-b", branch], cwd=tmp)
                status, cur_state, detail = ("missing", None, "config branch does not exist yet")
                remote_sha = ""

            # 2. Semantic no-op check first: same devices + schema => done,
            #    remote head and updated_at stay untouched.
            if status == "valid" and cur_state == desired:
                print("configuration already current (%s); no publish needed" %
                      (",".join(str(d) for d in desired),))
                return 0

            # 3. Conflict check: we already raced once (previous push was
            #    rejected) and the published config semantically changed in
            #    the meantime => refuse to overwrite the other writer's value.
            if prev_pushed:
                if cur_state != prev_state:
                    print("::error::concurrent update: published device config changed from %s to %s "
                          "while this sync was running; refusing to overwrite it — re-run the sync"
                          % (prev_state, cur_state))
                    return 1
                # equal state: only unrelated files changed; re-apply below.

            if status == "valid":
                pass
            elif exists:
                print("::warning::existing published config needs repair (%s: %s); "
                      "publishing canonical configuration" % (status, detail))

            # 4. Write the canonical document on top of the current head and
            #    commit with the fixed bot identity (local repo config only).
            payload = json.dumps(build_document(devices, now), indent=2, sort_keys=True) + "\n"
            with open(os.path.join(tmp, file), "w", encoding="utf-8") as fh:
                fh.write(payload)
            run(["add", "--", file], cwd=tmp)
            added = run(["diff", "--cached", "--quiet"], cwd=tmp)
            if added.returncode == 0:
                print("no change to publish; configuration already current")
                return 0
            run(["config", "user.name", BOT_NAME], cwd=tmp)
            run(["config", "user.email", BOT_EMAIL], cwd=tmp)
            commit = run(["commit", "-q", "-m",
                          "ci: update %s (%d device(s))" % (file, len(devices))], cwd=tmp)
            if commit.returncode != 0:
                last_error = sanitize(commit.stderr) or "commit failed"
                continue

            # 5. Plain push: fast-forward when possible, refuses to create a
            #    branch that appeared concurrently, never rewrites history.
            push = run(["push", "origin", "HEAD:refs/heads/" + branch], cwd=tmp)
            if push.returncode == 0:
                print("published %s on %s: %s" % (file, branch, ",".join(str(d) for d in devices)))
                return 0
            prev_pushed = True
            prev_state = cur_state
            combined = (push.stdout or "") + (push.stderr or "")
            if "non-fast-forward" in combined or "fetch first" in combined:
                last_error = "config branch advanced concurrently; re-evaluating"
                continue
            last_error = sanitize(push.stderr) or sanitize(combined) or "push failed"
        print("::error::failed to publish %s: %s" % (file, last_error))
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
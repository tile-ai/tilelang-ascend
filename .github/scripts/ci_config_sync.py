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
- The FIRST reliably observed remote snapshot (SHA + parsed config) is the
  baseline of the whole operation and is never silently replaced on retries.
  If the branch advances before that snapshot can be taken, the exact
  first-observed SHA is fetched instead; if even that fails, the sync stops
  and asks to be re-run rather than building on an unverified new head.
- Updates are pushed with a plain fast-forward push. After a rejected push
  the current head is compared against the baseline:
    * remote devices equal this sync's target => semantic no-op success;
    * remote devices differ from the baseline => conflict reported, nothing
      written (never overwrite another task's value);
    * only unrelated files changed => this config is re-applied on the new
      head, keeping all files and history.
- Same-value resyncs are semantic no-ops: equal normalized device list and
  schema_version mean the snapshot (head SHA and updated_at) stays untouched.
- Every git subcommand that mutates state (init, remote add, checkout, add,
  config, commit, diff --cached) has its exit code checked; a failed
  command goes to an explicit error path and can never masquerade as a
  successful no-op.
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
import tempfile

BOT_NAME = "tilelang-ci-config-sync[bot]"
BOT_EMAIL = "tilelang-ci-config-sync[bot]@users.noreply.github.com"

_DEVICE_RE = re.compile(r"[0-9]+")


class SyncStepError(Exception):
    """A git/parse step failed; the attempt is abandoned, later retried."""

    def __init__(self, stage, detail):
        super().__init__("%s: %s" % (stage, detail))
        self.stage = stage


class SyncFatalError(Exception):
    """The operation cannot proceed safely at all (no silent retry)."""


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
    - "migrate": valid structure but schema_version is not exactly int 1
      (missing, unknown, bool, string, float are all treated as unsupported)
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
    # bool is an int subclass in Python; only a plain int 1 is current.
    if type(doc.get("schema_version")) is not int or doc.get("schema_version") != 1:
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

    def run_checked(args, cwd=None, stage="git command"):
        proc = run(args, cwd=cwd)
        if proc.returncode != 0:
            raise SyncStepError(stage, sanitize(proc.stderr) or "rc=%d" % proc.returncode)
        return proc

    try:
        devices = normalize_devices(raw)
    except ValueError as exc:
        print("::error::A3_CI_DEVICE_LIST is invalid: %s" % exc)
        return 1
    desired = tuple(devices)

    tmp = tempfile.mkdtemp(prefix="ci-config-sync-")
    # Baseline = the first reliably observed remote snapshot. It is
    # established once and never replaced, so retries cannot silently adopt
    # a different concurrent state.
    baseline_set = False
    baseline_sha = None        # "" when the branch was provably absent
    baseline_state = None      # tuple of devices, or None (absent/corrupt)
    first_observed_sha = None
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
            if first_observed_sha is None:
                first_observed_sha = remote_sha

            try:
                if exists:
                    # Fetch the actual branch head and verify it matches what
                    # ls-remote just reported. A fetch failure is a hard
                    # error: it must never silently turn into a fresh history.
                    run_checked(["init", "-q", tmp], stage="git init")
                    run_checked(["remote", "add", "origin", remote_url], cwd=tmp,
                                stage="git remote add")
                    fet = run(["fetch", "-q", "--depth", "1", "origin",
                               "refs/heads/%s:refs/heads/work" % branch], cwd=tmp)
                    if fet.returncode != 0:
                        raise SyncStepError("git fetch",
                                            sanitize(fet.stderr) or "rc=%d" % fet.returncode)
                    run_checked(["checkout", "-q", "work"], cwd=tmp, stage="git checkout")
                    head = run(["rev-parse", "HEAD"], cwd=tmp)
                    if head.returncode != 0:
                        raise SyncStepError("git rev-parse",
                                            sanitize(head.stderr) or "rc=%d" % head.returncode)
                    head_sha = head.stdout.strip()
                    consistent = head_sha == remote_sha
                    if not baseline_set:
                        if not first_observed_sha:
                            raise SyncFatalError(
                                "reliable initial snapshot unavailable "
                                "(no first-observed SHA); re-run the sync")
                        if not consistent or remote_sha != first_observed_sha:
                            # The first observed head can no longer be adopted:
                            # snapshot that exact SHA as the immutable baseline,
                            # or fail asking for a re-run. A later-observed head
                            # must never silently replace the first one.
                            bysha = run(["fetch", "-q", "--depth", "1", "origin",
                                         first_observed_sha], cwd=tmp)
                            if bysha.returncode != 0:
                                raise SyncFatalError(
                                    "reliable initial snapshot unavailable (branch advanced "
                                    "before the initial snapshot could be taken); re-run the sync")
                            run_checked(["checkout", "-q", "--detach", "FETCH_HEAD"],
                                        cwd=tmp, stage="git checkout snapshot")
                            _st, baseline_state, _dt = \
                                parse_published(os.path.join(tmp, file))
                            baseline_sha = first_observed_sha
                            baseline_set = True
                            print("::warning::config branch advanced before the initial "
                                  "snapshot; continuing against baseline %s"
                                  % first_observed_sha[:12])
                            continue
                    if not consistent:
                        # baseline already established; transient mid-attempt move
                        last_error = "config branch moved between ls-remote and fetch"
                        continue
                    status, cur_state, detail = parse_published(os.path.join(tmp, file))
                    if not baseline_set:
                        baseline_sha = remote_sha
                        baseline_state = cur_state
                        baseline_set = True
                else:
                    # Branch provably absent: initialize it. A concurrent
                    # creation is still protected by the plain push below.
                    run_checked(["init", "-q", tmp], stage="git init")
                    run_checked(["remote", "add", "origin", remote_url], cwd=tmp,
                                stage="git remote add")
                    run_checked(["checkout", "-q", "-b", branch], cwd=tmp,
                                stage="git checkout")
                    status, cur_state, detail = ("missing", None, "config branch does not exist yet")
                    if not baseline_set:
                        baseline_sha = ""
                        baseline_state = None
                        baseline_set = True
            except SyncStepError as exc:
                # Once a remote state has been observed but the baseline has not
                # yet been established, any step failure is fatal: retrying
                # could silently adopt a later (concurrently changed) head as
                # the baseline and overwrite the other writer's value.
                if first_observed_sha is not None and not baseline_set:
                    print("::error::reliable initial snapshot could not be established "
                          "(%s); re-run the sync" % exc)
                    return 1
                last_error = str(exc)
                continue
            except SyncFatalError as exc:
                print("::error::%s" % exc)
                return 1

            # 2. Semantic no-op check first: remote equals this sync's target
            #    => success without touching the remote.
            if status == "valid" and cur_state == desired:
                print("configuration already current (%s); no publish needed" %
                      (",".join(str(d) for d in desired),))
                return 0

            # 3. Conflict check against the baseline: if the remote config
            #    changed since our first snapshot and is not our target, we
            #    must not overwrite the other writer's value.
            if baseline_set and cur_state != baseline_state:
                print("::error::concurrent update: published device config changed from %s to %s "
                      "since this sync started; refusing to overwrite it — re-run the sync"
                      % (baseline_state, cur_state))
                return 1
            # equal state: only unrelated files changed; re-apply below.

            if status != "valid" and exists:
                print("::warning::existing published config needs repair (%s: %s); "
                      "publishing canonical configuration" % (status, detail))

            # 4. Write the canonical document on top of the current head and
            #    commit with the fixed bot identity (local repo config only).
            try:
                payload = json.dumps(build_document(devices, now),
                                     indent=2, sort_keys=True) + "\n"
                with open(os.path.join(tmp, file), "w", encoding="utf-8") as fh:
                    fh.write(payload)
                run_checked(["add", "--", file], cwd=tmp, stage="git add")
                added = run(["diff", "--cached", "--quiet"], cwd=tmp)
                if added.returncode == 0:
                    print("no change to publish; configuration already current")
                    return 0
                if added.returncode != 1:
                    raise SyncStepError("git diff",
                                        sanitize(added.stderr) or "rc=%d" % added.returncode)
                run_checked(["config", "user.name", BOT_NAME], cwd=tmp, stage="git config")
                run_checked(["config", "user.email", BOT_EMAIL], cwd=tmp, stage="git config")
                commit = run(["commit", "-q", "-m",
                              "ci: update %s (%d device(s))" % (file, len(devices))], cwd=tmp)
                if commit.returncode != 0:
                    raise SyncStepError("git commit",
                                        sanitize(commit.stderr) or "rc=%d" % commit.returncode)
            except SyncStepError as exc:
                last_error = str(exc)
                continue

            # 5. Plain push: fast-forward when possible, refuses to create a
            #    branch that appeared concurrently, never rewrites history.
            push = run(["push", "origin", "HEAD:refs/heads/" + branch], cwd=tmp)
            if push.returncode == 0:
                print("published %s on %s: %s" % (file, branch, ",".join(str(d) for d in devices)))
                return 0
            combined = (push.stdout or "") + (push.stderr or "")
            if "non-fast-forward" in combined or "fetch first" in combined:
                last_error = "config branch advanced concurrently; re-evaluating"
                continue
            last_error = sanitize(push.stderr) or sanitize(combined) or "push failed"
        print("::error::failed to publish %s: %s" % (file, last_error))
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
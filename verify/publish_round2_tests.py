#!/usr/bin/env python3
"""Round-2 evidence driver.

Runs the two newly found counter-examples against ONE implementation of
ci_config_sync (the directory given as argv[1]):

E1: a concurrent publish lands BETWEEN the first ls-remote and the first
    fetch; the sync must not overwrite the other task's value.
E2: `git add` fails (index.lock); the sync must fail loudly, not claim
    "no change to publish" and exit 0.

Prints machine-readable facts; verdicts are drawn from the recorded
regression_evidence_round2.log.
"""
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile

LIB = os.path.abspath(sys.argv[1])
sys.path.insert(0, LIB)

import ci_config_sync  # noqa: E402


def git_run(args, *, cwd=None, bare=None):
    cmd = ["git"]
    if bare:
        cmd += ["--git-dir", bare]
    elif cwd:
        cmd += ["-C", cwd]
    return subprocess.run(cmd + args, capture_output=True, text=True)


def new_bare(root, tag):
    bare = os.path.join(root, "bare_%s.git" % tag)
    git_run(["init", "-q", "--bare", bare])
    return bare


def sync(raw, bare, *, retries=4, ps=None):
    buf = io.StringIO()
    kwargs = {"retries": retries}
    if ps is not None:
        kwargs["ps"] = ps
    with contextlib.redirect_stdout(buf):
        rc = ci_config_sync.sync_publish(
            raw, token="", remote_url="file://%s" % bare,
            branch="ci-config", file="a3-devices.json", **kwargs)
    return rc, buf.getvalue()


def branch_sha(bare):
    r = git_run(["rev-parse", "--verify", "refs/heads/ci-config"], bare=bare)
    return r.stdout.strip() if r.returncode == 0 else ""


def published_devices(bare):
    r = git_run(["show", "ci-config:a3-devices.json"], bare=bare)
    return tuple(eval(r.stdout)["a3_devices"])


def make_commit_on(bare, devices, msg):
    work = tempfile.mkdtemp(prefix="round2-fixture-")
    git_run(["clone", "-q", "file://%s" % bare, work])
    git_run(["checkout", "-q", "ci-config"], cwd=work)
    doc = {"schema_version": 1, "a3_devices": list(devices),
           "updated_at": "2026-01-01T00:00:00+00:00"}
    with open(os.path.join(work, "a3-devices.json"), "w") as fh:
        fh.write(__import__("json").dumps(doc))
    git_run(["add", "a3-devices.json"], cwd=work)
    git_run(["-c", "user.name=fixture", "-c", "user.email=f@t",
             "commit", "-qm", msg], cwd=work)
    git_run(["push", "-q", "origin", "ci-config"], cwd=work)
    sha = git_run(["rev-parse", "HEAD"], cwd=work).stdout.strip()
    shutil.rmtree(work, ignore_errors=True)
    return sha


def wrap_fetch_once(action, real=subprocess.run):
    state = {"done": False}

    def runner(argv, cwd=None, capture_output=True, text=True, **kwargs):
        if any(x == "fetch" for x in argv) and not state["done"]:
            state["done"] = True
            action()
        return real(argv, cwd=cwd, capture_output=capture_output, text=True, **kwargs)

    return runner


def run_e1():
    root = tempfile.mkdtemp(prefix="round2-e1-")
    bare = new_bare(root, "e1")
    git_run(["config", "uploadpack.allowReachableSHA1InWant", "true"], bare=bare)
    sync("0", bare)
    raced = {}

    def race():
        raced["sha"] = make_commit_on(bare, devices=(7,), msg="concurrent 7")

    rc, out = sync("1", bare, retries=4, ps=wrap_fetch_once(race))
    print("E1 rc=%d devices_after=%s competitor_sha=%s remote_sha=%s conflict_msg=%s" %
          (rc, published_devices(bare), raced["sha"], branch_sha(bare),
           "concurrent update" in out))
    shutil.rmtree(root, ignore_errors=True)


def run_e2():
    root = tempfile.mkdtemp(prefix="round2-e2-")
    bare = new_bare(root, "e2")
    sync("0", bare)
    before = branch_sha(bare)

    def is_add(argv):
        for i, a in enumerate(argv):
            if a == "add" and (i == 0 or argv[i - 1] != "remote"):
                return True
        return False

    def fail_add(argv, cwd=None, capture_output=True, text=True, **kwargs):
        if is_add(argv):
            return subprocess.CompletedProcess(argv, 128, "", "fatal: Unable to create .git/index.lock")
        return subprocess.run(argv, cwd=cwd, capture_output=capture_output, text=True, **kwargs)

    rc, out = sync("1", bare, retries=2, ps=fail_add)
    print("E2 rc=%d devices_after=%s sha_unchanged=%s claimed_noop=%s claimed_published=%s" %
          (rc, published_devices(bare), branch_sha(bare) == before,
           "no change to publish" in out, "published" in out))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    run_e1()
    run_e2()
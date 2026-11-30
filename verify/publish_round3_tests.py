#!/usr/bin/env python3
"""Round-3 evidence driver for the publish counter-examples.

Runs against ONE implementation of ci_config_sync (directory in argv[1]):

E3: first fetch fails once while another task publishes 7. The retry must
    not adopt the later head as the baseline and overwrite 7 with 1.
E4: first observation says the branch is absent; the init fails while
    another task creates the branch with devices 7. The retry must not
    adopt the concurrently created branch as a new baseline.

Prints machine-readable facts; verdicts are recorded in
regression_evidence_round3.log.
"""
import contextlib
import io
import json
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
    return tuple(json.loads(r.stdout)["a3_devices"])


def commit_doc(work, devices, msg):
    doc = {"schema_version": 1, "a3_devices": list(devices),
           "updated_at": "2026-01-01T00:00:00+00:00"}
    with open(os.path.join(work, "a3-devices.json"), "w") as fh:
        fh.write(json.dumps(doc))
    git_run(["add", "a3-devices.json"], cwd=work)
    git_run(["-c", "user.name=fixture", "-c", "user.email=f@t",
             "commit", "-qm", msg], cwd=work)


def make_commit_on(bare, devices, msg):
    work = tempfile.mkdtemp(prefix="round3-fixture-")
    git_run(["clone", "-q", "file://%s" % bare, work])
    git_run(["checkout", "-q", "ci-config"], cwd=work)
    commit_doc(work, devices, msg)
    git_run(["push", "-q", "origin", "ci-config"], cwd=work)
    sha = git_run(["rev-parse", "HEAD"], cwd=work).stdout.strip()
    shutil.rmtree(work, ignore_errors=True)
    return sha


def create_first_commit_on(bare, devices, msg):
    work = tempfile.mkdtemp(prefix="round3-fixture-")
    git_run(["init", "-q", work])
    git_run(["checkout", "-q", "-b", "ci-config"], cwd=work)
    commit_doc(work, devices, msg)
    git_run(["remote", "add", "origin", "file://%s" % bare], cwd=work)
    git_run(["push", "-q", "origin", "ci-config"], cwd=work)
    sha = git_run(["rev-parse", "HEAD"], cwd=work).stdout.strip()
    shutil.rmtree(work, ignore_errors=True)
    return sha


def run_e3():
    root = tempfile.mkdtemp(prefix="round3-e3-")
    bare = new_bare(root, "e3")
    git_run(["config", "uploadpack.allowReachableSHA1InWant", "true"], bare=bare)
    sync("0", bare)
    raced = {}
    state = {"done": False}

    def ps(argv, cwd=None, capture_output=True, text=True, **kwargs):
        if any(x == "fetch" for x in argv) and not state["done"]:
            state["done"] = True
            raced["sha"] = make_commit_on(bare, devices=(7,), msg="concurrent 7")
            return subprocess.CompletedProcess(argv, 128, "", "injected first fetch failure")
        return subprocess.run(argv, cwd=cwd, capture_output=capture_output,
                              text=True, **kwargs)

    rc, out = sync("1", bare, retries=3, ps=ps)
    print("E3 rc=%d devices_after=%s competitor_sha=%s remote_sha=%s re_run_msg=%s" %
          (rc, published_devices(bare), raced["sha"], branch_sha(bare),
           "re-run the sync" in out))
    shutil.rmtree(root, ignore_errors=True)


def run_e4():
    root = tempfile.mkdtemp(prefix="round3-e4-")
    bare = new_bare(root, "e4")
    created = {}
    state = {"done": False}

    def ps(argv, cwd=None, capture_output=True, text=True, **kwargs):
        if any(x == "init" for x in argv) and not state["done"]:
            state["done"] = True
            created["sha"] = create_first_commit_on(bare, devices=(7,),
                                                    msg="concurrent create")
            return subprocess.CompletedProcess(argv, 128, "", "injected init failure")
        return subprocess.run(argv, cwd=cwd, capture_output=capture_output,
                              text=True, **kwargs)

    rc, out = sync("1", bare, retries=3, ps=ps)
    print("E4 rc=%d devices_after=%s concurrent_sha=%s remote_sha=%s re_run_msg=%s" %
          (rc, published_devices(bare), created["sha"], branch_sha(bare),
           "re-run the sync" in out))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    run_e3()
    run_e4()
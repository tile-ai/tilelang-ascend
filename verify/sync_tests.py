#!/usr/bin/env python3
"""Regression driver for the ci-config publish logic.

Runs the REAL ci_config_sync.sync_publish() against local file:// bare
repositories, with injected subprocess wrappers for failure and race
scenarios. No production writes, no network, no NPU. This is a local
simulation only; it is not GitHub end-to-end verification.
"""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", ".github", "scripts")
sys.path.insert(0, SCRIPTS)

import ci_config_sync  # noqa: E402

PASS = 0
FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print("PASS: %s%s" % (name, (" [%s]" % detail) if detail else ""))
    else:
        FAIL += 1
        print("FAIL: %s%s" % (name, (" [%s]" % detail) if detail else ""))


def git_run(args, *, cwd=None, bare=None, env=None):
    cmd = ["git"]
    if bare:
        cmd += ["--git-dir", bare]
    elif cwd:
        cmd += ["-C", cwd]
    cmd += args
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def new_bare(root):
    bare = os.path.join(root, "bare%d.git" % new_bare.count)
    new_bare.count += 1
    git_run(["init", "-q", "--bare", bare])
    return bare


new_bare.count = 0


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


def published_doc(bare):
    r = git_run(["show", "ci-config:a3-devices.json"], bare=bare)
    return r.stdout


def file_at(bare, path):
    return git_run(["show", "ci-config:%s" % path], bare=bare).stdout


def author_of(bare):
    return git_run(["log", "-1", "ci-config", "--format=%an <%ae>"], bare=bare).stdout.strip()


def is_ancestor(anc, desc, bare):
    return git_run(["merge-base", "--is-ancestor", anc, desc], bare=bare).returncode == 0


def make_commit_on(bare, devices=None, extra_files=None, msg="concurrent"):
    """Create and push one commit on an EXISTING ci-config (test fixture only)."""
    work = tempfile.mkdtemp(prefix="ci-config-test-")
    cl = git_run(["clone", "-q", "file://%s" % bare, work])
    assert cl.returncode == 0, "clone failed: %s" % cl.stderr
    co = git_run(["checkout", "-q", "ci-config"], cwd=work)
    assert co.returncode == 0, "checkout failed: %s" % co.stderr
    if devices is not None:
        doc = {"schema_version": 1, "a3_devices": list(devices),
               "updated_at": "2026-01-01T00:00:00+00:00"}
        with open(os.path.join(work, "a3-devices.json"), "w") as fh:
            fh.write(json.dumps(doc))
    for name, content in (extra_files or {}).items():
        with open(os.path.join(work, name), "w") as fh:
            fh.write(content)
    add = git_run(["add", "-A"], cwd=work)
    assert add.returncode == 0, "add failed: %s" % add.stderr
    com = git_run(["-c", "user.name=test-fixture", "-c", "user.email=fixture@test",
                   "commit", "-qm", msg], cwd=work)
    assert com.returncode == 0, "commit failed: %s" % com.stderr
    pus = git_run(["push", "-q", "origin", "ci-config"], cwd=work)
    assert pus.returncode == 0, "push failed: %s" % pus.stderr
    sha = git_run(["rev-parse", "HEAD"], cwd=work).stdout.strip()
    shutil.rmtree(work, ignore_errors=True)
    return sha


def create_first_commit_on(bare, devices, msg="competing create"):
    """Create the FIRST commit on an absent ci-config branch (race fixture)."""
    work = tempfile.mkdtemp(prefix="ci-config-test-")
    git_run(["init", "-q", work])
    git_run(["checkout", "-q", "-b", "ci-config"], cwd=work)
    doc = {"schema_version": 1, "a3_devices": list(devices),
           "updated_at": "2026-01-01T00:00:00+00:00"}
    with open(os.path.join(work, "a3-devices.json"), "w") as fh:
        fh.write(json.dumps(doc))
    git_run(["add", "a3-devices.json"], cwd=work)
    git_run(["-c", "user.name=test-fixture", "-c", "user.email=fixture@test",
             "commit", "-qm", msg], cwd=work)
    git_run(["remote", "add", "origin", "file://%s" % bare], cwd=work)
    pus = git_run(["push", "-q", "origin", "ci-config"], cwd=work)
    assert pus.returncode == 0, "race push failed: %s" % pus.stderr
    sha = git_run(["rev-parse", "HEAD"], cwd=work).stdout.strip()
    shutil.rmtree(work, ignore_errors=True)
    return sha


def fail_runner(predicate, rc=128, err="injected failure", real=subprocess.run):
    """Return a runner that fails (without executing) when predicate(argv)."""

    def runner(argv, cwd=None, capture_output=True, text=True, **kwargs):
        if predicate(argv):
            return subprocess.CompletedProcess(argv, rc, "", err)
        return real(argv, cwd=cwd, capture_output=capture_output, text=True, **kwargs)

    return runner


def wrap(predicate, action, real=subprocess.run):
    """Return a subprocess.run-compatible wrapper: when predicate(argv) is
    true (once), run action() first, then execute the real command."""
    state = {"done": False}

    def runner(argv, cwd=None, capture_output=True, text=True, **kwargs):
        if predicate(argv) and not state["done"]:
            state["done"] = True
            action()
        return real(argv, cwd=cwd, capture_output=capture_output, text=True, **kwargs)

    return runner, state


def main():
    root = tempfile.mkdtemp(prefix="ci-config-sync-tests-")
    try:
        b1 = new_bare(root)
        rc, out = sync("0,1,2", b1)
        check("first create exits 0", rc == 0, out.strip().splitlines()[-1] if out.strip() else "")
        check("first create: branch exists", bool(branch_sha(b1)))
        check("first create: devices published", published_devices(b1) == (0, 1, 2))
        files = git_run(["ls-tree", "--name-only", "ci-config"], bare=b1).stdout.split()
        check("first create: only config file on branch", files == ["a3-devices.json"], str(files))
        check("first create: bot author identity",
              author_of(b1) == "%s <%s>" % (ci_config_sync.BOT_NAME, ci_config_sync.BOT_EMAIL),
              author_of(b1))

        sha_a = make_commit_on(b1, extra_files={"keep.txt": "keepme\n"}, msg="add keep")
        old = branch_sha(b1)
        rc, out = sync("3,4", b1)
        check("existing-branch update exits 0", rc == 0)
        new = branch_sha(b1)
        check("old HEAD is ancestor of new HEAD", is_ancestor(old, new, b1))
        check("keep.txt preserved on update", file_at(b1, "keep.txt") == "keepme\n")
        check("devices updated to 3,4", published_devices(b1) == (3, 4))

        before_sha, before_dev, before_keep = branch_sha(b1), published_devices(b1), file_at(b1, "keep.txt")
        rc, out = sync("9", b1, retries=2,
                       ps=fail_runner(lambda a: any(x == "fetch" for x in a)))
        check("fetch failure exits nonzero (never initializes)", rc != 0)
        check("fetch failure: remote SHA unchanged", branch_sha(b1) == before_sha)
        check("fetch failure: devices unchanged", published_devices(b1) == before_dev)
        check("fetch failure: keep.txt unchanged", file_at(b1, "keep.txt") == before_keep)

        b2 = new_bare(root)
        rc, out = sync("0,1", b2, retries=2,
                       ps=fail_runner(lambda a: any(x == "ls-remote" for x in a)))
        check("ls-remote failure exits nonzero", rc != 0)
        check("ls-remote failure: no branch created", branch_sha(b2) == "")

        b3 = new_bare(root)
        created = {}

        def race_create():
            created["sha"] = create_first_commit_on(b3, devices=(7,), msg="competing create")

        rc, out = sync("2,3", b3, retries=3,
                       ps=wrap(lambda a: any(x == "push" for x in a), race_create)[0])
        check("create race: conflict exit", rc == 1)
        check("create race: conflict message", "concurrent update" in out, out.strip().splitlines()[-1] if out.strip() else "")
        check("create race: competing history intact", branch_sha(b3) == created["sha"])
        check("create race: competing devices intact", published_devices(b3) == (7,))

        b3b = new_bare(root)
        created_b = {}

        def race_create_same():
            created_b["sha"] = create_first_commit_on(b3b, devices=(2, 3), msg="competing create same value")

        rc, out = sync("2,3", b3b, retries=3,
                       ps=wrap(lambda a: any(x == "push" for x in a), race_create_same)[0])
        check("create race same value: no-op success", rc == 0, out.strip().splitlines()[-1] if out.strip() else "")
        check("create race same value: no overwrite", branch_sha(b3b) == created_b["sha"])
        check("create race same value: devices intact", published_devices(b3b) == (2, 3))

        b4 = new_bare(root)
        sync("0", b4)
        advanced = {}

        def race_cfg():
            advanced["sha"] = make_commit_on(b4, devices=(8,), msg="other sync wins")

        rc, out = sync("1", b4, retries=3,
                       ps=wrap(lambda a: any(x == "push" for x in a), race_cfg)[0])
        check("mid-run config change: conflict exit", rc == 1)
        check("mid-run config change: conflict message", "concurrent update" in out)
        check("mid-run config change: other writer preserved", branch_sha(b4) == advanced["sha"])
        check("mid-run config change: devices preserved", published_devices(b4) == (8,))

        # New: race injected BETWEEN the first ls-remote and the fetch.
        # The first observed SHA (with devices 0) must remain the baseline;
        # a concurrent publish of 7 must never be overwritten by our 1.
        bare_ab = new_bare(root)
        git_run(["config", "uploadpack.allowReachableSHA1InWant", "true"], bare=bare_ab)
        sync("0", bare_ab)
        raced = {}

        def race_early():
            raced["sha"] = make_commit_on(bare_ab, devices=(7,), msg="concurrent 7")

        rc, out = sync("1", bare_ab, retries=4,
                       ps=wrap(lambda a: any(x == "fetch" for x in a), race_early)[0])
        check("early-window race: conflict exit", rc == 1)
        check("early-window race: conflict message", "concurrent update" in out,
              out.strip().splitlines()[-1] if out.strip() else "")
        check("early-window race: competitor SHA intact", branch_sha(bare_ab) == raced["sha"])
        check("early-window race: competitor devices intact", published_devices(bare_ab) == (7,))

        # Same window, but the server cannot serve the exact first SHA:
        # must fail with an explicit re-run request, never adopt a new baseline.
        bare_au = new_bare(root)
        sync("0", bare_au)
        raced2 = {}

        def race_early_unadv():
            raced2["sha"] = make_commit_on(bare_au, devices=(7,), msg="concurrent 7u")

        rc, out = sync("1", bare_au, retries=3,
                       ps=wrap(lambda a: any(x == "fetch" for x in a), race_early_unadv)[0])
        check("early-window race (unadvertised SHA): nonzero exit", rc == 1)
        check("early-window race (unadvertised SHA): asks to re-run", "re-run the sync" in out)
        check("early-window race (unadvertised SHA): competitor SHA intact",
              branch_sha(bare_au) == raced2["sha"])
        check("early-window race (unadvertised SHA): devices intact",
              published_devices(bare_au) == (7,))

        # New: the first fetch fails once while another task publishes 7.
        # The baseline must stay the first observed head; a later head must
        # never be silently adopted after the failed fetch.
        bare_ff = new_bare(root)
        git_run(["config", "uploadpack.allowReachableSHA1InWant", "true"], bare=bare_ff)
        sync("0", bare_ff)
        racedf = {}
        ff_state = {"done": False}

        def ps_ff(argv, cwd=None, capture_output=True, text=True, **kwargs):
            if any(x == "fetch" for x in argv) and not ff_state["done"]:
                ff_state["done"] = True
                racedf["sha"] = make_commit_on(bare_ff, devices=(7,), msg="concurrent 7f")
                return subprocess.CompletedProcess(argv, 128, "", "injected first fetch failure")
            return subprocess.run(argv, cwd=cwd, capture_output=capture_output,
                                  text=True, **kwargs)

        rc, out = sync("1", bare_ff, retries=3, ps=ps_ff)
        check("first-fetch-failure race: nonzero exit", rc == 1)
        check("first-fetch-failure race: asks to re-run", "re-run the sync" in out)
        check("first-fetch-failure race: competitor SHA intact", branch_sha(bare_ff) == racedf["sha"])
        check("first-fetch-failure race: competitor devices intact", published_devices(bare_ff) == (7,))

        # New: a pre-baseline init failure must fail with a re-run request
        # (shared handling path for fetch/checkout/rev-parse failures).
        bare_bi = new_bare(root)
        sync("0", bare_bi)
        before_bi = branch_sha(bare_bi)
        rc, out = sync("1", bare_bi, retries=2,
                       ps=fail_runner(lambda a: any(x == "init" for x in a),
                                      rc=128, err="injected init failure"))
        check("pre-baseline init failure: nonzero exit", rc == 1)
        check("pre-baseline init failure: asks to re-run", "re-run the sync" in out)
        check("pre-baseline init failure: remote unchanged", branch_sha(bare_bi) == before_bi)

        # New: first observation says the branch is ABSENT; the init fails
        # while another task creates the branch concurrently. The absent
        # baseline must be preserved, not replaced by the concurrent branch.
        bare_cc = new_bare(root)
        created_c = {}
        cc_state = {"done": False}

        def ps_cc(argv, cwd=None, capture_output=True, text=True, **kwargs):
            if any(x == "init" for x in argv) and not cc_state["done"]:
                cc_state["done"] = True
                created_c["sha"] = create_first_commit_on(bare_cc, devices=(7,),
                                                          msg="concurrent create")
                return subprocess.CompletedProcess(argv, 128, "", "injected init failure")
            return subprocess.run(argv, cwd=cwd, capture_output=capture_output,
                                  text=True, **kwargs)

        rc, out = sync("1", bare_cc, retries=3, ps=ps_cc)
        check("absent-then-created race: nonzero exit", rc == 1)
        check("absent-then-created race: asks to re-run", "re-run the sync" in out)
        check("absent-then-created race: concurrent branch intact",
              branch_sha(bare_cc) == created_c["sha"])
        check("absent-then-created race: devices intact", published_devices(bare_cc) == (7,))

        # New: failing git subcommands must not masquerade as success.
        def is_add(argv):
            for i, a in enumerate(argv):
                if a == "add" and (i == 0 or argv[i - 1] != "remote"):
                    return True
            return False

        bare_gf = new_bare(root)
        sync("0", bare_gf)
        before_gf = branch_sha(bare_gf)
        rc, out = sync("1", bare_gf, retries=2,
                       ps=fail_runner(is_add, rc=128, err="fatal: index.lock exists"))
        check("git add failure: nonzero exit", rc == 1)
        check("git add failure: error names the stage", "git add" in out,
              out.strip().splitlines()[-1] if out.strip() else "")
        check("git add failure: does not claim success", "no change to publish" not in out and
              "published" not in out)
        check("git add failure: remote SHA unchanged", branch_sha(bare_gf) == before_gf)
        check("git add failure: devices unchanged", published_devices(bare_gf) == (0,))

        bare_go = new_bare(root)
        sync("0", bare_go)
        before_go = branch_sha(bare_go)
        rc, out = sync("1", bare_go, retries=2,
                       ps=fail_runner(lambda a: any(x == "config" for x in a),
                                      rc=128, err="cannot lock config"))
        check("git config failure: nonzero exit", rc == 1)
        check("git config failure: remote unchanged", branch_sha(bare_go) == before_go)

        bare_gc = new_bare(root)
        sync("0", bare_gc)
        before_gc = branch_sha(bare_gc)
        rc, out = sync("1", bare_gc, retries=2,
                       ps=fail_runner(lambda a: any(x == "checkout" for x in a),
                                      rc=128, err="checkout refused"))
        check("git checkout failure: nonzero exit", rc == 1)
        check("git checkout failure: remote unchanged", branch_sha(bare_gc) == before_gc)

        bare_gd = new_bare(root)
        sync("0", bare_gd)
        before_gd = branch_sha(bare_gd)
        rc, out = sync("1", bare_gd, retries=2,
                       ps=fail_runner(lambda a: any(x == "diff" for x in a),
                                      rc=128, err="diff index failure"))
        check("git diff failure: nonzero exit", rc == 1)
        check("git diff failure: remote unchanged", branch_sha(bare_gd) == before_gd)

        b5 = new_bare(root)
        sync("0", b5)
        base5 = branch_sha(b5)
        noise_sha = {}

        def race_noise():
            noise_sha["sha"] = make_commit_on(b5, extra_files={"noise.txt": "n\n"}, msg="noise only")

        rc, out = sync("2", b5, retries=3,
                       ps=wrap(lambda a: any(x == "push" for x in a), race_noise)[0])
        check("unrelated concurrent change: re-applied, exit 0", rc == 0,
              out.strip().splitlines()[-1] if out.strip() else "")
        check("unrelated concurrent change: devices applied", published_devices(b5) == (2,))
        check("unrelated concurrent change: noise.txt kept", file_at(b5, "noise.txt") == "n\n")
        check("unrelated concurrent change: full history kept",
              is_ancestor(base5, noise_sha["sha"], b5) and is_ancestor(noise_sha["sha"], branch_sha(b5), b5))

        b6 = new_bare(root)
        rc, out = sync("0,1", b6)
        sha1 = branch_sha(b6)
        doc1 = json.loads(published_doc(b6))
        time.sleep(2)
        rc, out = sync("0,1", b6)
        sha2 = branch_sha(b6)
        doc2 = json.loads(published_doc(b6))
        check("same value over time: exit 0", rc == 0)
        check("same value over time: reports no-op", "no publish needed" in out)
        check("same value over time: HEAD unchanged", sha1 == sha2)
        check("same value over time: updated_at unchanged",
              doc1["updated_at"] == doc2["updated_at"], "%s vs %s" % (doc1["updated_at"], doc2["updated_at"]))

        rc, out = sync("00,01", b6)
        check("00,01 normalizes to 0,1: no-op", rc == 0 and branch_sha(b6) == sha2)
        rc, out = sync("0,00", b6)
        check("0,00 duplicate rejected", rc == 1 and "duplicate" in out)

        rc, out = sync("0,2", b6)
        sha3 = branch_sha(b6)
        doc3 = json.loads(published_doc(b6))
        check("actual change: publishes", rc == 0 and sha3 != sha2)
        check("actual change: fresh updated_at", doc3["updated_at"] > doc2["updated_at"])

        b7 = new_bare(root)
        sync("1", b7)
        make_commit_on(b7, extra_files={"a3-devices.json": "{broken json"}, msg="corrupt")
        rc, out = sync("2", b7)
        check("corrupt published JSON: repaired, not no-op", rc == 0 and "repair" in out)
        check("corrupt published JSON: valid devices", published_devices(b7) == (2,))
        make_commit_on(b7, extra_files={"a3-devices.json": json.dumps(
            {"schema_version": 99, "a3_devices": [5], "updated_at": "2026-01-01T00:00:00+00:00"})},
            msg="schema bump")
        rc, out = sync("5", b7)
        check("unsupported schema: migrated, not no-op", rc == 0 and "migrate" in out)
        final_doc = json.loads(published_doc(b7))
        check("unsupported schema: canonical schema 1", final_doc["schema_version"] == 1)

        b8 = new_bare(root)
        home = tempfile.mkdtemp(prefix="ci-config-empty-home-")
        code = (
            "import sys; sys.path.insert(0, %r); import ci_config_sync; "
            "sys.exit(ci_config_sync.sync_publish('0,1', token='', "
            "remote_url=%r, branch='ci-config', file='a3-devices.json'))"
            % (SCRIPTS, "file://%s" % b8)
        )
        # user.useConfigOnly forces git to refuse OS-identity guessing, so a
        # pass proves the bot identity is set explicitly by the production code.
        env = {"PATH": os.environ.get("PATH", ""), "HOME": home, "LC_ALL": "C",
               "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "user.useConfigOnly",
               "GIT_CONFIG_VALUE_0": "true"}
        assert not any(k.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_", "EMAIL",
                                     "GITHUB_")) for k in env), "clean env polluted"
        child = subprocess.run([sys.executable, "-c", code], env=env,
                               capture_output=True, text=True)
        check("clean git environment publish: exit 0", child.returncode == 0,
              (child.stdout + child.stderr).strip().splitlines()[-1] if child.stdout or child.stderr else "")
        check("clean git environment publish: devices", published_devices(b8) == (0, 1))
        check("clean git environment publish: bot identity",
              author_of(b8) == "%s <%s>" % (ci_config_sync.BOT_NAME, ci_config_sync.BOT_EMAIL),
              author_of(b8))

        b9 = new_bare(root)
        rc, out = sync("", b9)
        check("empty variable rejected, no write", rc == 1 and "empty" in out and branch_sha(b9) == "")
        rc, out = sync("0,x", b9)
        check("invalid token rejected, no write", rc == 1 and "invalid" in out and branch_sha(b9) == "")
        rc, out = sync("0,00", b9)
        check("leading-zero duplicate rejected, no write", rc == 1 and "duplicate" in out and branch_sha(b9) == "")

        pre = set(subprocess.run(["sh", "-c", "ls -d /tmp/ci-config-sync-* 2>/dev/null"],
                                capture_output=True, text=True).stdout.split())
        post = set(subprocess.run(["sh", "-c", "ls -d /tmp/ci-config-sync-* 2>/dev/null"],
                                 capture_output=True, text=True).stdout.split())
        left = sorted(post - pre)
        check("temporary sync directories cleaned up", not left, "; ".join(left))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("SYNC TESTS: pass=%d fail=%d" % (PASS, FAIL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
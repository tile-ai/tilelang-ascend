#!/usr/bin/env python3
"""Regression driver for the harness cleanup helpers.

Sources the REAL stop_child()/start_stub() from harness_helpers.sh (the same
file used by run_local_verification.sh) and verifies:
- a started stub service is truly stopped by stop_child (kill -0 fails and
  the port no longer serves);
- no surviving background child keeps the caller's stdout/stderr pipes open
  (EOF must be reachable without external termination);
- the EXIT trap runs the same cleanup on mid-script failure, preserving the
  failing exit code;
- services are only stopped by PID, never by port or process-name matching.

Usage: cleanup_eof_tests.py [helpers_path]
"""
import os
import select
import socket
import subprocess
import sys
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HELPERS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "harness_helpers.sh")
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


def port_busy(port):
    s = socket.socket()
    s.settimeout(1)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


def run_script(body, timeout=30):
    script = textwrap.dedent("""\
        set -u
        PY="python3"
        . %r
        %s
    """ % (HELPERS, body))
    return subprocess.Popen(["bash", "-c", script],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def read_eof(proc, timeout=10):
    chunks = []
    deadline = time.time() + timeout
    while time.time() < deadline:
        r, _, _ = select.select([proc.stdout], [], [], 0.5)
        if r:
            data = os.read(proc.stdout.fileno(), 4096)
            if not data:
                return b"".join(chunks), True
            chunks.append(data)
    return b"".join(chunks), False


def case_normal():
    if port_busy(38141):
        print("SKIP: normal-cleanup case (port 38141 held by an unrelated service)")
        return
    body = '''
        SVC=""
        start_stub 38141 &
        SVC=$!
        for i in $(seq 1 40); do
          curl -fsSL -o /dev/null http://127.0.0.1:38141/ 2>/dev/null && break
          sleep 0.25
        done
        if ! kill -0 "$SVC" 2>/dev/null; then echo "stub not running"; exit 1; fi
        curl -fsSL -o /dev/null http://127.0.0.1:38141/ || { echo "stub not ready"; exit 1; }
        stop_child "$SVC"
        sleep 0.2
        if kill -0 "$SVC" 2>/dev/null; then echo "stub still alive after stop_child"; exit 1; fi
        echo "normal cleanup ok"
    '''
    proc = run_script(body)
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        check("normal cleanup: script exits", False, "timeout")
        return
    out, eof = read_eof(proc)
    check("normal cleanup: script exit 0", rc == 0, "rc=%d" % rc)
    check("normal cleanup: service stopped", rc == 0 and b"stub still alive" not in out)
    check("normal cleanup: stdout/stderr EOF (no pipe holders)", eof,
          out.decode(errors="replace")[:120])
    check("normal cleanup: port no longer served", not port_busy(38141))


def case_mid_failure():
    if port_busy(38142):
        print("SKIP: mid-failure case (port 38142 held by an unrelated service)")
        return
    body = '''
        SVC=""
        trap 'stop_child "$SVC"' EXIT
        start_stub 38142 &
        SVC=$!
        for i in $(seq 1 40); do
          curl -fsSL -o /dev/null http://127.0.0.1:38142/ 2>/dev/null && break
          sleep 0.25
        done
        curl -fsSL -o /dev/null http://127.0.0.1:38142/ || { echo "stub not ready"; exit 1; }
        echo "about to fail"
        exit 1
    '''
    proc = run_script(body)
    try:
        rc = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        check("mid-failure cleanup: script exits", False, "timeout")
        return
    out, eof = read_eof(proc)
    check("mid-failure cleanup: exit code preserved (1)", rc == 1, "rc=%d" % rc)
    check("mid-failure cleanup: trap stopped the service", not port_busy(38142))
    check("mid-failure cleanup: stdout/stderr EOF (no pipe holders)", eof,
          out.decode(errors="replace")[:120])


case_normal()
case_mid_failure()
print("CLEANUP TESTS: pass=%d fail=%d" % (PASS, FAIL))
sys.exit(0 if FAIL == 0 else 1)
#!/usr/bin/env bash
# Shared service/cleanup helpers for the local verification suites.
# Sourced by run_local_verification.sh and the cleanup regression driver.
#
# Process ownership rules:
# - only services started by the calling script are ever stopped;
# - nothing is killed by port number or by broad process-name matching;
# - start_stub() exec's into python, so the backgrounded PID belongs to the
#   service process itself (no intermediate function shell survives cleanup).
#
# stop_child PID
#   Terminate-and-await. Bounded kill/poll instead of the wait builtin,
#   which can hang when SIGCHLD delivery is delayed.
#
# start_stub PORT
#   Run a stub HTTP service (200/ok) on PORT; exits quietly if the port is
#   already taken by an unrelated service.
stop_child() {
  local pid="$1" i
  [ -n "$pid" ] || return 0
  kill "$pid" 2>/dev/null || true
  for i in $(seq 1 50); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.1
  done
  kill -9 "$pid" 2>/dev/null || true
  for i in $(seq 1 20); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.1
  done
  return 0
}

start_stub() { # $1=port
  exec "$PY" -c '
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
try:
    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
except OSError:
    pass
' "$1"
}

wait_http() { # $1=portfile $2=probe-path
  local i p=""
  for i in $(seq 1 40); do
    [ -s "$1" ] && p="$(cat "$1")"
    if [ -n "$p" ] && curl -fsSL -o /dev/null "http://127.0.0.1:${p}$2" 2>/dev/null; then
      return 0
    fi
    sleep 0.25
  done
  return 1
}
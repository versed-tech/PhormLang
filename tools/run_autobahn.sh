#!/usr/bin/env bash
# run_autobahn.sh -- the Autobahn WebSocket test suite against Phorm on Linux, in Docker: the
# Linux counterpart of run_autobahn_server.bat and run_autobahn_client.bat.
#
#   tools/run_autobahn.sh server|client
#
#   server  Autobahn's fuzzingclient drives scripts/ws_echo_server.phorm (Phorm as the server).
#   client  Autobahn's fuzzingserver is driven by scripts/autobahn_client.phorm (Phorm as the
#           client).
#
# Both run the 301 RFC 6455 cases (1.* to 10.*) and permessage-deflate's 216 (12.*, 13.*), with the
# same specs and the same two patched suite files the .bat files mount (tools/case12_x_x.py: a
# per-case timeout for 12.*, PHORM_AUTOBAHN_CASE_TIMEOUT, default 30 s; tools/fuzzing.py: each
# case's report written as it finishes). The container shares the host's network, so the suite
# reaches the server, and the server the suite, on 127.0.0.1:9001 with no proxy between.
#
# The counts come from tools/autobahn_summary.phorm reading the report's index.json; its last line
# is the verdict and its exit code this script's. Outputs, under trace/:
#   autobahn-<mode>/index.html          the suite's report
#   autobahn-<mode>.phorm.log           the Phorm side's output
#   autobahn-<mode>.wstest.log          the suite's output
#
# Requires: docker, and a built phorm (PHORM_BIN, else build/phorm under the tree). The suite's
# case timeout for 12.* is PHORM_AUTOBAHN_CASE_TIMEOUT (seconds, default 30), as for the .bat files.
set -u
MODE="${1:-}"
case "$MODE" in
    server|client) ;;
    *) echo "usage: tools/run_autobahn.sh server|client" >&2; exit 2 ;;
esac
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PHORM="${PHORM_BIN:-$ROOT/build/phorm}"
CASE_TIMEOUT="${PHORM_AUTOBAHN_CASE_TIMEOUT:-30}"
# phorm reads every PHORM_* variable as one of its flags and refuses a name it does not know,
# so these two, this script's and the suite's, are read here and kept out of its environment.
unset PHORM_BIN PHORM_AUTOBAHN_CASE_TIMEOUT
[[ -x "$PHORM" ]] || { echo "run_autobahn: no phorm at $PHORM (set PHORM_BIN)" >&2; exit 2; }
command -v docker >/dev/null || { echo "run_autobahn: docker is not installed" >&2; exit 2; }
IMAGE=crossbario/autobahn-testsuite
TRACE="$ROOT/trace"
REPORT="$TRACE/autobahn-$MODE"
PHORM_LOG="$TRACE/autobahn-$MODE.phorm.log"
WSTEST_LOG="$TRACE/autobahn-$MODE.wstest.log"
mkdir -p "$TRACE"
rm -rf "$REPORT"
mkdir -p "$REPORT"
export PHORM_MODULES_PATH="$ROOT/scripts/modules"
# The byte-level hot paths need native code: interpreted, the fragmented 9.* cases outrun the
# suite's per-case budget.
export PHORM_JIT=1
# As the invoking user, so the report is not root's.
# PYTHONUNBUFFERED: without a terminal the suite's output is buffered, and a container that is
# stopped or fails leaves nothing in its log.
DOCKER=(docker run --rm --network host --user "$(id -u):$(id -g)" -e PYTHONUNBUFFERED=1
        -v "$REPORT:/reports"
        -v "$ROOT/tools/fuzzing.py:/opt/pypy/site-packages/autobahntestsuite/fuzzing.py:ro")

wait_for() {   # wait_for SECONDS CHECK... : true once CHECK succeeds
    local n=$(( $1 * 10 )); shift
    for ((i = 0; i < n; i++)); do "$@" && return 0; sleep 0.1; done
    return 1
}
port_open() { (exec 3<>/dev/tcp/127.0.0.1/9001) 2>/dev/null; }

if [[ "$MODE" == server ]]; then
    PHORM_AUTO_SHUTDOWN_SEC=900 "$PHORM" "$ROOT/scripts/ws_echo_server.phorm" > "$PHORM_LOG" 2>&1 &
    SERVER=$!
    if ! wait_for 10 grep -q "listening on ws://127.0.0.1:9001/" "$PHORM_LOG"; then
        echo "run_autobahn: the echo server did not start (see $PHORM_LOG)" >&2
        kill "$SERVER" 2>/dev/null; exit 1
    fi
    echo "run_autobahn: echo server up; the suite's fuzzingclient runs (several minutes)"
    # The spec names host.docker.internal, Docker Desktop's name for the host; here the host's
    # network is the container's, so it is 127.0.0.1.
    "${DOCKER[@]}" --add-host host.docker.internal:127.0.0.1 -e PHORM_AUTOBAHN_CASE_TIMEOUT="$CASE_TIMEOUT" \
        -v "$ROOT/tools/autobahn_fuzzingclient.json:/spec.json:ro" \
        -v "$ROOT/tools/case12_x_x.py:/opt/pypy/site-packages/autobahntestsuite/case/case12_x_x.py:ro" \
        "$IMAGE" wstest -m fuzzingclient -s /spec.json > "$WSTEST_LOG" 2>&1
    echo "run_autobahn: suite exit $?"
    (exec 3<>/dev/tcp/127.0.0.1/9001 && printf 'GET /quit HTTP/1.1\r\nHost: x\r\n\r\n' >&3) 2>/dev/null
    wait_for 10 bash -c "! kill -0 $SERVER 2>/dev/null" || kill "$SERVER" 2>/dev/null
else
    docker rm -f autobahn_fs >/dev/null 2>&1
    "${DOCKER[@]}" -d --name autobahn_fs \
        -v "$ROOT/tools/autobahn_fuzzingserver.json:/spec.json:ro" \
        "$IMAGE" wstest -m fuzzingserver -s /spec.json > "$WSTEST_LOG" 2>&1
    if ! wait_for 30 port_open; then
        echo "run_autobahn: the suite's fuzzingserver did not start (see $WSTEST_LOG)" >&2
        docker rm -f autobahn_fs >/dev/null 2>&1; exit 1
    fi
    echo "run_autobahn: fuzzingserver up; the Phorm client runs the cases (several minutes)"
    "$PHORM" "$ROOT/scripts/autobahn_client.phorm" > "$PHORM_LOG" 2>&1
    echo "run_autobahn: client exit $?"
    docker logs autobahn_fs >> "$WSTEST_LOG" 2>&1
    docker rm -f autobahn_fs >/dev/null 2>&1
fi

echo "run_autobahn: report $REPORT/index.html"
"$PHORM" -O2 "$ROOT/tools/autobahn_summary.phorm" "$REPORT/index.json"

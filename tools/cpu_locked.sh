#!/usr/bin/env bash
# cpu_locked.sh "<what>" <command> [args...]
#
# Runs <command> holding an unpinned slot of the local-CPU lock (tools/cpu_lock.ps1), the
# way a build script and run_selftests.phorm take one: it waits while a pinned run is
# pending or running, or two other runs are going, and prints who it waits for. For the ad-hoc
# runs nothing else claims -- a conphorm sweep, a test across configs -- which otherwise land on
# top of a pinned benchmark.
#
# The lock's owner is this script's process, so the slot is released when it exits, however it
# exits. Exit code: the command's.
set -u
if [[ $# -lt 2 ]]; then
    echo "usage: cpu_locked.sh \"<what>\" <command> [args...]" >&2
    exit 2
fi
what="$1"
shift
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The owner is THIS shell. On Windows by its Windows process id, not the lock script's parent:
# MSYS runs an external command from a forked child, which exits with it, so that owner would be
# dead -- and the lock released -- the moment the acquire returned. On Linux the lock is
# tools/cpu_lock.sh, with the same flags, and the shell's own pid.
if [ -r /proc/$$/winpid ]; then
    owner="$(cat /proc/$$/winpid)"
    lock() { powershell -NoProfile -ExecutionPolicy Bypass -File "$here/cpu_lock.ps1" "$@"; }
else
    owner=$$
    lock() { bash "$here/cpu_lock.sh" "$@"; }
fi
if ! lock -Acquire unpinned -What "$what" -Owner "$owner"; then
    echo "cpu_locked: could not take the local CPU lock" >&2
    exit 1
fi
"$@"
rc=$?
lock -Release -Owner "$owner"
exit $rc

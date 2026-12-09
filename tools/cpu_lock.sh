#!/usr/bin/env bash
# cpu_lock.sh -- tools/cpu_lock.ps1 for Linux: local-CPU claims, enforced by the tools that use
# the CPU instead of by sessions messaging each other. The same flags and the same rules; a
# caller picks the script by platform.
#
#   cpu_lock.sh -Acquire unpinned -What "<run>" [-Owner PID]   block until an unpinned slot is free
#   cpu_lock.sh -Acquire pinned   -What "<run>" [-Owner PID]   block until this machine is ours alone
#   cpu_lock.sh -Release [-Owner PID]                          drop every lock the owner holds
#   cpu_lock.sh -Status                                        list the live locks
#
# THE RULES: at most TWO unpinned runs at once; a pinned run first waits for the pinned slot,
# marks it PENDING -- from then on no new run starts -- waits for the unpinned runs already going
# to finish, then runs alone.
#
# THE OWNER is the process that called this script (its parent), or -Owner. A lock is live while
# its owner is: a crashed or killed run frees its lock without a -Release. The owner's start time
# (/proc/<pid>/stat) is recorded beside its pid, so a reused pid does not keep a dead run's lock.
#
# NESTING: a run whose ANCESTOR holds a lock is part of that run and is granted at once.
#
# PHORM_CPU_LOCK=0 skips acquiring; it is almost never right.
#
# The locks live in ${XDG_CACHE_HOME:-~/.cache}/phorm/cpu-locks: per machine and per user, so
# every worktree on this machine shares them.
set -u
unpinned_slots=2
poll_seconds=2
remind_seconds=60

acquire="" release=0 status=0 what="" owner=""
while [ $# -gt 0 ]; do
    case "$1" in
        -Acquire) acquire=${2:-}; shift 2 ;;
        -Release) release=1; shift ;;
        -Status)  status=1; shift ;;
        -What)    what=${2:-}; shift 2 ;;
        -Owner)   owner=${2:-}; shift 2 ;;
        *) echo "usage: cpu_lock.sh -Acquire pinned|unpinned -What <run> | -Release | -Status" >&2; exit 2 ;;
    esac
done

lock_dir="${XDG_CACHE_HOME:-$HOME/.cache}/phorm/cpu-locks"
mkdir -p "$lock_dir"
pinned_path="$lock_dir/pinned.lock"
unpinned_paths=()
for ((i = 0; i < unpinned_slots; ++i)); do unpinned_paths+=("$lock_dir/unpinned-$i.lock"); done

# A process's start time (clock ticks since boot) and parent, from /proc/<pid>/stat; 0 when it
# is gone. The fields after the command name, which may hold spaces, are read past its last ')'.
start_of() {
    local s
    s=$(cat "/proc/$1/stat" 2>/dev/null) || { echo 0; return; }
    s=${s##*) }
    set -- $s
    echo "${20}"
}
parent_of() {
    local s
    s=$(cat "/proc/$1/stat" 2>/dev/null) || { echo 0; return; }
    s=${s##*) }
    set -- $s
    echo "$2"
}

[ -n "$owner" ] || owner=$PPID
owner_start=$(start_of "$owner")
if [ "$owner_start" = 0 ] && [ "$release" = 1 ]; then exit 0; fi
if [ "$owner_start" = 0 ] && [ "$status" = 0 ]; then echo "cpu_lock: owner process $owner is not running"; exit 1; fi

# A lock file: "pid start kind state since what". Echoes it when live; removes a dead one.
live_lock() {
    local path=$1 line pid start
    [ -f "$path" ] || return 1
    line=$(cat "$path" 2>/dev/null) || return 1
    if [ -z "$line" ]; then
        # Caught between the create and the write: give the writer a moment.
        if [ $(( $(date +%s) - $(stat -c %Y "$path" 2>/dev/null || echo 0) )) -lt 10 ]; then
            echo "-1 0 ? active 0 (being written)"; return 0
        fi
        rm -f "$path"; return 1
    fi
    read -r pid start _ <<< "$line"
    if [ "$pid" -gt 0 ] 2>/dev/null && [ "$(start_of "$pid")" = "$start" ]; then echo "$line"; return 0; fi
    rm -f "$path"
    return 1
}

is_ancestor_or_self() {
    local holder=$1 pid=$2 guard=0 parent
    while [ "$pid" -gt 0 ] && [ $guard -lt 64 ]; do
        [ "$pid" = "$holder" ] && return 0
        parent=$(parent_of "$pid")
        # A parent pid can be reused by a younger process: a real parent was started first.
        [ "$(start_of "$parent")" -gt "$(start_of "$pid")" ] 2>/dev/null && return 1
        pid=$parent
        guard=$((guard + 1))
    done
    return 1
}

describe() {
    local pid start kind state since what
    read -r pid start kind state since what <<< "$1"
    echo "$kind ($state): $what [pid $pid, since $(date -d "@$since" +%H:%M:%S 2>/dev/null || echo "$since")]"
}

# O_EXCL create (noclobber): only one creator wins.
try_create() {
    ( set -o noclobber; echo "$owner $owner_start $2 $3 $(date +%s) $what" > "$1" ) 2>/dev/null
}

all_live() {
    local p
    for p in "$pinned_path" "${unpinned_paths[@]}"; do live_lock "$p"; done
}

last_blockers="" last_said=0
say_waiting() {
    local why=$1 text="" l now
    while IFS= read -r l; do [ -n "$l" ] && text+="${text:+; }$(describe "$l")"; done <<< "$2"
    now=$(date +%s)
    if [ "$text" != "$last_blockers" ] || [ $((now - last_said)) -ge $remind_seconds ]; then
        echo "cpu_lock: waiting ($why) -- $text"
        last_blockers=$text
        last_said=$now
    fi
    sleep $poll_seconds
}

if [ "$status" = 1 ]; then
    live=$(all_live)
    [ -z "$live" ] && echo "cpu_lock: no live locks"
    while IFS= read -r l; do [ -n "$l" ] && echo "cpu_lock: $(describe "$l")"; done <<< "$live"
    exit 0
fi

if [ "$release" = 1 ]; then
    for p in "$pinned_path" "${unpinned_paths[@]}"; do
        [ -f "$p" ] || continue
        read -r pid start _ < "$p"
        if [ "$pid" = "$owner" ] && [ "$start" = "$owner_start" ]; then rm -f "$p"; fi
    done
    exit 0
fi

if [ "$acquire" != pinned ] && [ "$acquire" != unpinned ]; then
    echo "usage: cpu_lock.sh -Acquire pinned|unpinned -What <run> | -Release | -Status" >&2; exit 2
fi
if [ -z "$what" ]; then echo "cpu_lock: -Acquire needs -What, the line other sessions see" >&2; exit 2; fi
if [ "${PHORM_CPU_LOCK:-}" = 0 ]; then echo "cpu_lock: PHORM_CPU_LOCK=0 -- running WITHOUT the local CPU lock"; exit 0; fi

while IFS= read -r l; do
    [ -n "$l" ] || continue
    read -r pid _ <<< "$l"
    is_ancestor_or_self "$pid" "$owner" && exit 0
done <<< "$(all_live)"

if [ "$acquire" = unpinned ]; then
    while true; do
        if pinned=$(live_lock "$pinned_path"); then say_waiting "a pinned run is pending or running" "$pinned"; continue; fi
        for p in "${unpinned_paths[@]}"; do
            if ! live_lock "$p" > /dev/null && try_create "$p" unpinned active; then exit 0; fi
        done
        say_waiting "$unpinned_slots unpinned runs already going" "$(all_live)"
    done
fi

# Pinned: take the slot as PENDING (no new run starts past it), then let the unpinned runs
# already going drain.
until try_create "$pinned_path" pinned pending; do
    if held=$(live_lock "$pinned_path"); then say_waiting "another pinned run" "$held"; fi
done
while true; do
    running=""
    for p in "${unpinned_paths[@]}"; do
        if l=$(live_lock "$p"); then running+="$l"$'\n'; fi
    done
    [ -z "$running" ] && break
    say_waiting "pinned run PENDING, unpinned runs finishing" "$running"
done
read -r pid start kind _ since rest < "$pinned_path"
echo "$pid $start $kind active $since $rest" > "$pinned_path"
exit 0

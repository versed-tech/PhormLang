#!/usr/bin/env bash
# Sweep the actor HTTP server (bench/http/phorm_min_server.phorm) and tokio over connections x
# workers x actor-pollers on Linux, one fresh server per cell, `perf stat -p` on the server.
# docs/plans/actor_io_linux.md (private repo) reads the output.
#
#   tools/server_sweep.sh OUT CONNS WORKERS POLLERS REQUESTS
#     OUT       output file (one line per cell, appended)
#     CONNS     keep-alive connections, comma list (1,8,64)
#     WORKERS   worker counts, comma list (1,2,4,8)
#     POLLERS   actor-pollers values, comma list (0 = every parked worker polls; a value at or
#               above the worker count is the same as 0 and is skipped); "tokio" adds tokio,
#               "aot" the server's AOT image ($AOT below), "aot=NAME" the image NAME beside the
#               compiler (several, to compare builds cell by cell in one run)
#     REQUESTS  requests per route (three routes a cell)
#
# Run from the tree root under tools/cpu_lock.sh. Servers on cpus 8-11,24-27, load on
# 12-15,28-31 (beast's CCD1). Each line:
#   C=<conns> K=<pollers|tokio> W=<workers> rps=<r1>,<r2>,<r3> ucy=<> kcy=<> cs=<> taskms=<> loadms=<>
# ucy/kcy/cs are the server's totals over the three routes; taskms its CPU time (ms); loadms the
# routes' summed wall time (ms), so taskms/loadms is how many CPUs the server kept busy.
set -u
OUT=$1; CONNS=$2; WORKERS=$3; POLLERS=$4; REQ=$5
P=$HOME/phorm-build-PhormLang-alternate/phorm
TOKIO=bench/http/rust_servers/target/release/rust_tokio_server
# The server as an AOT image (every parked worker polls), built beside the compiler:
#   phorm -O2 --flag track-allocs=0 --flag aot-debug=1 --aot bench/http/phorm_min_server.phorm -o $AOT
AOT=$HOME/phorm-build-PhormLang-alternate/pmin_aot
export PHORM_CONFIG=configs/bench.conf
export PHORM_MODULES_PATH="$PWD/bench;$PWD/scripts/modules"
PORT=9106
LOG=trace/server_sweep_cell

cell() {   # conns pollers workers
    local c=$1 k=$2 w=$3
    if [ "$k" = tokio ]; then
        taskset -c 8-11,24-27 $TOKIO $PORT $w > /dev/null 2>&1 &
    elif [ "$k" = aot ]; then
        PHORM_WORKERS=$w taskset -c 8-11,24-27 $AOT $PORT 0 > /dev/null 2>&1 &
    elif [ "${k#aot=}" != "$k" ]; then
        PHORM_WORKERS=$w taskset -c 8-11,24-27 "$(dirname $P)/${k#aot=}" $PORT 0 > /dev/null 2>&1 &
    else
        PHORM_WORKERS=$w taskset -c 8-11,24-27 $P -O2 --flag track-allocs=0 --flag actor-pollers=$k \
            bench/http/phorm_min_server.phorm $PORT 0 > /dev/null 2>&1 &
    fi
    local spid=$!
    sleep 2
    perf stat -x, -e cycles:u,cycles:k,context-switches,task-clock -p $spid -o $LOG.perf &
    local ppid=$!
    taskset -c 12-15,28-31 $P -O2 bench/http/actor_io_stats_load.phorm $PORT $REQ 1 $c > $LOG.load 2>&1
    wait $spid
    wait $ppid
    local rps loadms vals
    rps=$(grep "req/s" $LOG.load | sed "s/.*, //;s/ req.s//" | paste -sd,)
    loadms=$(grep "req/s" $LOG.load | sed "s/.* in //;s/ ms.*//" | awk '{s += $1} END {printf "%.0f", s}')
    vals=$(grep -v "^#" $LOG.perf | grep -v "^$" | cut -d, -f1 | paste -sd" ")
    set -- $vals
    echo "C=$c K=$k W=$w rps=$rps ucy=${1:-?} kcy=${2:-?} cs=${3:-?} taskms=${4:-?} loadms=$loadms" >> $OUT
    if ! grep -q "req/s" $LOG.load; then cat $LOG.load >> $OUT; fi
}

for c in ${CONNS//,/ }; do
    for w in ${WORKERS//,/ }; do
        for k in ${POLLERS//,/ }; do
            if [ "$k" != tokio ] && [ "$k" != aot ] && [ "${k#aot=}" = "$k" ] && [ "$k" != 0 ] && [ "$k" -ge "$w" ]; then continue; fi
            cell $c $k $w
        done
    done
done
echo "DONE" >> $OUT

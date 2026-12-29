#!/usr/bin/env bash
# cpu_pin_watch.sh -- tools/cpu_pin_watch.ps1 for Linux: put the clock back when a pinned run dies
# without doing it itself.
#
#   cpu_pin_watch.sh OWNER CPUS HELPER
#
# bench/pipeline.phorm's powercfg_pin starts this beside every pinned run (OWNER) on Linux, in a
# session of its own, or whatever killed the run's process group would have killed it too. CPUS
# are the ones the run capped, HELPER the installed tools/phorm_cpu_cap.sh.
#
# A run that ended normally has restored its CPUs, and the helper's `restore` of a CPU that is not
# capped changes nothing. It runs under the pinned lock: a pinned run that started meanwhile may
# have capped the same CPUs, and this waits for it to finish instead of uncapping them under it.
set -u
owner=$1 cpus=$2 helper=$3
while kill -0 "$owner" 2>/dev/null; do sleep 0.5; done

capped=0
IFS=, read -ra list <<< "$cpus"
for c in "${list[@]}"; do [ -e "/run/phorm-cpu-cap/cpu$c" ] && capped=1; done
[ $capped = 1 ] || exit 0

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$here/cpu_lock.sh" -Acquire pinned -What "restoring the clock of a killed run" -Owner $$ || exit 1
sudo -n "$helper" restore "$cpus"
rc=$?
bash "$here/cpu_lock.sh" -Release -Owner $$
exit $rc

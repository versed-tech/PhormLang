#!/bin/bash
# phorm-cpu-cap -- the clock pin of a pinned timing run on Linux (bench/pipeline.phorm's
# powercfg_pin): hold the CPUs the run is pinned to, and their SMT siblings, at one fixed frequency
# well below nominal -- scaling_min_freq and scaling_max_freq both set to it -- so neither boost,
# the package power limit nor temperature moves the clock during the run, while the rest of the
# machine runs as it was. `restore` puts back each CPU's own pair.
#
#   phorm-cpu-cap cap 14 3000000    # cpu 14 and its sibling fixed at 3.0 GHz (kHz, as cpufreq)
#   phorm-cpu-cap restore 14
#
# Each CPU's prior pair is kept under /run/phorm-cpu-cap until restored, so a run that crashed
# capped is healed by the next `cap` / `restore` of that CPU, and a second `cap` never records a
# capped pair as the one to restore.
#
# Install once (root-owned, so the sudoers line cannot be widened by editing this tree):
#   sudo install -o root -g root -m 0755 tools/phorm_cpu_cap.sh /usr/local/sbin/phorm-cpu-cap
#   echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/phorm-cpu-cap" | sudo tee /etc/sudoers.d/phorm-cpu-cap
#   sudo chmod 0440 /etc/sudoers.d/phorm-cpu-cap
set -euo pipefail

action="${1:-}"
list="${2:-}"
khz="${3:-}"
if [[ "$action" != cap && "$action" != restore ]]; then
    echo "usage: phorm-cpu-cap cap CPU[,CPU...] KHZ | restore CPU[,CPU...]" >&2
    exit 2
fi
if [[ ! "$list" =~ ^[0-9]{1,3}(,[0-9]{1,3})*$ ]]; then
    echo "phorm-cpu-cap: the CPU list must be numbers separated by commas, not '$list'" >&2
    exit 2
fi
if [[ "$action" == cap && ! "$khz" =~ ^[0-9]{6,8}$ ]]; then
    echo "phorm-cpu-cap: the frequency must be kHz (e.g. 3000000), not '$khz'" >&2
    exit 2
fi

state=/run/phorm-cpu-cap
mkdir -p "$state"
chmod 0755 "$state"

# The listed CPUs and their SMT siblings: one physical core's two threads share its clock.
declare -A cpus=()
IFS=, read -ra listed <<< "$list"
for c in "${listed[@]}"; do
    sib="/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list"
    if [[ ! -r "$sib" ]]; then
        echo "phorm-cpu-cap: there is no cpu$c" >&2
        exit 3
    fi
    # thread_siblings_list is a list of ranges and numbers ("14,30" or "14-15").
    IFS=, read -ra parts < "$sib"
    for p in "${parts[@]}"; do
        if [[ "$p" == *-* ]]; then
            for ((s = ${p%-*}; s <= ${p#*-}; s++)); do cpus[$s]=1; done
        else
            cpus[$p]=1
        fi
    done
done

for c in "${!cpus[@]}"; do
    d="/sys/devices/system/cpu/cpu$c/cpufreq"
    if [[ ! -w "$d/scaling_max_freq" || ! -w "$d/scaling_min_freq" ]]; then
        echo "phorm-cpu-cap: cpu$c has no writable scaling_min_freq / scaling_max_freq ($d)" >&2
        exit 3
    fi
    if [[ "$action" == cap ]]; then
        lo=$(cat "$d/cpuinfo_min_freq")
        hi=$(cat "$d/cpuinfo_max_freq")
        if (( khz < lo || khz > hi )); then
            echo "phorm-cpu-cap: $khz kHz is outside cpu$c's range ($lo..$hi)" >&2
            exit 3
        fi
        [[ -e "$state/cpu$c" ]] || echo "$(cat "$d/scaling_min_freq") $(cat "$d/scaling_max_freq")" > "$state/cpu$c"
        # Lower the ceiling first, then raise the floor to it: min may never exceed max.
        echo "$khz" > "$d/scaling_max_freq"
        echo "$khz" > "$d/scaling_min_freq"
    elif [[ -e "$state/cpu$c" ]]; then
        read -r min max < "$state/cpu$c"
        # Raise the ceiling first, then lower the floor: min may never exceed max.
        echo "$max" > "$d/scaling_max_freq"
        echo "$min" > "$d/scaling_min_freq"
        rm -f "$state/cpu$c"
    fi
done

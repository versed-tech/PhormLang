# Restore the machine to High Performance with CPU boost ENABLED.
#
# WHY THIS EXISTS. bench/pipeline.phorm pins the clock for a measurement run: it
# clones a scheme as "PHORM-bench-pin" and sets PERFBOOSTMODE=0 so turbo cannot
# drift mid-run (an uncapped Panther Lake reads up to 219% of base, and a
# register-pure kernel turns that straight into +-9% of apparent codegen delta).
# It restores the previous scheme on the way out -- but only if it REACHES the
# way out. A bench killed with Ctrl+C, a crash, or a closed terminal leaves the
# machine on the pin scheme with turbo OFF, and everything measured afterwards is
# quietly slow. tools\cpu_pin_watch.ps1, started beside every pinned run, puts the
# clock back then; this is the manual undo for when it could not.
#
# Symptom that you need this: the active scheme is "PHORM-bench-pin" rather than
# your own, or wall-clock numbers are uniformly worse than the results DB for the
# same commit.
#
# Usage:   powershell -ExecutionPolicy Bypass -File tools\cpu_perf_restore.ps1
#          powershell ... -File tools\cpu_perf_restore.ps1 -Check   (report only)
#
# Setting the value indexes may require an elevated shell; activating a scheme
# usually does not. The script says which half failed rather than reporting
# success it did not achieve.

param([switch]$Check)

$HighPerf = '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c'   # SCHEME_MIN, "High performance"
$BoostAggressive = 2                                  # 0=disabled 1=enabled 2=aggressive

# /qh, not /query: where PERFBOOSTMODE is a hidden setting (the HP), /query leaves it out.
function Get-BoostIndexes([string]$scheme) {
    $q = powercfg /qh $scheme SUB_PROCESSOR PERFBOOSTMODE 2>$null
    $ac = $q | Select-String 'Current AC Power Setting Index:\s*0x([0-9a-f]+)'
    $dc = $q | Select-String 'Current DC Power Setting Index:\s*0x([0-9a-f]+)'
    if (-not $ac -or -not $dc) { return @{ AC = '(not listed)'; DC = '(not listed)' } }
    return @{ AC = '0x' + $ac.Matches[0].Groups[1].Value; DC = '0x' + $dc.Matches[0].Groups[1].Value }
}

Write-Output "before: $(powercfg /getactivescheme)"
$b = Get-BoostIndexes $HighPerf
Write-Output "        High Performance boost: AC=$($b.AC) DC=$($b.DC)"

if ($Check) {
    # A pin scheme left behind is worth naming even in report-only mode: it is
    # the thing that will re-disable boost the next time it is activated.
    $leftovers = (powercfg /list) | Select-String 'PHORM-bench-pin'
    if ($leftovers) { Write-Output "note: a PHORM-bench-pin scheme still exists:`n$leftovers" }
    exit 0
}

powercfg /setacvalueindex $HighPerf SUB_PROCESSOR PERFBOOSTMODE $BoostAggressive
$okAc = $?
powercfg /setdcvalueindex $HighPerf SUB_PROCESSOR PERFBOOSTMODE $BoostAggressive
$okDc = $?
powercfg /setactive $HighPerf
$okActive = $?

if (-not ($okAc -and $okDc)) {
    Write-Output "WARNING: could not write the boost setting (needs an elevated shell?)."
}
if (-not $okActive) {
    Write-Output "WARNING: could not activate High Performance."
}

Write-Output "after:  $(powercfg /getactivescheme)"
$a = Get-BoostIndexes $HighPerf
Write-Output "        High Performance boost: AC=$($a.AC) DC=$($a.DC)   (want 0x2)"

# Verify against the HARDWARE, not just the setting: a policy of "aggressive"
# still reads back as aggressive on a machine whose turbo is disabled in
# firmware, so the setting alone is not evidence. % of base > 100 under load is.
$p = (Get-Counter '\Processor Information(_Total)\% Processor Performance' -ErrorAction SilentlyContinue)
if ($p) {
    $pct = [math]::Round($p.CounterSamples[0].CookedValue, 1)
    Write-Output "        measured: $pct% of base clock (idle reads near 100; >100 under load = turbo live)"
}

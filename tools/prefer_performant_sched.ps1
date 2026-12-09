# Prefer performant cores for heterogenous (P+E) CPUs.
#
# WHY THIS EXISTS. On hybrid Intel/AMD CPUs, Windows SCHEDPOLICY /
# SHORTSCHEDPOLICY default to Automatic (5). Work started over OpenSSH often
# looks "background" and lands on E-cores at low clocks; the same clean build
# started in a local interactive console uses P-cores and finishes much faster
# (measured on an i7-12650H gate laptop: ~7 min over SSH vs ~2 min local).
# Setting Prefer performant (2) closed that gap.
#
# This is independent of High Performance + turbo restore
# (tools\cpu_perf_restore.ps1). Run both on a hybrid SSH gate box.
#
# Values (SCHEDPOLICY / SHORTSCHEDPOLICY):
#   0 = All processors
#   1 = Performant processors only
#   2 = Prefer performant processors   <-- this script
#   3 = Efficient processors only
#   4 = Prefer efficient processors
#   5 = Automatic                      <-- Windows default that hurt SSH
#
# Usage:   powershell -ExecutionPolicy Bypass -File tools\prefer_performant_sched.ps1
#          powershell ... -File tools\prefer_performant_sched.ps1 -Check
#
# Writing the indexes usually needs an elevated shell; -Check does not.

param([switch]$Check)

function Get-ActiveSchemeGuid {
    $line = powercfg /getactivescheme
    $m = [regex]::Match("$line", 'GUID:\s*([0-9a-fA-F-]+)')
    if (-not $m.Success) { throw "could not parse active scheme from: $line" }
    return $m.Groups[1].Value
}

# Both policies are HIDDEN settings, and `powercfg /query` prints nothing at all
# for a hidden setting in an unelevated shell -- so parsing its output would report
# empty indexes on a correctly-set box, and a gate invoked over SSH is unelevated by
# construction. The registry key backing the scheme reads
# fine unelevated, so -Check works wherever the gate runs.
$SubProcessor = '54533251-82be-4824-96c1-47b60b740d00'
$SettingGuids = @{
    SCHEDPOLICY      = '93b8b6dc-0698-4d1c-9ee4-0644e900c85d'
    SHORTSCHEDPOLICY = 'bae08b81-2d5e-4688-ad6a-13243356654b'
}

function Get-SchedIndexes([string]$scheme, [string]$setting) {
    $guid = $SettingGuids[$setting]
    if (-not $guid) { throw "unknown SUB_PROCESSOR setting: $setting" }
    $key = "HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes\$scheme\$SubProcessor\$guid"
    if (-not (Test-Path $key)) { return @{ AC = $null; DC = $null } }
    $v = Get-ItemProperty -Path $key
    return @{ AC = $v.ACSettingIndex; DC = $v.DCSettingIndex }
}

# No key means the scheme never overrode the setting, so it runs at the Windows
# default (Automatic) -- say so, rather than printing an empty field that reads
# like a failed query.
function Format-SchedIndex($value) {
    if ($null -eq $value) { return 'unset(Automatic)' }
    return "$value"
}

$PreferPerformant = 2
$scheme = Get-ActiveSchemeGuid

Write-Output "before: $(powercfg /getactivescheme)"
$long = Get-SchedIndexes $scheme SCHEDPOLICY
$short = Get-SchedIndexes $scheme SHORTSCHEDPOLICY
Write-Output "        SCHEDPOLICY      AC=$(Format-SchedIndex $long.AC) DC=$(Format-SchedIndex $long.DC)"
Write-Output "        SHORTSCHEDPOLICY AC=$(Format-SchedIndex $short.AC) DC=$(Format-SchedIndex $short.DC)"

if ($Check) {
    if ($long.AC -ne $PreferPerformant -or $long.DC -ne $PreferPerformant -or
        $short.AC -ne $PreferPerformant -or $short.DC -ne $PreferPerformant) {
        Write-Output "note: want $PreferPerformant (Prefer performant) on all four; SSH builds on hybrid CPUs may be slow."
        exit 1
    }
    Write-Output "ok: Prefer performant on AC+DC for both policies."
    exit 0
}

powercfg /setacvalueindex $scheme SUB_PROCESSOR SCHEDPOLICY $PreferPerformant
$ok1 = $?
powercfg /setdcvalueindex $scheme SUB_PROCESSOR SCHEDPOLICY $PreferPerformant
$ok2 = $?
powercfg /setacvalueindex $scheme SUB_PROCESSOR SHORTSCHEDPOLICY $PreferPerformant
$ok3 = $?
powercfg /setdcvalueindex $scheme SUB_PROCESSOR SHORTSCHEDPOLICY $PreferPerformant
$ok4 = $?
powercfg /setactive $scheme
$okActive = $?

if (-not ($ok1 -and $ok2 -and $ok3 -and $ok4)) {
    Write-Output "WARNING: could not write scheduling policy (needs an elevated shell?)."
}
if (-not $okActive) {
    Write-Output "WARNING: could not re-activate the scheme."
}

Write-Output "after:  $(powercfg /getactivescheme)"
$long2 = Get-SchedIndexes $scheme SCHEDPOLICY
$short2 = Get-SchedIndexes $scheme SHORTSCHEDPOLICY
Write-Output "        SCHEDPOLICY      AC=$(Format-SchedIndex $long2.AC) DC=$(Format-SchedIndex $long2.DC)   (want $PreferPerformant)"
Write-Output "        SHORTSCHEDPOLICY AC=$(Format-SchedIndex $short2.AC) DC=$(Format-SchedIndex $short2.DC)   (want $PreferPerformant)"

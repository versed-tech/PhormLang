# cpu_lock.ps1 -- local-CPU claims, enforced by the tools that use the CPU instead of by
# sessions messaging each other.
#
#   cpu_lock.ps1 -Acquire unpinned -What "<run>"   block until an unpinned slot is free
#   cpu_lock.ps1 -Acquire pinned   -What "<run>"   block until this machine is ours alone
#   cpu_lock.ps1 -Release                          drop every lock the owner holds
#   cpu_lock.ps1 -Status                           list the live locks
#
# THE RULES: at most TWO unpinned runs at once; a pinned run first
# waits for the pinned slot, marks it PENDING -- from then on no new run starts -- waits
# for the unpinned runs already going to finish, then runs alone.
#
# THE OWNER is the process that called this script (its parent), or -Owner. A lock is
# live while its owner is: a crashed or killed run frees its lock without a -Release,
# which is what lets a Phorm driver take one and simply exit. The owner's start time is
# recorded beside its pid, so a reused pid does not keep a dead run's lock alive.
#
# NESTING: a run whose ANCESTOR holds a lock is part of that run (a build script
# starting run_selftests, a pinned bench spawning a sweep) and is granted at once.
# Without this the child would wait on its own parent forever.
#
# PHORM_CPU_LOCK=0 skips acquiring, like PHORM_GATE_NO_LOCK for a remote runner; it is
# almost never right.
#
# The locks live in %LOCALAPPDATA%\phorm\cpu-locks: per machine and per user, so every
# worktree on this box shares them, and a remote runner has its own.

param(
    [ValidateSet('pinned', 'unpinned')][string]$Acquire,
    [switch]$Release,
    [switch]$Status,
    [string]$What,
    [int]$Owner
)

$ErrorActionPreference = 'Stop'
$UnpinnedSlots = 2
$PollSeconds = 2
$RemindSeconds = 60

$LockDir = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'phorm\cpu-locks'
[void][IO.Directory]::CreateDirectory($LockDir)
$PinnedPath = Join-Path $LockDir 'pinned.lock'
$UnpinnedPaths = @(0..($UnpinnedSlots - 1) | ForEach-Object { Join-Path $LockDir "unpinned-$_.lock" })

# Every process's parent and start time, read once per call: ancestry and liveness are
# both questions about this table.
$Procs = @{}
foreach ($p in Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId, CreationDate) {
    $Procs[[int]$p.ProcessId] = $p
}

function StartTicks([int]$procId) {
    $p = $Procs[$procId]
    if ($null -eq $p -or $null -eq $p.CreationDate) { return [long]0 }
    return $p.CreationDate.ToUniversalTime().Ticks
}

if (-not $Owner) { $Owner = [int]$Procs[$PID].ParentProcessId }
$OwnerStart = StartTicks $Owner
# Releasing for a gone owner has nothing to do: its locks are already dead.
if ($OwnerStart -eq 0 -and $Release) { exit 0 }
if ($OwnerStart -eq 0 -and -not $Status) { Write-Host "cpu_lock: owner process $Owner is not running"; exit 1 }

function ReadLock([string]$path) {
    $raw = ''
    try { $raw = [IO.File]::ReadAllText($path) }
    catch [System.IO.FileNotFoundException] { return $null }
    catch [System.IO.IOException] { }   # held open by its writer: decided by age below
    if ($raw) {
        $parsed = $null
        try { $parsed = $raw | ConvertFrom-Json } catch [System.ArgumentException] { }
        if ($null -ne $parsed) { return $parsed }
    }
    # Empty, unparsable or still open: caught between CreateNew and the write. Give the
    # writer a moment; after that it is the wreck of a writer that died, and reapable.
    $age = ([DateTime]::UtcNow - [IO.File]::GetLastWriteTimeUtc($path)).TotalSeconds
    if ($age -lt 10) { return [pscustomobject]@{ pid = -1; start = 0; kind = '?'; what = '(being written)'; state = 'active'; since = 0 } }
    return [pscustomobject]@{ pid = 0; start = 0; kind = '?'; what = '(unreadable)'; state = 'active'; since = 0 }
}

function IsLive($lock) {
    if ($null -eq $lock) { return $false }
    if ($lock.pid -eq -1) { return $true }
    return ($lock.pid -gt 0) -and ((StartTicks $lock.pid) -eq [long]$lock.start)
}

# A lock whose owner is gone is removed. Two reapers can race on one file; the loser's
# Remove-Item finds nothing, which is fine.
function LiveLock([string]$path) {
    $lock = ReadLock $path
    if ($null -eq $lock) { return $null }
    if (IsLive $lock) { return $lock }
    Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
    return $null
}

function IsAncestorOrSelf([int]$holder, [int]$procId) {
    $guard = 0
    while ($procId -gt 0 -and $guard -lt 64) {
        if ($procId -eq $holder) { return $true }
        $p = $Procs[$procId]
        if ($null -eq $p) { return $false }
        $parent = [int]$p.ParentProcessId
        # A parent pid can outlive its process and be reused by a younger one: a real
        # parent was created before its child.
        if ((StartTicks $parent) -gt (StartTicks $procId)) { return $false }
        $procId = $parent
        ++$guard
    }
    return $false
}

function Describe($lock) {
    $since = [DateTime]::new([long]$lock.since, [DateTimeKind]::Utc).ToLocalTime().ToString('HH:mm:ss')
    return "$($lock.kind) ($($lock.state)): $($lock.what) [pid $($lock.pid), since $since]"
}

function TryCreate([string]$path, [string]$kind, [string]$state) {
    $body = [pscustomobject]@{
        pid = $Owner; start = $OwnerStart; kind = $kind; what = $What; state = $state
        since = [DateTime]::UtcNow.Ticks
    } | ConvertTo-Json -Compress
    try {
        $fs = [IO.File]::Open($path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    } catch [System.IO.IOException] { return $false }
    $bytes = [Text.Encoding]::ASCII.GetBytes($body)
    $fs.Write($bytes, 0, $bytes.Length)
    $fs.Close()
    return $true
}

function AllLive() {
    $out = @()
    foreach ($path in @($PinnedPath) + $UnpinnedPaths) {
        $lock = LiveLock $path
        if ($null -ne $lock) { $out += $lock }
    }
    return $out
}

# Wait with a message when the blockers change, and every $RemindSeconds while they do not.
$script:lastBlockers = ''
$script:lastSaid = [DateTime]::MinValue
function SayWaiting([string]$why, $blockers) {
    $text = ($blockers | ForEach-Object { Describe $_ }) -join '; '
    $now = Get-Date
    if ($text -ne $script:lastBlockers -or ($now - $script:lastSaid).TotalSeconds -ge $RemindSeconds) {
        Write-Host "cpu_lock: waiting ($why) -- $text"
        $script:lastBlockers = $text
        $script:lastSaid = $now
    }
    Start-Sleep -Seconds $PollSeconds
    # The table is a snapshot; a waiter has to see the runs that ended meanwhile.
    $script:Procs = @{}
    foreach ($p in Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId, CreationDate) {
        $script:Procs[[int]$p.ProcessId] = $p
    }
}

if ($Status) {
    $live = AllLive
    if ($live.Count -eq 0) { Write-Host 'cpu_lock: no live locks' }
    foreach ($l in $live) { Write-Host ('cpu_lock: ' + (Describe $l)) }
    exit 0
}

if ($Release) {
    foreach ($path in @($PinnedPath) + $UnpinnedPaths) {
        $lock = ReadLock $path
        if ($null -ne $lock -and $lock.pid -eq $Owner -and [long]$lock.start -eq $OwnerStart) {
            Remove-Item -LiteralPath $path -Force
        }
    }
    exit 0
}

if (-not $Acquire) { Write-Host 'usage: cpu_lock.ps1 -Acquire pinned|unpinned -What <run> | -Release | -Status'; exit 2 }
if (-not $What) { Write-Host 'cpu_lock: -Acquire needs -What, the line other sessions see'; exit 2 }
if ($env:PHORM_CPU_LOCK -eq '0') { Write-Host 'cpu_lock: PHORM_CPU_LOCK=0 -- running WITHOUT the local CPU lock'; exit 0 }

foreach ($lock in AllLive) {
    if (IsAncestorOrSelf $lock.pid $Owner) { exit 0 }
}

if ($Acquire -eq 'unpinned') {
    while ($true) {
        $pinned = LiveLock $PinnedPath
        if ($null -ne $pinned) { SayWaiting 'a pinned run is pending or running' @($pinned); continue }
        foreach ($path in $UnpinnedPaths) {
            if ($null -eq (LiveLock $path) -and (TryCreate $path 'unpinned' 'active')) { exit 0 }
        }
        SayWaiting "$UnpinnedSlots unpinned runs already going" (AllLive)
    }
}

# Pinned: take the slot as PENDING (no new run starts past it), then let the unpinned
# runs already going drain.
while (-not (TryCreate $PinnedPath 'pinned' 'pending')) {
    $held = LiveLock $PinnedPath
    if ($null -ne $held) { SayWaiting 'another pinned run' @($held) }
}
while ($true) {
    $running = @($UnpinnedPaths | ForEach-Object { LiveLock $_ } | Where-Object { $null -ne $_ })
    if ($running.Count -eq 0) { break }
    SayWaiting 'pinned run PENDING, unpinned runs finishing' $running
}
$active = ReadLock $PinnedPath
$active.state = 'active'
[IO.File]::WriteAllText($PinnedPath, ($active | ConvertTo-Json -Compress), [Text.Encoding]::ASCII)
exit 0

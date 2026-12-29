# cpu_pin_watch.ps1 -- put the clock back when a pinned run dies without doing it itself.
#
#   cpu_pin_watch.ps1 -Owner PID -Pin GUID -Original GUID
#
# bench/pipeline.phorm's powercfg_pin starts this beside every pinned run on Windows
# (tools/cpu_pin_watch.sh is the one for Linux). It waits for the run (-Owner) to end. A run that
# ended normally has restored the scheme -Original and deleted its pin -Pin, and nothing is left
# to do. A run that was killed has done neither: the machine would stay without turbo until the
# next pinned run, so this does both.
#
# It is started through WMI, outside the run's process tree, or whatever killed the tree would
# have killed it too.

param(
    [Parameter(Mandatory = $true)][int]$Owner,
    [Parameter(Mandatory = $true)][string]$Pin,
    [Parameter(Mandatory = $true)][string]$Original
)

try { (Get-Process -Id $Owner -ErrorAction Stop).WaitForExit() }
catch [Microsoft.PowerShell.Commands.ProcessCommandException] { }   # already gone

# The pin is named by its own GUID, so a later run's pin is never taken for this one.
if (-not ((powercfg /list) -match $Pin)) { exit 0 }
if ((powercfg /getactivescheme) -match $Pin) { powercfg /setactive $Original }
powercfg /delete $Pin
exit $LASTEXITCODE

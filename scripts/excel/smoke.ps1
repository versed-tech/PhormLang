# smoke.ps1 -- the Phorm add-in in Excel, checked by phormxl_checks.xlsx.
#
#   powershell -File scripts\excel\smoke.ps1 <path\to\phormxl.xll>
#
# Build the add-in first (scripts/excel/phormxl.phorm says how). Needs 64-bit Excel. The
# workbook holds the checks (xll_book.ps1 says how one reads); edit them in Excel. Exits 0 when
# every check holds, 1 otherwise.

param([Parameter(Mandatory = $true)][string]$Xll)

$ErrorActionPreference = 'Stop'
$xllPath = (Resolve-Path $Xll).Path
. (Join-Path $PSScriptRoot 'xll_book.ps1')

# The add-in's close handler appends to this file when it exists: how Excel's own call of
# xlAutoClose, at the end of the session, is seen after Excel has gone.
$closeLog = "$xllPath.close-log"
Set-Content -Path $closeLog -Value '' -NoNewline

# Volatile: recomputed on every recalculation, so the count rises between two.
$recalcs = {
    param($excel, $wb)
    $sheets = $wb.Worksheets
    $sheet = $sheets.Item(1)
    $cell = $sheet.Range('R1')
    $cell.Formula = '=PHORM.RECALCS()'
    $excel.CalculateFull()
    $first = $cell.Value2
    $excel.CalculateFull()
    $second = $cell.Value2
    # Excel exits after Quit only once nothing holds one of its objects.
    Close-XlObject $cell
    Close-XlObject $sheet
    Close-XlObject $sheets
    if ($second -gt $first) {
        Write-Host "ok    =PHORM.RECALCS() rose from $first to $second"
        return 0
    }
    Write-Host "FAIL  =PHORM.RECALCS() went from $first to $second, expected it to rise"
    return 1
}

$failed = Invoke-XllBook -Xll $xllPath -Book (Join-Path $PSScriptRoot 'phormxl_checks.xlsx') `
                         -Ready 'NOT(ISERROR(PHORM.OPENED()))' -Session $recalcs

# Excel's own xlAutoClose: the handler appended to the log as Excel ended the session.
$deadline = (Get-Date).AddSeconds(30)
while ((Get-Date) -lt $deadline -and -not (Get-Content $closeLog -Raw)) { Start-Sleep -Milliseconds 250 }
$logged = Get-Content $closeLog -Raw
Remove-Item $closeLog
if ($logged -eq "closed`n") {
    Write-Output "ok    Excel called xlAutoClose as the session ended"
} else {
    Write-Output "FAIL  the close log holds '$logged' after Excel quit, expected one 'closed' line"
    $failed++
}

# The optional callbacks, called as Excel would call them -- from a C caller in this process,
# because making Excel call xlAutoAdd / xlAutoRemove means installing the add-in through the
# Add-ins dialog, which changes the user's Excel settings. Each handler counts its calls.
$native = @"
using System.Runtime.InteropServices;
public static class PhormXll {
    [DllImport(@"$xllPath")] public static extern int xlAutoAdd();
    [DllImport(@"$xllPath")] public static extern int xlAutoRemove();
    [DllImport(@"$xllPath")] public static extern int xlAutoClose();
    [DllImport(@"$xllPath")] public static extern int xlf_callbacks();
}
"@
Add-Type -TypeDefinition $native
# The counts before the calls: the add-in stays loaded in this process, so a second run of this
# script in the same PowerShell finds the first run's.
$before = [PhormXll]::xlf_callbacks()
$returns = @([PhormXll]::xlAutoAdd(), [PhormXll]::xlAutoRemove(), [PhormXll]::xlAutoClose())
$counts = [PhormXll]::xlf_callbacks() - $before
if (($returns -join ',') -eq '1,1,1' -and $counts -eq 111) {
    Write-Output "ok    xlAutoAdd, xlAutoRemove, xlAutoClose each ran their handler once ($counts)"
} else {
    Write-Output "FAIL  callbacks returned $($returns -join ','), handlers counted $counts, expected 1,1,1 and 111"
    $failed++
}

if ($failed -ne 0) { exit 1 }
exit 0

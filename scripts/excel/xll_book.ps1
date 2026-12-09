# xll_book.ps1 -- check an Excel add-in against a test workbook.
#
# Dot-source it, then call Invoke-XllBook:
#
#   . scripts\excel\xll_book.ps1
#   $failed = Invoke-XllBook -Xll addin.xll -Book checks.xlsx -Ready 'NOT(ISERROR(MY.FUNC()))'
#
# The workbook is the test. On every sheet, a row whose column O holds a formula is a check:
# the formula under test in A, the expected value in M, a tolerance in N (blank: equal), the
# check itself in O (TRUE when it holds) and a note in P; the data the formulas use sits in
# the cells beside them. Edit checks in Excel.
#
# Excel is started on the add-in and the workbook (`excel /x /r addin.xll book.xlsx`: an
# instance of its own, the workbook read-only) and reached through its workbook window, never
# through COM activation, which would start a second Excel without the add-in. The window and
# then `-Ready`, a formula that is TRUE once the add-in's functions are registered, are waited
# for (`-ReadySeconds` for both; an add-in with a slow open handler delays the window too).
# The workbook is then recalculated
# in full and each check printed as an `ok` or `FAIL` line (Write-Host, so the function's output
# is only its count). `-Session`, run with the application and the workbook before Excel closes,
# is for checks that are not one formula (a volatile function's recalculation); it prints its
# own lines the same way and returns its failure count. Excel quits without saving. Needs
# 64-bit Excel for a 64-bit add-in.

Add-Type @'
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class XlBookWindow {
    delegate bool EnumProc(IntPtr hwnd, IntPtr lParam);
    [DllImport("user32.dll")] static extern bool EnumWindows(EnumProc f, IntPtr lParam);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassName(IntPtr hwnd, StringBuilder name, int size);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern IntPtr FindWindowEx(IntPtr parent, IntPtr after, string cls, string title);
    [DllImport("oleacc.dll")] static extern int AccessibleObjectFromWindow(IntPtr hwnd, uint id, ref Guid iid,
        [MarshalAs(UnmanagedType.IDispatch)] out object obj);

    [DllImport("user32.dll")] static extern bool PostMessage(IntPtr hwnd, uint msg, IntPtr wParam, IntPtr lParam);

    // Process `pid`'s main window (XLMAIN), or zero.
    static IntPtr MainOf(int pid) {
        IntPtr main = IntPtr.Zero;
        EnumWindows((h, l) => {
            uint owner;
            GetWindowThreadProcessId(h, out owner);
            var cls = new StringBuilder(64);
            GetClassName(h, cls, cls.Capacity);
            if (owner == (uint)pid && cls.ToString() == "XLMAIN") { main = h; return false; }
            return true;
        }, IntPtr.Zero);
        return main;
    }

    // Asks process `pid`'s Excel to close, as its window's close button does (WM_CLOSE).
    public static bool Close(int pid) {
        IntPtr main = MainOf(pid);
        const uint WM_CLOSE = 0x0010;
        return main != IntPtr.Zero && PostMessage(main, WM_CLOSE, IntPtr.Zero, IntPtr.Zero);
    }

    // The Window object of process `pid`'s first workbook window (XLMAIN > XLDESK > EXCEL7),
    // or null while it has none.
    public static object Of(int pid) {
        IntPtr main = MainOf(pid);
        if (main == IntPtr.Zero) return null;
        IntPtr desk = FindWindowEx(main, IntPtr.Zero, "XLDESK", null);
        IntPtr book = desk == IntPtr.Zero ? IntPtr.Zero : FindWindowEx(desk, IntPtr.Zero, "EXCEL7", null);
        if (book == IntPtr.Zero) return null;
        Guid dispatch = new Guid("00020400-0000-0000-C000-000000000046");
        object window;
        const uint OBJID_NATIVEOM = 0xFFFFFFF0;
        return AccessibleObjectFromWindow(book, OBJID_NATIVEOM, ref dispatch, out window) == 0 ? window : null;
    }
}
'@

# Every reference to it, not one: PowerShell's COM adapter can hold more than one.
function Close-XlObject($com) {
    if ($com) { [void][Runtime.InteropServices.Marshal]::FinalReleaseComObject($com) }
}

# Cell (i, j) of a range's value grid, 1-based as Excel hands it over; nothing past its edge.
function Get-XlCell($grid, [int]$i, [int]$j) {
    if ($j -lt 1 -or $i -gt $grid.GetUpperBound(0) -or $j -gt $grid.GetUpperBound(1)) { return $null }
    return $grid[$i, $j]
}

# A value as a cell shows it: Value2 hands an error over as its code.
function Format-XlValue($v) {
    $errors = @{ -2146826281 = '#DIV/0!'; -2146826246 = '#N/A'; -2146826259 = '#NAME?'; -2146826288 = '#NULL!'
                 -2146826252 = '#NUM!'; -2146826265 = '#REF!'; -2146826273 = '#VALUE!' }
    if ($v -is [int] -and $errors.ContainsKey($v)) { return $errors[$v] }
    return "$v"
}

function Invoke-XllBook {
    param([Parameter(Mandatory = $true)][string]$Xll,
          [Parameter(Mandatory = $true)][string]$Book,
          [Parameter(Mandatory = $true)][string]$Ready,
          [int]$ReadySeconds = 60,
          [scriptblock]$Session = $null)

    $xllPath = (Resolve-Path $Xll).Path
    $bookPath = (Resolve-Path $Book).Path
    $excelExe = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\excel.exe').'(default)'
    # Each phase's time, as a `time` line: where a slow run spends it.
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $phase = { param($name) Write-Host ("time  {0,-28} {1,8:N0} ms" -f $name, $clock.ElapsedMilliseconds); $clock.Restart() }
    $process = Start-Process -FilePath $excelExe -ArgumentList @('/x', '/r', "`"$xllPath`"", "`"$bookPath`"") -PassThru
    $window = $null
    $excel = $null
    $wb = $null
    $failed = 0
    try {
        # One allowance for both waits: Excel shows the workbook's window only once the add-in's
        # open handler has returned.
        $deadline = (Get-Date).AddSeconds($ReadySeconds)
        while (-not $window) {
            if ($process.HasExited) { throw "Excel exited (code $($process.ExitCode)) before showing the workbook" }
            if ((Get-Date) -gt $deadline) { throw "Excel did not show the workbook within $ReadySeconds seconds" }
            Start-Sleep -Milliseconds 250
            $window = [XlBookWindow]::Of($process.Id)
        }
        & $phase 'start to workbook window'
        $excel = $window.Application
        $excel.DisplayAlerts = $false
        while ($excel.Evaluate($Ready) -ne $true) {
            if ($process.HasExited) { throw "Excel exited (code $($process.ExitCode)) while opening the add-in" }
            if ((Get-Date) -gt $deadline) { throw "the add-in was not ready within $ReadySeconds seconds ($Ready)" }
            Start-Sleep -Milliseconds 250
        }
        & $phase 'window to add-in ready'
        # Every Excel object taken is released as soon as it is read: Excel exits after Quit only
        # once nothing here holds one, and nothing may be left to .NET's finalizers (below). So a
        # sheet is read in one call, its used range's formulas and values.
        $books = $excel.Workbooks
        $wb = $books.Item((Split-Path $bookPath -Leaf))
        Close-XlObject $books
        $excel.CalculateFullRebuild()
        & $phase 'full recalculation'
        $sheets = $wb.Worksheets
        for ($s = 1; $s -le $sheets.Count; $s++) {
            $sheet = $sheets.Item($s)
            $name = $sheet.Name
            $used = $sheet.UsedRange
            $row0 = $used.Row
            $col0 = $used.Column
            $formulas = $used.Formula
            $values = $used.Value2
            Close-XlObject $used
            Close-XlObject $sheet
            if ($formulas -isnot [Array]) { continue }   # one cell: no checks
            for ($i = 1; $i -le $formulas.GetUpperBound(0); $i++) {
                $check = Get-XlCell $formulas $i (15 - $col0 + 1)   # column O
                if (-not ($check -is [string] -and $check.StartsWith('='))) { continue }
                $a = 1 - $col0 + 1
                $what = "$name!A$($row0 + $i - 1) $(Get-XlCell $formulas $i $a) = $(Format-XlValue (Get-XlCell $values $i $a))"
                if ((Get-XlCell $values $i (15 - $col0 + 1)) -eq $true) {
                    Write-Host "ok    $what"
                } else {
                    Write-Host "FAIL  $what, expected $(Format-XlValue (Get-XlCell $values $i (13 - $col0 + 1)))"
                    $failed++
                }
            }
        }
        Close-XlObject $sheets
        & $phase 'reading the checks'
        if ($Session) {
            $failed += & $Session $excel $wb
            & $phase 'session'
        }
        $wb.Close($false)
    } finally {
        # Every reference released, the COM adapter's own included (the finalizers), while Excel
        # is idle; only then is it asked to close, as its close button does. Releasing after Quit
        # reached an Excel already shutting down, and each such release waited out a COM timeout:
        # exits of 30 and 60 seconds, or an Excel that never exited.
        foreach ($com in @($wb, $excel, $window)) { Close-XlObject $com }
        $wb = $null; $excel = $null; $window = $null
        [GC]::Collect()
        [GC]::WaitForPendingFinalizers()
        & $phase 'releasing Excel'
        if (-not $process.HasExited -and -not [XlBookWindow]::Close($process.Id)) {
            Write-Host 'FAIL  Excel has no main window to close'
            $failed++
        }
        # Excel sometimes stalls in Office's own shutdown after the add-in has closed and been
        # unloaded (a dump shows the main thread waiting in mso20win32client, beside its
        # telemetry and AI threads, no add-in code loaded), most often when runs follow each other
        # closely. Nothing of the add-in is left to test then, so it is ended, not failed.
        if (-not $process.WaitForExit(10000)) {
            Write-Host 'note  Excel was still shutting down 10 seconds after closing; ended it'
            Stop-Process -Id $process.Id -Force
        }
        & $phase 'Excel exiting'
    }
    return $failed
}

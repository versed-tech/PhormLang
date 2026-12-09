# Capture a single top-level window to a PNG.
#
# For reference shots of other applications' chrome. A SINGLE NAMED WINDOW
# rather than the screen: a full-desktop grab would sweep in whatever else the
# user has open, which is both noise and none of its business.
#
#   tools\capture_window.ps1 -Match "Cursor" -Out C:\path\shot.png
#   tools\capture_window.ps1 -Match "Cursor" -Out shot.png -Delay 3
#
# -Match is a substring of the window TITLE, case-insensitive. -List prints the
# visible titled windows and exits, which is how you find the string to match.
# -Delay waits N seconds first, so a window can be driven into the state worth
# capturing before the shutter.
# -Keys puts the window into a STATE before the shutter: it is focused, the
# chord is sent, and the capture happens after -Settle milliseconds. Only view
# commands belong here -- palettes, panels, splits. Nothing that types, saves or
# closes, because this drives a real editor holding real work.
param(
    [string]$Match = "",
    [string]$Out = "",
    [int]$Delay = 0,
    [string]$Keys = "",
    [int]$Settle = 900,
    [switch]$List
)

Add-Type -AssemblyName System.Drawing

$sig = @'
using System;
using System.Runtime.InteropServices;
using System.Text;

public class WinCap {
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
    [DllImport("user32.dll")] public static extern int GetWindowTextLength(IntPtr h);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)]
    public static extern int GetWindowText(IntPtr h, StringBuilder s, int max);
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, IntPtr pid);
    [DllImport("user32.dll")] public static extern bool AttachThreadInput(uint from, uint to, bool attach);
    [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);

    // TAKE FOCUS, AND SAY WHETHER IT WORKED.
    //
    // SetForegroundWindow alone fails silently for a process that is not
    // already in the foreground -- Windows refuses the steal, returns false,
    // and nothing happens. That is the dangerous case for synthesized input:
    // keybd_event is GLOBAL, so the chord lands in whatever window did have
    // focus. A palette shortcut sent blindly into an unknown application is
    // exactly what "be careful" rules out.
    //
    // AttachThreadInput to the target's thread lifts the restriction, since a
    // thread sharing an input queue is allowed to set the foreground within it.
    // The caller MUST check the return: a false here means do not send keys.
    [DllImport("user32.dll")] public static extern void SwitchToThisWindow(IntPtr h, bool altTab);

    public static bool Focus(IntPtr h) {
        ShowWindow(h, 9); // SW_RESTORE, in case it is minimized
        uint me = GetCurrentThreadId();
        uint other = GetWindowThreadProcessId(h, IntPtr.Zero);
        bool attached = (me != other) && AttachThreadInput(me, other, true);
        SetForegroundWindow(h);
        if (attached) AttachThreadInput(me, other, false);
        System.Threading.Thread.Sleep(300);
        if (GetForegroundWindow() == h) return true;

        // SwitchToThisWindow is the shell's own activation path (it is what
        // alt-tab uses) and is granted where SetForegroundWindow is refused.
        // Tried second because it is the less principled of the two: it exists
        // to serve a task switcher, not an automation client.
        SwitchToThisWindow(h, true);
        System.Threading.Thread.Sleep(400);
        return GetForegroundWindow() == h;
    }

    // keybd_event RATHER THAN SendKeys, which fails here with "Access is
    // denied": SendKeys drives a journal playback hook, and Windows refuses
    // that to an ordinary process. keybd_event synthesizes plain input events
    // and is what the Phorm side already uses to release a stuck modifier.
    //
    // Chords are written "ctrl+shift+p" / "esc" / "f1". Modifiers are held
    // across the tap and released in reverse, which is what an editor expects
    // to see -- releasing in order can register as a second, bare chord.
    const uint KEYUP = 2;

    static byte VkOf(string name) {
        switch (name) {
            case "ctrl":  return 0x11;
            case "shift": return 0x10;
            case "alt":   return 0x12;
            case "esc":   return 0x1B;
            case "enter": return 0x0D;
            case "tab":   return 0x09;
            case "space": return 0x20;
            case "up":    return 0x26;
            case "down":  return 0x28;
            case "left":  return 0x25;
            case "right": return 0x27;
            case "backslash": return 0xDC;
            case "grave": return 0xC0;
        }
        if (name.Length == 1) {
            char c = char.ToUpper(name[0]);
            if (c >= 'A' && c <= 'Z') return (byte)c;
            if (c >= '0' && c <= '9') return (byte)c;
        }
        if (name.Length > 1 && name[0] == 'f') {
            int n;
            if (int.TryParse(name.Substring(1), out n) && n >= 1 && n <= 12)
                return (byte)(0x70 + n - 1);
        }
        throw new ArgumentException("unknown key: " + name);
    }

    public static void SendChord(string chord) {
        string[] parts = chord.ToLower().Split('+');
        System.Collections.Generic.List<byte> mods = new System.Collections.Generic.List<byte>();
        for (int i = 0; i < parts.Length - 1; i++) mods.Add(VkOf(parts[i].Trim()));
        byte key = VkOf(parts[parts.Length - 1].Trim());

        foreach (byte m in mods) keybd_event(m, 0, 0, UIntPtr.Zero);
        keybd_event(key, 0, 0, UIntPtr.Zero);
        keybd_event(key, 0, KEYUP, UIntPtr.Zero);
        for (int i = mods.Count - 1; i >= 0; i--) keybd_event(mods[i], 0, KEYUP, UIntPtr.Zero);
    }

    public delegate bool EnumProc(IntPtr h, IntPtr p);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr p);

    [StructLayout(LayoutKind.Sequential)]
    public struct RECT { public int Left, Top, Right, Bottom; }

    public static System.Collections.Generic.List<IntPtr> Handles =
        new System.Collections.Generic.List<IntPtr>();

    public static string TitleOf(IntPtr h) {
        int n = GetWindowTextLength(h);
        if (n == 0) return "";
        StringBuilder sb = new StringBuilder(n + 1);
        GetWindowText(h, sb, sb.Capacity);
        return sb.ToString();
    }

    public static void Collect() {
        Handles.Clear();
        EnumWindows(delegate(IntPtr h, IntPtr p) {
            if (IsWindowVisible(h) && GetWindowTextLength(h) > 0) Handles.Add(h);
            return true;
        }, IntPtr.Zero);
    }
}
'@

Add-Type -TypeDefinition $sig -ReferencedAssemblies System.Drawing

# Without this the bounds come back in virtual (scaled) coordinates on a HiDPI
# display and the capture is cropped or blurred.
try { [WinCap]::SetProcessDPIAware() | Out-Null } catch {}

[WinCap]::Collect()

if ($List) {
    foreach ($h in [WinCap]::Handles) {
        $t = [WinCap]::TitleOf($h)
        "{0,-12} {1}" -f $h, $t
    }
    exit 0
}

if ($Match -eq "" -or $Out -eq "") {
    Write-Error "need -Match <title substring> and -Out <path>, or -List"
    exit 2
}

if ($Delay -gt 0) { Start-Sleep -Seconds $Delay }

# AN EXACT TITLE WINS OVER A SUBSTRING. Matching "phorm" loosely picked up
# "PhormLang-alternate - File Explorer" before the window actually
# called "phorm", which is the wrong answer for the more specific request.
# Substring matching stays, as the whole point is not having to type a title
# that carries a changing filename, but it is the fallback rather than the rule.
$target = [IntPtr]::Zero
$title = ""
foreach ($h in [WinCap]::Handles) {
    $t = [WinCap]::TitleOf($h)
    if ($t -eq $Match) { $target = $h; $title = $t; break }
}
if ($target -eq [IntPtr]::Zero) {
    foreach ($h in [WinCap]::Handles) {
        $t = [WinCap]::TitleOf($h)
        if ($t -like "*$Match*") { $target = $h; $title = $t; break }
    }
}

if ($target -eq [IntPtr]::Zero) {
    Write-Error "no visible window whose title contains '$Match' (try -List)"
    exit 3
}

if ($Keys -ne "") {
    # Synthesized input goes to whatever has focus, so the window has to be
    # raised first. That is the one unavoidable intrusion in driving another
    # application: the state cannot be set without the app receiving the keys.
    #
    # Several chords are separated by commas and sent in order, with a pause
    # between, so one invocation can dismiss a dialog and then open a panel.
    # VERIFIED, NOT ATTEMPTED. If the window did not actually come to the
    # front, the chords would land in someone else's application, so this
    # refuses to send anything rather than typing blind.
    if (-not [WinCap]::Focus($target)) {
        Write-Error "could not focus '$title' -- refusing to send keys blind"
        exit 5
    }
    foreach ($chord in $Keys.Split(",")) {
        $c = $chord.Trim()
        if ($c -eq "") { continue }
        [WinCap]::SendChord($c)
        Start-Sleep -Milliseconds 350
    }
    Start-Sleep -Milliseconds $Settle
}

$r = New-Object WinCap+RECT
[WinCap]::GetWindowRect($target, [ref]$r) | Out-Null
$w = $r.Right - $r.Left
$h = $r.Bottom - $r.Top
if ($w -le 0 -or $h -le 0) { Write-Error "window has no area"; exit 4 }

$bmp = New-Object System.Drawing.Bitmap $w, $h
$gfx = [System.Drawing.Graphics]::FromImage($bmp)
$hdc = $gfx.GetHdc()
# Flag 2 is PW_RENDERFULLCONTENT, which is what makes this work for a
# GPU-composited window (Electron, and anything else drawing through DirectX).
# Without it such a window captures as a blank rectangle.
$ok = [WinCap]::PrintWindow($target, $hdc, 2)
$gfx.ReleaseHdc($hdc)

# PRINTWINDOW CAN "SUCCEED" AND DRAW NOTHING.
#
# Some GPU-composited renderers (Lapce's Rust/Floem stack, for one) return TRUE
# while leaving the bitmap untouched, so the caller gets a solid black rectangle
# reported as a good capture. That is worse than an outright failure.
#
# So the result is INSPECTED rather than trusted. A grid sample that comes back
# essentially one colour means nothing was drawn.
if ($ok) {
    $uniform = $true
    $first = $bmp.GetPixel(0, 0)
    for ($sy = 0; $sy -lt $h -and $uniform; $sy += [Math]::Max(1, [int]($h / 40))) {
        for ($sx = 0; $sx -lt $w; $sx += [Math]::Max(1, [int]($w / 40))) {
            $p = $bmp.GetPixel($sx, $sy)
            if ($p.R -ne $first.R -or $p.G -ne $first.G -or $p.B -ne $first.B) {
                $uniform = $false
                break
            }
        }
    }
    if ($uniform) {
        Write-Warning "PrintWindow returned a blank image for '$title' -- falling back to screen read"
        $ok = $false
    }
}

if (-not $ok) {
    # THE SCREEN-READ FALLBACK ONLY WORKS ON A FRONTMOST WINDOW, and if it is
    # not frontmost it silently returns whatever IS -- another application, or
    # the desktop wallpaper -- as a perfectly valid-looking PNG. That is a worse
    # failure than a blank image, because nothing downstream can tell it is
    # wrong.
    #
    # So focus is REQUIRED here and verified, exactly as it is before sending
    # keys. If the window cannot be raised, this fails rather than inventing a
    # capture.
    if (-not [WinCap]::Focus($target)) {
        $bmp.Dispose(); $gfx.Dispose()
        Write-Error ("PrintWindow drew nothing for '$title' and the window " +
                     "cannot be raised, so a screen read would capture whatever " +
                     "is in front of it. No file written.")
        exit 6
    }
    Start-Sleep -Milliseconds 400
    $gfx.CopyFromScreen($r.Left, $r.Top, 0, 0, $bmp.Size)
}

$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$gfx.Dispose()
$bmp.Dispose()
"captured {0}x{1} '{2}' -> {3}" -f $w, $h, $title, $Out

$ErrorActionPreference = 'Stop'
# Restore the Voicemeeter window and capture it.
# The routing panel (A1/A2/A3/B1 buttons per input strip, and which hardware
# device bus A1 is bound to) is only readable from the UI.
# NOTE: use a single-quoted here-string so the C# is taken literally.
Add-Type @'
using System;
using System.Text;
using System.Runtime.InteropServices;
public class VM {
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc cb, IntPtr l);
  public delegate bool EnumWindowsProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int n);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr h, int x, int y, int w, int ht, bool repaint);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  public static IntPtr Find(string title) {
    IntPtr found = IntPtr.Zero;
    EnumWindows((h, l) => {
      var sb = new StringBuilder(512); GetWindowText(h, sb, 512);
      if (sb.ToString() == title) { found = h; return false; }
      return true;
    }, IntPtr.Zero);
    return found;
  }
}
'@
Add-Type -AssemblyName System.Drawing
$h = [VM]::Find("Voicemeeter Standard")
if ($h -eq [IntPtr]::Zero) { Write-Output "NOTFOUND"; exit 1 }
[VM]::ShowWindow($h, 9) | Out-Null
Start-Sleep -Milliseconds 800
[VM]::MoveWindow($h, 60, 60, 980, 660, $true) | Out-Null
Start-Sleep -Milliseconds 900
$r = New-Object VM+RECT
[VM]::GetWindowRect($h, [ref]$r) | Out-Null
$w = $r.R - $r.L
$ht = $r.B - $r.T
$bmp = New-Object System.Drawing.Bitmap($w, $ht)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$hdc = $g.GetHdc()
$ok = [VM]::PrintWindow($h, $hdc, 2)
$g.ReleaseHdc($hdc)
$g.Dispose()
$out = $args[0]
$bmp.Save($out, [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose()
Write-Output "saved $out ${w}x${ht} printwindow=$ok rect=($($r.L),$($r.T))-($($r.R),$($r.B))"

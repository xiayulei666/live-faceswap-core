param(
  [Parameter(Mandatory = $true)][string]$Title,
  [int]$X = 60,
  [int]$Y = 60,
  [int]$W = 0,
  [int]$H = 0
)
$ErrorActionPreference = 'Stop'
# Move / resize a native window by its title (ASCII only on purpose:
# PowerShell 5.1 reads .ps1 as ANSI when there is no BOM, so CJK here breaks parsing).
Add-Type @'
using System;
using System.Text;
using System.Runtime.InteropServices;
public class WinCtl {
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc cb, IntPtr l);
  public delegate bool EnumWindowsProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr h, int x, int y, int w, int ht, bool repaint);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  public static IntPtr Find(string title) {
    IntPtr found = IntPtr.Zero;
    EnumWindows((h, l) => {
      var sb = new StringBuilder(512); GetWindowText(h, sb, 512);
      if (sb.ToString() == title && IsWindowVisible(h)) { found = h; return false; }
      return true;
    }, IntPtr.Zero);
    return found;
  }
  public static string Move(IntPtr h, int x, int y, int w, int ht) {
    RECT r; GetWindowRect(h, out r);
    int nw = (w > 0) ? w : (r.R - r.L);
    int nh = (ht > 0) ? ht : (r.B - r.T);
    MoveWindow(h, x, y, nw, nh, true);
    return string.Format("moved to ({0},{1}) {2}x{3}", x, y, nw, nh);
  }
}
'@
$h = [WinCtl]::Find($Title)
if ($h -eq [IntPtr]::Zero) { Write-Output "NOTFOUND: $Title"; exit 1 }
Write-Output ([WinCtl]::Move($h, $X, $Y, $W, $H))

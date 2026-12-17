param(
  [Parameter(Mandatory = $true)][int]$X,
  [Parameter(Mandatory = $true)][int]$Y,
  [int]$Times = 1
)
$ErrorActionPreference = 'Stop'
# Click a point on the Voicemeeter panel.
# Traps hit while doing this (2026-12-14):
#   1) SetForegroundWindow from a background script is blocked by the Windows
#      foreground lock -> the click lands but the app ignores it.
#      Fix: tap ALT first (classic trick that lets a process set foreground).
#   2) The panel is self-drawn; only a REAL mouse click (not a posted message)
#      is handled reliably, so we do both.
Add-Type @'
using System;
using System.Text;
using System.Runtime.InteropServices;
public class VMC {
  [DllImport("user32.dll")] public static extern bool EnumWindows(EnumWindowsProc cb, IntPtr l);
  public delegate bool EnumWindowsProc(IntPtr h, IntPtr l);
  [DllImport("user32.dll")] public static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int n);
  [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr h, ref POINT p);
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern void mouse_event(uint f, uint dx, uint dy, uint d, IntPtr e);
  [DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint f, IntPtr e);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [StructLayout(LayoutKind.Sequential)] public struct POINT { public int X, Y; }
  public static IntPtr Find(string title) {
    IntPtr found = IntPtr.Zero;
    EnumWindows((h, l) => {
      var sb = new StringBuilder(512); GetWindowText(h, sb, 512);
      if (sb.ToString() == title) { found = h; return false; }
      return true;
    }, IntPtr.Zero);
    return found;
  }
  public static void Focus(IntPtr h) {
    ShowWindow(h, 9);
    keybd_event(0x12, 0, 0, IntPtr.Zero);   // ALT down
    keybd_event(0x12, 0, 2, IntPtr.Zero);   // ALT up
    BringWindowToTop(h);
    SetForegroundWindow(h);
    System.Threading.Thread.Sleep(350);
  }
  public static void Click(int x, int y) {
    SetCursorPos(x, y);
    System.Threading.Thread.Sleep(320);
    mouse_event(0x0002, 0, 0, 0, IntPtr.Zero);   // LEFTDOWN
    System.Threading.Thread.Sleep(110);
    mouse_event(0x0004, 0, 0, 0, IntPtr.Zero);   // LEFTUP
    System.Threading.Thread.Sleep(260);
  }
}
'@
$h = [VMC]::Find("Voicemeeter Standard")
if ($h -eq [IntPtr]::Zero) { Write-Output "NOTFOUND"; exit 1 }
[VMC]::Focus($h)
$cr = New-Object VMC+RECT
[VMC]::GetClientRect($h, [ref]$cr) | Out-Null
$pt = New-Object VMC+POINT
$pt.X = $X
$pt.Y = $Y
[VMC]::ClientToScreen($h, [ref]$pt) | Out-Null
Write-Output "client=($X,$Y) screen=($($pt.X),$($pt.Y)) clientrect=($($cr.L),$($cr.T))-($($cr.R),$($cr.B))"
for ($i = 0; $i -lt $Times; $i++) { [VMC]::Click($pt.X, $pt.Y) }
Write-Output "clicked x$Times"

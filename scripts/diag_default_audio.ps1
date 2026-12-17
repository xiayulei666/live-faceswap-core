$ErrorActionPreference = 'Stop'
# 用 CoreAudio COM 查 Windows 当前的默认播放/录音设备。
# 为什么要查：Voicemeeter 的 A1 是「物理输出」。如果 A1 就是 paul 的耳机，
# 而变声那条输入条同时勾了 A1 和 B1 → 变声从耳机放出来 → 耳机麦再拾回去
# → 回授 → 耳朵里的蜂鸣/啸叫。只看电平看不出「是谁送到 A1 的」。
$code = @'
using System;
using System.Runtime.InteropServices;
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {
  int EnumAudioEndpoints(int dataFlow, int stateMask, out object collection);
  int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice device);
  int GetDevice([MarshalAs(UnmanagedType.LPWStr)] string id, out IMMDevice device);
  int RegisterEndpointNotificationCallback(IntPtr client);
  int UnregisterEndpointNotificationCallback(IntPtr client);
}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {
  int Activate(ref Guid iid, int dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object obj);
  int OpenPropertyStore(int stgmAccess, out IntPtr props);
  int GetId([MarshalAs(UnmanagedType.LPWStr)] out string id);
  int GetState(out int state);
}
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumeratorComObject { }
public static class Audio {
  static string Name(IMMDevice dev) {
    try {
      Guid iid = new Guid("A45C255A-ADB1-4A8A-80E9-5D8B9F8B0B1B");
      // 用 PropertyStore 拿 FriendlyName 更稳
      IntPtr store; dev.OpenPropertyStore(0, out store);
      var props = (System.Runtime.InteropServices.ComTypes.IPropertyStore)store;
      int count; props.GetCount(out count);
      for (int i = 0; i < count; i++) {
        var key = new System.Runtime.InteropServices.ComTypes.PropertyKey();
        string name; var val = IntPtr.Zero;
        props.GetAt(i, out key, out val);
        if (key.formatId == new Guid("a45c255a-adb1-4a8a-80e9-5d8b9f8b0b1b") && key.propertyId == 14) {
          var ptr = Marshal.PtrToStringUni(val);
          if (ptr != null) return ptr;
        }
        if (val != IntPtr.Zero) Marshal.FreeCoTaskMem(val);
      }
      return "(未知)";
    } catch { return "(读取失败)"; }
  }
  public static string[] Query() {
    var e = (IMMDeviceEnumerator)new MMDeviceEnumeratorComObject();
    var res = new string[4];
    IMMDevice d;
    e.GetDefaultAudioEndpoint(0, 1, out d); // 0=渲染(播放), role 1=控制台
    res[0] = "默认播放设备(控制台) = " + Name(d);
    e.GetDefaultAudioEndpoint(0, 2, out d); // role 2 = 通信
    res[1] = "默认播放设备(通信)   = " + Name(d);
    e.GetDefaultAudioEndpoint(1, 1, out d); // 1=捕获(录音)
    res[2] = "默认录音设备(控制台) = " + Name(d);
    e.GetDefaultAudioEndpoint(1, 2, out d);
    res[3] = "默认录音设备(通信)   = " + Name(d);
    return res;
  }
}
'@
Add-Type -TypeDefinition $code -Language CSharp
[Audio]::Query() | ForEach-Object { Write-Output $_ }

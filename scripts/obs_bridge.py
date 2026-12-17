# -*- coding: utf-8 -*-
"""用 OBS 本体驱动虚拟摄像头（obs-websocket 5 协议）。

为什么走这条路：
  论坛里 QQ 能用虚拟摄像头的案例，前提都是 **OBS 本体在跑并开启虚拟摄像头**；
  腾讯的 AVSDK 对「OBS 虚拟摄像头」有专门的兼容处理。
  本机已装 OBS 33.0.3，且自带 obs-websocket（127.0.0.1:4455，免密），可以脚本化。

本脚本做的事（全部可回滚）：
  1. 启动 obs64.exe（最小化到托盘），等 obs-websocket 就绪
  2. 读取当前场景 / 虚拟摄像头状态
  3. 可选：把场景源指向我们的 MJPEG 流 http://127.0.0.1:13005/stream
  4. 可选：开启/关闭 OBS 虚拟摄像头

用法：
  python obs_bridge.py status              # 只看状态
  python obs_bridge.py start               # 启动 OBS（不开虚拟摄像头）
  python obs_bridge.py vcam on|off         # 开关 OBS 虚拟摄像头
  python obs_bridge.py attach <url>        # 加一个媒体源指向 url 并设为当前场景
  python obs_bridge.py stop                # 关掉 OBS 进程
"""
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid

OBS = r"C:\AI\ai-avatar-live\vendor\obs-studio\bin\64bit\obs64.exe"
WS_HOST = "127.0.0.1"
WS_PORT = 4455
WS_URL = "ws://%s:%d" % (WS_HOST, WS_PORT)
PASSWORD = ""            # obs-websocket 配置里 auth_required=false / password 空


def obs_running():
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-Process obs64 -ErrorAction SilentlyContinue | Measure-Object).Count"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        return int(out.stdout.strip() or "0") > 0
    except ValueError:
        return False


def _move_sentinel(note: str = "") -> bool:
    """把 OBS 的崩溃标记 `.sentinel` 改名移开（不删，可还原）。

    为什么要有（2026-12-16 实测踩到）：OBS 被强杀 / 非正常退出会留下 .sentinel，
    下次启动（包括 paul 手动点图标）弹「检测到 OBS Studio 崩溃（安全模式/正常模式）」
    对话框 → 没人点它就一直卡着，obs-websocket 永远不就绪（start_obs 等满 60 秒超时）。
    刚杀完进程时文件句柄可能还没释放（实测 WinError 5 拒绝访问）→ 这里重试几次。
    """
    sent = os.path.join(os.environ.get("APPDATA", ""), "obs-studio", ".sentinel")
    for i in range(12):
        if not os.path.exists(sent):
            return True
        target = sent + ".bak"
        try:
            os.replace(sent, target)
            if note:
                print(note)
            return True
        except OSError:
            # .bak 已存在被拒 → 换个带时间戳的名字再试
            try:
                os.replace(sent, sent + ".bak-" + time.strftime("%H%M%S"))
                if note:
                    print(note)
                return True
            except OSError:
                time.sleep(0.5)
    print("移走 .sentinel 失败（下次开 OBS 可能弹崩溃恢复对话框，点「正常模式」即可）")
    return False


def start_obs():
    if obs_running():
        print("OBS 已在运行")
        return
    # ⚠ 上次如果被强杀会留下 .sentinel → 启动时弹崩溃恢复对话框卡住（见 _move_sentinel）
    if os.path.exists(os.path.join(os.environ.get("APPDATA", ""), "obs-studio", ".sentinel")):
        print("发现上次强杀留下的 .sentinel（会弹崩溃恢复对话框）")
        _move_sentinel("已把 .sentinel 改名移开")
    args = [OBS, "--minimize-to-tray", "--disable-shutdown-check", "--startstreaming"]
    args = [OBS, "--minimize-to-tray", "--disable-shutdown-check"]
    p = subprocess.Popen(args, cwd=os.path.dirname(OBS))
    print("已启动 OBS, pid =", p.pid)
    for i in range(60):
        time.sleep(1)
        if ws_connect():
            print("obs-websocket 已就绪 (%ds)" % (i + 1))
            return True
    print("等待 obs-websocket 超时")
    return False


class WS:
    """obs-websocket 5 客户端。"""

    def __init__(self):
        import websocket  # websocket-client
        self.ws = websocket.create_connection(WS_URL, timeout=10)
        self._id = 0
        hello = self._recv_raw()
        if hello.get("op") != 0:
            raise RuntimeError("期望 Hello 帧, 得到 %r" % hello)
        d = hello.get("d", {})
        rpc_version = d.get("rpcVersion", 1)
        if d.get("authenticationRequired"):
            salt = d["challenge"]
            secret = base64.b64encode(hashlib.sha256(
                (salt + PASSWORD).encode("utf-8")).digest()).decode()
            auth = secret
        else:
            auth = None
        # obs-websocket 5.x：即使免密，也必须先发 Identify(op=1) 才接受其它请求
        ident = {"rpcVersion": rpc_version, "ignoreNonFatalRequests": False}
        if auth:
            ident["authentication"] = auth
        self.ws.send(json.dumps({"op": 1, "d": ident}))
        resp = self._recv_raw()
        if resp.get("op") != 2:
            raise RuntimeError("Identify 失败: %r" % resp)
        if resp.get("d", {}).get("negotiatedRpcVersion") is None:
            raise RuntimeError("Identify 响应异常: %r" % resp)
        print("已 Identify (rpcVersion=%s, 免密)" % resp["d"]["negotiatedRpcVersion"])

    def _send(self, op, d):
        self._id += 1
        msg = {"op": op, "d": d}
        if op == 6:
            msg["d"]["requestId"] = str(self._id)
        self.ws.send(json.dumps(msg))

    def _recv_raw(self):
        while True:
            raw = self.ws.recv()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            m = json.loads(raw)
            if m.get("op") == 9:      # 事件，忽略
                continue
            return m

    def request(self, request_type, **params):
        # obs-websocket 5.7：带参数的请求，字段必须包在 requestData 里，
        # 直接放在 d 顶层会返回 code 300 "must contain at least one of ..."
        d = {"requestType": request_type}
        if params:
            d["requestData"] = params
        self._send(6, d)
        deadline = time.time() + 15
        while time.time() < deadline:
            raw = self.ws.recv()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", "replace")
            m = json.loads(raw)
            if m.get("op") == 9:      # 事件，忽略
                continue
            # obs-websocket 5.x：op 6 = Request（发）, op 7 = RequestResponse（回）
            if m.get("op") in (6, 7) and m.get("d", {}).get("requestType") == request_type:
                d = m.get("d", {})
                st = d.get("requestStatus", {})
                if st.get("result") is False:
                    return {"__error__": st.get("comment") or st,
                            "requestType": request_type}
                return d.get("responseData", {})
        return {"status": "timeout", "requestType": request_type}

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


def ws_connect():
    try:
        w = WS()
        return w
    except Exception as e:
        return None


def cmd_status(w):
    v = w.request("GetVersion")
    print("OBS 版本:", json.dumps(v, ensure_ascii=False))
    scenes = w.request("GetSceneList")
    print("当前程序场景:", scenes.get("currentProgramSceneName"))
    for s in scenes.get("scenes", []):
        print("  场景:", s.get("sceneName"))
    vc = w.request("GetVirtualCamStatus")
    print("虚拟摄像头状态:", json.dumps(vc, ensure_ascii=False))
    inputs = w.request("GetInputList")
    print("输入源:")
    for i in inputs.get("inputs", []):
        print("   -", i.get("inputName"), "|", i.get("inputKind"), "| unresizable:", i.get("unresizable"))
    outs = w.request("GetOutputList")
    print("输出:")
    for o in outs.get("outputs", []):
        print("   -", o.get("outputName"), "|", o.get("outputKind"), "| active:", o.get("outputActive"))


def cmd_vcam(w, on):
    st = w.request("GetVirtualCamStatus")
    print("切换前:", st.get("outputActive"))
    r = w.request("StartVirtualCam" if on else "StopVirtualCam")
    print("切换后:", w.request("GetVirtualCamStatus"))
    return r


def cmd_attach(w, url, scene_name="facecam"):
    """在 OBS 里挂一个源显示我们的换脸画面，并切到该场景。

    这台 OBS 没有 media_source 插件。两条路都试：
      A) browser_source  —— Cef 直接加载 http://127.0.0.1:13005/obs（内含 MJPEG <img>）
      B) ffmpeg_source   —— libavformat 直接读 http mjpeg
    哪个渲染出画面就留哪个（用 verify 抓 DirectShow 帧判断）。
    """
    scenes = w.request("GetSceneList").get("scenes", [])
    names = [s.get("sceneName") for s in scenes]
    if scene_name not in names:
        w.request("CreateScene", sceneName=scene_name)
        print("已创建场景:", scene_name)

    for i in w.request("GetInputList").get("inputs", []):
        if i.get("inputName") in ("facecam-ffmpeg", "facecam-browser"):
            rm = w.request("RemoveInput", inputName=i["inputName"])
            print("RemoveInput(%s): %s" % (i["inputName"], json.dumps(rm, ensure_ascii=False)[:120]))
    time.sleep(1)

    page = url.replace("/stream", "/obs")
    vs0 = w.request("GetVideoSettings")
    bw = int(vs0.get("baseWidth") or 1280)
    bh = int(vs0.get("baseHeight") or 720)
    rb = w.request("CreateInput",
                   sceneName=scene_name,
                   inputName="facecam-browser",
                   inputKind="browser_source",
                   inputSettings={
                       "url": page,
                       # 浏览器源尺寸 = 画布尺寸，否则页面里的 contain 会留黑边
                       "width": bw,
                       "height": bh,
                       "fps": 30,
                       "shutdown_source_when_inactive": False,
                       "restart_on_activate": True,
                   })
    print("CreateInput(browser):", json.dumps(rb, ensure_ascii=False)[:300])
    if "__error__" in rb:
        return

    rf = w.request("CreateInput",
                   sceneName=scene_name,
                   inputName="facecam-ffmpeg",
                   inputKind="ffmpeg_source",
                   inputSettings={
                       "input": url,
                       "input_format": "mjpeg",
                       "restart_on_unload": False,
                       "hw_decode": False,
                   })
    print("CreateInput(ffmpeg):", json.dumps(rf, ensure_ascii=False)[:300])
    # ffmpeg_source 在这台 OBS 上渲不出画面（黑），但会盖在 browser_source 上面
    # → 必须禁用，只留 browser_source 出画面
    if "__error__" not in rf:
        w.request("SetSceneItemEnabled", sceneName=scene_name,
                  sceneItemId=rf.get("sceneItemId"), sceneItemEnabled=False)
        print("  已禁用 ffmpeg_source（渲不出画面，会盖住 browser_source）")

    items = w.request("GetSceneItemList", sceneName=scene_name).get("sceneItems", [])
    # bounds 要跟着画布尺寸走，否则画面会被放大裁切
    vs = w.request("GetVideoSettings")
    cw = int(vs.get("baseWidth") or 1280)
    ch = int(vs.get("baseHeight") or 720)
    for it in items:
        w.request("SetSceneItemTransform",
                  sceneName=scene_name, sceneItemId=it["sceneItemId"],
                  sceneItemTransform={
                      "alignment": 5, "boundsAlignment": 0,
                      "boundsType": "OBS_BOUNDS_SCALE_INNER",
                      # ⚠ bounds 宽高必须给非 0 值，否则 OBS 渲染出 0 尺寸 = 全黑画面
                      "boundsWidth": float(cw), "boundsHeight": float(ch),
                      "cropLeft": 0, "cropRight": 0, "cropTop": 0, "cropBottom": 0,
                      "cropToBounds": False,
                      "positionX": 0.0, "positionY": 0.0,
                      "scaleX": 1.0, "scaleY": 1.0, "rotation": 0.0,
                  })
    w.request("SetCurrentProgramScene", sceneName=scene_name)
    print("当前场景 ->", w.request("GetSceneList").get("currentProgramSceneName"),
          "| 画布 %dx%d" % (cw, ch))


def _persist_scene_res(width, height, input_name="facecam-browser"):
    """把浏览器源尺寸（以及场景 json 里那份旧的 resolution）直接写进 OBS 场景 json。

    为什么需要（2026-12-16 实测踩到）：
      OBS 只在**正常退出**时把场景集合写盘。但我们是 `--minimize-to-tray` 起的，
      主窗口被藏进托盘（MainWindowHandle=0），`taskkill`（不带 /F）回 SUCCESS
      可进程照样活着——它只是把窗口又藏回去；脚本化关 OBS 只能强杀。
      强杀后：画布（basic.ini）存住了，但场景 json 里 facecam-browser 的
      width/height 还是旧值（实测重启后又是 640×480）。
    所以 SetInputSettings 成功后顺手把 json 里的尺寸也改成一致：
      · OBS 运行中不重读这个文件 → 不影响正在播的画面
      · 下次 OBS 启动就是对的（WebUI 的 _obs_sync_resolution 也会再校准一次）
      · 万一日后 OBS 正常退出，它按内存里的新尺寸写盘，结果一致
    """
    base = os.path.join(os.environ.get("APPDATA", ""), "obs-studio", "basic", "scenes")
    try:
        names = [f for f in os.listdir(base) if f.lower().endswith(".json")]
    except OSError:
        return
    for name in names:
        p = os.path.join(base, name)
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError) as e:
            print("读场景 json 失败:", name, e)
            continue
        changed = False
        for s in d.get("sources", []) or []:
            if s.get("name") == input_name:
                st = s.setdefault("settings", {})
                if st.get("width") != int(width) or st.get("height") != int(height):
                    st["width"] = int(width)
                    st["height"] = int(height)
                    changed = True
        res = d.get("resolution")
        if isinstance(res, dict) and (res.get("x") != int(width) or res.get("y") != int(height)):
            res["x"] = int(width)
            res["y"] = int(height)
            changed = True
        if not changed:
            continue
        try:
            tmp = p + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=4)
            os.replace(tmp, p)
            print("场景 json 已落盘同步:", name, "%dx%d" % (int(width), int(height)))
        except OSError as e:
            print("写场景 json 失败:", e)


def _apply_res_to_facecam(w, width, height, scene_name="facecam"):
    """把画布分辨率同步到 facecam 场景：浏览器源尺寸 + 场景项 bounds。

    2026-12-16 补：原来 cmd_setres 只改 SetVideoSettings，
    已经建好的 browser_source 尺寸还是旧值（比如 640×480）→ OBS 把页面放大到新画布
    → 画面糊/裁切、跟管线分辨率对不上。现在改画布时必须一起改。
    """
    r = w.request("SetInputSettings", inputName="facecam-browser",
                  inputSettings={"width": int(width), "height": int(height)},
                  overlay=True)
    if "__error__" in r:
        print("SetInputSettings(facecam-browser):", r.get("__error__"))
    items = w.request("GetSceneItemList", sceneName=scene_name).get("sceneItems", [])
    for it in items:
        w.request("SetSceneItemTransform",
                  sceneName=scene_name, sceneItemId=it["sceneItemId"],
                  sceneItemTransform={
                      "alignment": 5, "boundsAlignment": 0,
                      "boundsType": "OBS_BOUNDS_SCALE_INNER",
                      # ⚠ bounds 宽高必须给非 0 值，否则 OBS 渲染出 0 尺寸 = 全黑画面
                      "boundsWidth": float(width), "boundsHeight": float(height),
                      "cropLeft": 0, "cropRight": 0, "cropTop": 0, "cropBottom": 0,
                      "cropToBounds": False,
                      "positionX": 0.0, "positionY": 0.0,
                      "scaleX": 1.0, "scaleY": 1.0, "rotation": 0.0,
                  })
    print("facecam 浏览器源/场景项已同步到 %dx%d" % (int(width), int(height)))
    # OBS 强杀后不会把场景写盘 → 顺手把场景 json 也写成这一档（下次启动就对）
    _persist_scene_res(width, height)


def cmd_setres(w, width, height):
    """设置 OBS 画布/输出分辨率（虚拟摄像头输出跟随输出分辨率）。

    ⚠ 输出（虚拟摄像头）激活时 SetVideoSettings 会失败 → 调用方要先 vcam off。
    """
    r = w.request("SetVideoSettings",
                  baseWidth=int(width), baseHeight=int(height),
                  outputWidth=int(width), outputHeight=int(height))
    print("SetVideoSettings:", json.dumps(r, ensure_ascii=False)[:200])
    if "__error__" in r:
        print("  ⚠ 改画布失败（大概率是虚拟摄像头还开着 → 先 python obs_bridge.py vcam off）")
        return
    print("当前视频设置:", json.dumps(w.request("GetVideoSettings"), ensure_ascii=False)[:300])
    _apply_res_to_facecam(w, width, height)


def cmd_stop():
    """关掉 OBS（先礼后兵：先发 WM_CLOSE，12 秒不退再强杀）。

    2026-12-16 实测结论（记这里免得下次再踩）：
      · `--minimize-to-tray` 起的 OBS 主窗口藏在托盘（MainWindowHandle=0），
        `taskkill`（不带 /F）回 SUCCESS，但它常常只是把窗口又藏回去 →
        12 秒后进程还在 → 多半还是走强杀。
      · 强杀**不会**把场景写盘（画布 basic.ini 是改的时候立刻写，浏览器源尺寸不写）→
        所以 facecam-browser 的尺寸由 _apply_res_to_facecam 里的
        _persist_scene_res 直接写进 scenes\\*.json，不依赖「正常退出」。
      · 强杀会留下 .sentinel → 下次启动弹崩溃恢复对话框（卡住无人点的自动化）→
        这里顺手移走（_move_sentinel，改名不删，可还原）。
    """
    subprocess.run(["taskkill", "/IM", "obs64.exe"], capture_output=True)
    for _ in range(12):
        time.sleep(1)
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Process obs64 -ErrorAction SilentlyContinue | Measure-Object).Count"],
            capture_output=True, text=True, errors="replace")
        try:
            alive = int((r.stdout or "0").strip() or "0") > 0
        except ValueError:
            alive = False
        if not alive:
            _move_sentinel("已移走残留的 .sentinel（下次启动不弹崩溃对话框）")
            print("OBS 已退出")
            return
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Stop-Process -Name obs64 -Force -ErrorAction SilentlyContinue"])
    time.sleep(0.8)   # 等进程释放 .sentinel 句柄（否则改名报 WinError 5）
    _move_sentinel("已移走强杀留下的 .sentinel（下次启动不会弹崩溃恢复对话框）")
    print("OBS 12 秒内没自己退，已强制结束")


def main():
    args = sys.argv[1:]
    if not args:
        args = ["status"]
    action = args[0].lower()

    if action == "start":
        start_obs()
        return 0
    if action == "stop":
        cmd_stop()
        return 0

    w = ws_connect()
    if not w:
        print("连不上 obs-websocket（%s）。先跑: python obs_bridge.py start" % WS_URL)
        return 2
    try:
        if action == "status":
            cmd_status(w)
        elif action == "vcam":
            cmd_vcam(w, (args[1].lower() if len(args) > 1 else "on") == "on")
        elif action == "attach":
            url = args[1] if len(args) > 1 else "http://127.0.0.1:13005/stream"
            cmd_attach(w, url)
        elif action == "setres":
            wd = int(args[1]) if len(args) > 1 else 640
            ht = int(args[2]) if len(args) > 2 else 480
            cmd_setres(w, wd, ht)
        else:
            print(__doc__)
            return 2
    finally:
        w.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

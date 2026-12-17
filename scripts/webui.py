"""live-faceswap Web 控制台。

一个页面干四件事：
  1. 选人脸（assets 里的源脸缩略图 + 上传新脸）
  2. 启停「人脸替换」（拉起/停掉 faceswap.py 子进程）
  3. 预览换脸后的视频（浏览器直接看 MJPEG 流）
  4. 启停「把换脸画面作为虚拟摄像头」（独立进程推给 OBS Virtual Camera）

单入口：python scripts\\webui.py  →  http://127.0.0.1:13008/
所有子进程都是独立的：换脸管线挂了不影响界面，虚拟摄像头也能单独启停。
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
LOGS = ROOT / "logs"
OUTPUTS = ROOT / "outputs"

# 变声遥控器（V1.1）：变声本体在另一个项目里，这里只负责拉起/停掉它。
# 位置可以用环境变量 LFS_VOICE_PROJECT 改（默认 C:\AI\ai-avatar-live）。
sys.path.insert(0, str(Path(__file__).resolve().parent))
import voice_control  # noqa: E402
# 变声后端（2026-12-15 换掉）：**本地 RVC v2 变声服务**（C:\AI\voice-changer，
# 端口 14101，HTTP API）。原来的 Seed-VC 模型链 + 本项目「直接处理」DSP 链
# 实测都不好用（DSP 链调了两天还是不对），换成它 —— 详见 scripts\voice_rvc.py。
import voice_rvc  # noqa: E402
# 虚拟摄像头设备名的唯一真源（2026-12-16：改名以绕过腾讯 LiteAV 的按名过滤，
# 详见 scripts\vcam_device.py 的说明）
import vcam_device  # noqa: E402

VCAM_DEVICE_NAME = vcam_device.device_name()          # 外部枚举名（腾讯看到的）
VCAM_PRODUCER_NAME = vcam_device.PRODUCER_NAME        # 生产者名（pyvirtualcam 只认这个）


# ---- OBS 虚拟摄像头护栏（2026-12-16）----
# OBS 本体（scripts\obs_bridge.py 那条路）也能驱动**同一个**虚拟摄像头设备。
# 两个生产者同时用 → 设备反复 close/open → 客户端撞上「开着但没帧」→ 对方黑屏。
# 所以 WebUI 起推流前要问 OBS 要不要让位。
def _obs_virtualcam_active() -> bool:
    """OBS 的虚拟摄像头输出是否处于激活状态（查不到就算 False，不挡路）。"""
    try:
        import obs_bridge
        w = obs_bridge.ws_connect()
        if not w:
            return False
        try:
            st = w.request("GetVirtualCamStatus")
            return bool(st.get("outputActive"))
        finally:
            w.close()
    except Exception:
        return False


def _obs_stop_virtualcam() -> bool:
    """让 OBS 把虚拟摄像头输出关掉，把设备让给 pyvirtualcam。"""
    try:
        import obs_bridge
        w = obs_bridge.ws_connect()
        if not w:
            return False
        try:
            w.request("StopVirtualCam")
            return True
        finally:
            w.close()
    except Exception:
        return False


def _obs_sync_resolution(width: int, height: int) -> str:
    """把 OBS 的画布 + facecam 浏览器源同步到管线的采集分辨率（2026-12-16 补）。

    背景（paul 实测「调低又调回来，效果变差、帧率上去了」）：
      OBS 那一路的分辨率有三层，以前互不同步：
        ① 管线采集分辨率（WebUI 下拉框 → faceswap --width/--height）
        ② OBS 画布（SetVideoSettings base/output）
        ③ facecam 的浏览器源尺寸（browser_source 的 width/height）
      ②③ 以前只有 obs_vcam_switch.py 会改，而且写死 640×480 →
      管线调回 1280×720 后 OBS 仍是 640×480，画面被放大变糊。

    只在 OBS 在跑、且「OBS 虚拟摄像头正开着」或「当前场景就是 facecam」时才动它；
    OBS 没跑 / 当前不是 facecam 场景 → 什么都不做，返回 ""。
    返回一句话结果（给调用方打日志）；没有需要同步的也返回 ""。
    """
    try:
        import obs_bridge
        w = obs_bridge.ws_connect()
        if not w:
            return ""
        try:
            active = bool(w.request("GetVirtualCamStatus").get("outputActive"))
            cur_scene = w.request("GetSceneList").get("currentProgramSceneName") or ""
            if not active and cur_scene != "facecam":
                return ""
            vs = w.request("GetVideoSettings")
            cw = int(vs.get("baseWidth") or 0)
            ch = int(vs.get("baseHeight") or 0)
            ow = int(vs.get("outputWidth") or 0)
            oh = int(vs.get("outputHeight") or 0)
            if (cw, ch, ow, oh) == (width, height, width, height):
                # 画布已经对了，但浏览器源尺寸可能还是旧的 → 仍校准一次（很便宜）
                obs_bridge._apply_res_to_facecam(w, width, height)
                return f"OBS 画布已是 {width}×{height}（facecam 浏览器源已校准）"
            if active:
                # ⚠ OBS 在输出激活时不允许改视频设置 → 先关，改完再开
                w.request("StopVirtualCam")
                time.sleep(0.8)
            r = w.request("SetVideoSettings",
                          baseWidth=width, baseHeight=height,
                          outputWidth=width, outputHeight=height)
            if "__error__" in r:
                if active:
                    w.request("StartVirtualCam")
                return f"OBS 画布没改成（{r.get('__error__')}），虚拟摄像头已按原样恢复"
            obs_bridge._apply_res_to_facecam(w, width, height)
            if active:
                time.sleep(0.6)
                w.request("StartVirtualCam")
                time.sleep(0.6)
            return (f"OBS 画布已从 {cw}×{ch} 同步到 {width}×{height}"
                    + ("（虚拟摄像头已按新画布重开）" if active else ""))
        finally:
            w.close()
    except Exception as e:  # noqa: BLE001
        return f"OBS 分辨率同步跳过：{type(e).__name__}: {e}"


def _python_for_children() -> Path:
    """拉子进程用的 Python 解释器。

    ⚠ 2026-12-13 修掉的真 bug：原来写死 `ROOT\\.venv\\Scripts\\python.exe`。
    交付包**不含 .venv**（接收方自己建，且不保证建在项目目录里）→ 一启动管线就
    「起不来」（文件不存在）。现在改成**跟随当前解释器**：
      - 普通 python.exe → 直接用它
      - pythonw.exe（无控制台启动）→ 用同目录的 python.exe（子进程 stdout 重定向到日志文件，
        两种都行；用 python.exe 更保险，万一子进程要读控制台输入）
    """
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        sib = exe.with_name("python.exe")
        if sib.exists():
            return sib
    return exe


PY = _python_for_children()

# 起子进程时的「不要窗口」标志（Windows）。
# ⚠ 2026-12-14 踩到并修掉：powershell / taskkill / ffmpeg 都是**控制台程序**，
#   不加这个标志就会在桌面弹终端窗口；页面每秒刷状态 → 一直弹（paul 反馈过）。
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

WEBUI_PORT = 13008
PIPE_PORT = 13005          # 换脸管线的 MJPEG 出口端口
LOOPBACK_PORT = 13007      # 「设备回路」预览：把虚拟摄像头读回来的 MJPEG 出口
LIVE_STATS = OUTPUTS / "live_stats.json"
VCAM_STATS = OUTPUTS / "vcam_stats.json"
LOOPBACK_STATS = OUTPUTS / "loopback_stats.json"
VOICE_PREFS = OUTPUTS / "voice_prefs.json"   # 变声设置（输出线/档位/拾音），落盘防丢
UPLOADED_FACES = OUTPUTS / "uploaded_faces.json"   # 上传的脸（名字不匹配 source_face* 时登记在这）
SWAP_FLAG = OUTPUTS / "swap_on.flag"   # 存在=换脸开启，不存在=直通原画面
# 左右翻转的运行时开关（三档，单文件内容 = 当前档位）
#   none    = 不翻转
#   preview = 只翻「我在页面上看到的预览」（管线不动，页面 CSS 翻）
#   output  = 整路画面左右镜像（推给 OBS/微信 的也是镜像的；管线里 cv2.flip）
FLIP_FLAG = OUTPUTS / "flip.flag"
# 唇音对齐：画面延迟多少毫秒去迁就变声的延迟（文件内容 = 毫秒，0 = 不延迟）
VIDEO_DELAY_FLAG = OUTPUTS / "video_delay.flag"
# 实测的变声链路端到端延迟（输入 → Voicemeeter B1 母线），用来对齐嘴和声。
# 2026-12-15 换成 RVC v2 服务后实测 **222 ms**；旧的 240 是 Seed-VC/DSP 链的数。
VOICE_LATENCY_MS = 222
# 噪声门限（=「灵敏度」）默认值：-99 = 关闭（行为与以前完全一样）
RVC_DEFAULT_GATE = -99.0
FLIP_MODES = ("none", "preview", "output")
FLIP_LABELS = {
    "none": "翻转：不翻转",
    "preview": "翻转：只翻我看的预览",
    "output": "翻转：连输出一起翻",
}
PIPE_LOG = LOGS / "webui_pipeline.log"
VCAM_LOG = LOGS / "webui_vcam.log"
LOOPBACK_LOG = LOGS / "webui_loopback.log"
# 变声服务（14101）的日志：变声本体在别的进程里，日志在它那儿
VOICE_LOG = LOGS / "voice_service.log"
MONITOR_LOG = LOGS / "webui_voice_monitor.log"
PID_FILE = LOGS / "webui.pid"

# 试听：采集设备声音并流给网页的小服务（独立进程，跑在变声项目那个 .venv-rvc 里）
MONITOR_PORT = 13006

# 变声项目（另一个项目）：.venv-rvc 解释器 + seedvc_live.py / rvc_live.py + voices.json
VOICE_PROJECT = voice_control.VoiceProject()

# ---- RVC 变声服务（14101）的默认参数 ---------------------------------------
# 这些值是**另一个会话实测出来的**（见 C:\AI\voice-changer\logs\*.txt）：
#   · block_ms=200：块长下限受推理耗时约束（ctx=0.1 时推理 60~85 ms/块），
#     150 是甜点，200 更稳（实测丢弃 3~7 块 / 50 秒，输出欠载 0）。
#   · gain=3.0：麦克风电平低，要放大才够响；服务里超过 0.95 会自动 tanh 限幅。
#   · ctx=0.1：推理上下文，越小越快越省显存。
#   · index_rate=0.75：FAISS 索引比例，越高越贴近目标音色，也越容易出金属味。
#   · api=0（MME）：输出端必须走 MME —— Voicemeeter 的 WASAPI 条目是 48 kHz，
#     而麦克风是 44.1 kHz，块级写会不稳。
RVC_DEFAULT_MODEL = "TalkTalkAI"
RVC_DEFAULT_PITCH = 12          # 半音（正=升调）。+12 = 男声→女声
RVC_DEFAULT_INDEX_RATE = 0.75
RVC_DEFAULT_BLOCK_MS = 200
RVC_DEFAULT_CTX = 0.1
RVC_DEFAULT_GAIN = 3.0
RVC_DEFAULT_OUTPUT = "Voicemeeter Input"

SOURCE_GLOBS = ("source_face*.jpg", "source_face*.png", "source_portrait.jpg")


# --------------------------------------------------------------------------- 状态
class State:
    """进程状态 + 锁。所有 API 都在同一把锁下改状态。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.pipe: subprocess.Popen | None = None
        self.pipe_cmd: list[str] = []
        self.pipe_started_at = 0.0
        self.vcam: subprocess.Popen | None = None
        self.vcam_cmd: list[str] = []
        self.vcam_started_at = 0.0
        self.vcam_device = ""
        self.loopback: subprocess.Popen | None = None
        self.loopback_cmd: list[str] = []
        self.loopback_started_at = 0.0
        self.loopback_device = ""
        # ---- 变声（RVC 变声服务，14101）--------------------------------
        # 变声本体跑在**另一个进程**里（变声服务），这里只做遥控 + 记参数。
        # 服务本身可能是 paul 自己开的（那样我们就不该替它关掉）。
        self.rvc_service: subprocess.Popen | None = None   # 我们自己拉起来的服务进程
        self.rvc_model = RVC_DEFAULT_MODEL   # 音色（RVC v2 模型名）
        self.rvc_pitch = RVC_DEFAULT_PITCH   # 变调（半音，正=升调）
        self.rvc_index_rate = RVC_DEFAULT_INDEX_RATE   # 音色相似度（索引比例）
        self.rvc_input = ""                  # 拾音设备（空 = 跟随系统默认）
        self.rvc_output = RVC_DEFAULT_OUTPUT  # 输出到哪条 Voicemeeter 虚拟线
        self.rvc_gate_dbfs = RVC_DEFAULT_GATE  # 噪声门限（dBFS，-99 = 关闭）
        self.rvc_output2 = ""                # 第二路输出（自己听）：空 = 不开
        self.rvc_block_ms = RVC_DEFAULT_BLOCK_MS
        self.rvc_ctx = RVC_DEFAULT_CTX
        self.rvc_gain = RVC_DEFAULT_GAIN
        self._load_voice_prefs()
        # 试听：采集设备声音给网页听（独立子进程）
        self.monitor: subprocess.Popen | None = None
        self.monitor_device = ""
        self.monitor_key = ""
        self.monitor_log = None
        self.source = "source_face_front.jpg"
        self.pipe_opts: dict = {}      # 上次启动管线的选项（切面孔时要沿用）
        self.switching = False         # 正在切面孔（防止连点两次打架）
        self.last_error = ""
        # 「用户希望它开着」——用来区分「被用户主动关掉」和「进程自己死了」。
        # 看门狗只恢复 wanted=True 但进程没了的东西（见 watchdog）。
        self.pipe_wanted = False
        self.vcam_wanted = False
        self.loopback_wanted = False
        self._wd_last = 0.0
        # 子进程的日志句柄必须留着（局部变量会被 GC 关掉 → 子进程写不进去）
        self.pipe_log = None
        self.vcam_log = None
        self.loopback_log = None

    # ---- 换脸开关（直通模式）----
    def swap_enabled(self) -> bool:
        """换脸是否开启。管线没跑 → False（本来就没画面可换）。"""
        if not self.pipe_running():
            return False
        return SWAP_FLAG.exists()

    def set_swap(self, on: bool) -> tuple[bool, str]:
        """运行时切「换脸 / 直通原画面」，**不重启管线**（模型不用重新加载）。"""
        with self.lock:
            if not self.pipe_running():
                return False, "换脸管线没在跑，先启动换脸"
            try:
                if on:
                    SWAP_FLAG.parent.mkdir(parents=True, exist_ok=True)
                    SWAP_FLAG.write_text("on", encoding="utf-8")
                    return True, "已开启换脸（画面切回换脸后）"
                SWAP_FLAG.unlink(missing_ok=True)
                return True, "已关闭换脸（直通原始画面，管线继续跑）"
            except OSError as e:
                return False, f"写开关文件失败: {e}"

    # ---- 左右翻转（三档）----
    def flip_mode(self) -> str:
        """当前翻转档位：none / preview / output。文件不存在或内容不认识 → none。"""
        try:
            if not FLIP_FLAG.exists():
                return "none"
            v = FLIP_FLAG.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            return "none"
        return v if v in FLIP_MODES else "none"

    def set_flip(self, mode: str) -> tuple[bool, str]:
        """切翻转档位，**不重启管线**（管线每帧 stat 一次开关文件）。

        - preview：只有页面 CSS 翻 → 管线没在跑也能用
        - output ：管线在最终画面上 cv2.flip → 必须管线在跑
        """
        with self.lock:
            mode = (mode or "none").strip()
            if mode not in FLIP_MODES:
                return False, f"不认识的档位: {mode}"
            if mode == "output" and not self.pipe_running():
                return False, "换脸管线没在跑（output 档要管线在最终画面上翻）"
            try:
                FLIP_FLAG.parent.mkdir(parents=True, exist_ok=True)
                FLIP_FLAG.write_text(mode, encoding="utf-8")
            except OSError as e:
                return False, f"写翻转开关文件失败: {e}"
            return True, FLIP_LABELS[mode]

    # ---- 唇音对齐（画面延迟，迁就变声的延迟）----
    def video_delay_ms(self) -> int:
        """当前生效的画面延迟（毫秒）。文件不存在或内容不认识 → 0。"""
        try:
            if not VIDEO_DELAY_FLAG.exists():
                return 0
            v = VIDEO_DELAY_FLAG.read_text(encoding="utf-8", errors="ignore").strip()
            return max(0, min(int(float(v or 0)), 3000))
        except (OSError, ValueError):
            return 0

    def set_video_delay(self, ms: int) -> tuple[bool, str]:
        """设定画面延迟毫秒（唇音对齐）。**运行时生效**，不用重启管线。"""
        with self.lock:
            try:
                ms = max(0, min(int(float(ms)), 3000))
            except (TypeError, ValueError):
                return False, "延迟必须是一个数字（毫秒）"
            try:
                VIDEO_DELAY_FLAG.parent.mkdir(parents=True, exist_ok=True)
                VIDEO_DELAY_FLAG.write_text(str(ms), encoding="utf-8")
            except OSError as e:
                return False, f"写延迟开关失败: {e}"
            if ms == 0:
                return True, "唇音对齐：关闭（画面不延迟）"
            return True, (
                f"唇音对齐：画面整体晚 {ms} ms 输出"
                f"（用来追上传声的延迟；先用 500 ms 一档，再按嘴型上下微调）"
            )

    # ---- 切换面孔 / 面孔管理 ----
    def switch_face(self, opts: dict) -> tuple[bool, str]:
        """切到另一张脸：完全停止管线 → 选新面孔 → 重新启动换脸。

        为什么要「完全停止」再起：换脸模型在启动时就绑定了源脸，
        不重启的话还是旧脸；重启一次模型要 1~2 秒，这是这条路的固有代价。

        注意：**等待都放在锁外面**，否则这几秒里 /api/state 也拿不到，
        页面的 FPS/状态会卡住不动。
        """
        with self.lock:
            if self.switching:
                return False, "正在切换中，稍等一下"
            src = opts.get("source") or self.source
            if not (ASSETS / src).exists():
                return False, f"源脸不存在: {src}"
            self.switching = True
            was_running = self.pipe_running()
            if was_running:
                self.stop_pipe()
        try:
            return self._switch_face_run(src, opts, was_running)
        finally:
            with self.lock:
                self.switching = False

    def _switch_face_run(self, src: str, opts: dict, was_running: bool) -> tuple[bool, str]:
        time.sleep(2.0)   # 锁外：等摄像头真正释放（MSMF 释放比想象中慢）

        with self.lock:
            o = dict(self.pipe_opts)
            o.update({k: v for k, v in opts.items() if v not in (None, "")})
            o["source"] = src
            ok, msg = self.start_pipe(o)
            if not ok:
                return False, "切换面孔失败：" + msg

        # 锁外：等到**真的出帧**再报成功（开摄像头可能重试到 6 秒，
        # 只看「进程还在」会误报成功）
        deadline = time.time() + 20.0
        while time.time() < deadline:
            with self.lock:
                alive = self.pipe_running()
            if not alive:
                tail = " / ".join(read_log(PIPE_LOG, 3))
                return False, f"切换面孔失败（管线起不来）：{tail}"
            frames = 0
            if LIVE_STATS.exists():
                try:
                    frames = int(json.loads(LIVE_STATS.read_text(encoding="utf-8")).get("frames") or 0)
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    frames = 0
            if frames > 0:
                return True, f"已切换到 {src}" + ("（管线重启了一次）" if was_running else "（管线已启动）")
            time.sleep(0.5)
        return False, f"切换面孔失败：管线起来了但一直没出帧（检查管线日志）"

    def delete_source(self, name: str) -> tuple[bool, str]:
        """删除当前选中的面孔。**可恢复**：移到 assets\\..\\.trash，不真删。"""
        with self.lock:
            if self.switching:
                return False, "正在切换中，稍等一下"
            if not name or "/" in name or "\\" in name or ".." in name:
                return False, "文件名不合法"
            f = ASSETS / name
            if not f.exists():
                return False, f"文件不存在: {name}"
            if not any(f.match(g) for g in SOURCE_GLOBS) and name not in read_uploaded_faces():
                return False, "只能删除源脸文件（source_face*.jpg/png、source_portrait.jpg，或上传过的脸）"
            extra = ""
            if self.pipe_running() and self.source == name:
                self.stop_pipe()
                extra = "（正在用它跑管线，管线已停）"
            trash = ROOT / ".trash"
            trash.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            dst = trash / f"{Path(name).stem}_{stamp}{Path(name).suffix}"
            try:
                shutil.move(str(f), str(dst))
            except OSError as e:
                return False, f"删除失败: {e}"
            uploads = [n for n in read_uploaded_faces() if n != name]
            write_uploaded_faces(uploads)
            if self.source == name:
                self.source = ""
            return True, f"已删除 {name}{extra}（移到 .trash\\{dst.name}，可以撤销）"

    def undo_delete(self, trash_name: str) -> tuple[bool, str]:
        """把刚才删掉的面孔放回 assets\\。"""
        with self.lock:
            if not trash_name or "/" in trash_name or "\\" in trash_name or ".." in trash_name:
                return False, "文件名不合法"
            src = ROOT / ".trash" / trash_name
            if not src.exists():
                return False, "撤销失败：找不到那条记录"
            stem = Path(trash_name).stem
            # 去掉 _时间戳 后缀，还原原名
            orig = stem.rsplit("_", 1)[0] + Path(trash_name).suffix
            dst = ASSETS / orig
            n = 1
            while dst.exists():
                orig = f"{stem.rsplit('_', 1)[0]}_{n}{Path(trash_name).suffix}"
                dst = ASSETS / orig
                n += 1
            try:
                shutil.move(str(src), str(dst))
            except OSError as e:
                return False, f"撤销失败: {e}"
            # 恢复的是上传过的脸（名字不匹配 source_face*）→ 重新登记，否则列表里看不见
            if not any(dst.match(g) for g in SOURCE_GLOBS):
                uploads = [n for n in read_uploaded_faces() if n != dst.name]
                uploads.append(dst.name)
                write_uploaded_faces(uploads)
            return True, f"已恢复 {dst.name}"

    # ---- 管线 ----
    def pipe_running(self) -> bool:
        return self.pipe is not None and self.pipe.poll() is None

    def start_pipe(self, opts: dict) -> tuple[bool, str]:
        with self.lock:
            if self.pipe_running():
                return False, "换脸已经在跑了"
            # 别的进程也在跑换脸管线 → 同一个摄像头被两个进程同时用会 native 崩
            # （实测退出码 0xC0000102，崩在第一次读帧），所以先拦住，
            # 别去制造一个注定要崩、还查不出原因的进程。
            others = [p for p in self.other_pipeline_pids()
                      if self.pipe is None or p != self.pipe.pid]
            if others:
                return False, (
                    f"已经有别的换脸管线在跑（pid {', '.join(str(p) for p in others)}）——"
                    f"同一个摄像头不能被两个进程同时用，会直接崩。"
                    f"先把它停掉（stop_webui.bat 或「完全停止」）再启动。"
                )
            src = opts.get("source") or self.source
            if not (ASSETS / src).exists():
                return False, f"源脸不存在: {src}"
            bad = _compile_check("faceswap.py")
            if bad:
                return False, bad
            self.source = src
            # 换脸开关文件先建好（存在=换脸），管线起来就是「换脸中」
            try:
                SWAP_FLAG.parent.mkdir(parents=True, exist_ok=True)
                SWAP_FLAG.write_text("on", encoding="utf-8")
            except OSError as e:
                return False, f"写换脸开关文件失败: {e}"
            # 翻转开关文件：内容 = 当前档位（管线每帧 stat 一次，不用重启就能切）
            # 写当前档位而不是 none → 重启管线（切面孔/断线重连）后档位不变
            try:
                FLIP_FLAG.parent.mkdir(parents=True, exist_ok=True)
                FLIP_FLAG.write_text(self.flip_mode(), encoding="utf-8")
            except OSError as e:
                return False, f"写翻转开关文件失败: {e}"
            cmd = [
                str(PY), str(ROOT / "scripts" / "faceswap.py"),
                "--source", str(ASSETS / src),
                "--input", opts.get("input", "camera:0"),
                # mode=preview：只走 MJPEG 出口，**不写 mp4**（实测省 3.7ms/帧）
                "--mode", "preview",
                "--seconds", "0",
                "--width", str(opts.get("width", 1280)),
                "--height", str(opts.get("height", 720)),
                "--backend", "msmf",
                "--display", f"{opts.get('width', 1280)}x{opts.get('height', 720)}",
                "--mjpeg-port", str(PIPE_PORT),
                "--live-stats", str(LIVE_STATS),
                "--swap-toggle", str(SWAP_FLAG),
                "--flip-toggle", str(FLIP_FLAG),
                # 唇音对齐：画面延迟（毫秒）由开关文件控制，每帧查一次
                "--video-delay-toggle", str(VIDEO_DELAY_FLAG),
                # 页面上就是预览了，不再弹 OpenCV 预览窗口（省掉一次 imshow 的开销）
                "--no-preview",
                "--metrics", str(OUTPUTS / "live_webui_metrics.json"),
            ]
            if opts.get("enhance", True):
                cmd.append("--enhance")
            if opts.get("trt", True):
                cmd.append("--enhance-trt")
            LOGS.mkdir(parents=True, exist_ok=True)
            self._wd_last = time.time()   # 同上：启动期间别让看门狗插手
            # 删掉上一次的 live_stats（它留在磁盘上，新管线还没出帧时会被误读成「已经好了」）
            try:
                LIVE_STATS.unlink(missing_ok=True)
            except OSError:
                pass
            log = open(PIPE_LOG, "ab", buffering=0)
            # ⚠ 这两个文件句柄必须**留在 self 上**：原来是局部变量，函数一返回就被
            # GC 关闭，子进程继承到的写句柄随之失效 → 子进程秒退且**日志一个字都不写**
            # （2026-12-13 实测踩到：页面显示「已启动」，实际管线根本没起来，什么都查不到）
            self.pipe_log = log
            try:
                self.pipe = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                    # ⚠ 必须给子进程**独立的无窗口控制台**：
                    #   继承服务的控制台时，换脸管线会在开摄像头后立刻 native 崩
                    #   （退出码 0xC0000102，日志停在「单帧截图」那一行）。
                    #   同样一条命令在命令行手跑完全正常 → 是「怎么起」的差别，不是参数的差别。
                    #   （vcam_pusher / vcam_loopback 一直带着这个 flag，所以它们没事。）
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as e:  # noqa: BLE001
                return False, f"起不来: {e}"
            self.pipe_cmd = cmd
            self.pipe_started_at = time.time()
            self.pipe_opts = {
                "source": src,
                "enhance": bool(opts.get("enhance", True)),
                "trt": bool(opts.get("trt", True)),
                "width": int(opts.get("width", 1280)),
                "height": int(opts.get("height", 720)),
            }
            self.last_error = ""
            self.pipe_wanted = True
        # 起来没有？模型加载要十几秒，所以这里只看**是不是秒退**。
        # 秒退 = 参数写错/摄像头打不开/端口被占 —— 这种情况以前是「已启动然后没动静」，
        # 用户完全看不到原因。现在直接把退出码和日志尾巴报出来。
        time.sleep(2.0)
        if self.pipe is not None and self.pipe.poll() is not None:
            code = self.pipe.returncode
            tail = ""
            try:
                if PIPE_LOG.exists():
                    tail = PIPE_LOG.read_bytes()[-600:].decode("utf-8", "replace").strip()
            except OSError:
                tail = ""
            self.pipe = None
            msg = f"换脸管线起来就退出了（退出码 {code}）"
            if tail:
                msg += "：" + tail.splitlines()[-1][:200]
            print(f"[webui] {msg}", flush=True)
            return False, msg
        # 管线起来了 → 把「下游」的分辨率一起对齐（2026-12-16 加）：
        #   · OBS 画布 + facecam 浏览器源（OBS 没跑 / 当前不是 facecam 场景 → 空操作）
        #   · 正在推的虚拟摄像头（pyvirtualcam 的宽高是**打开设备那一刻**写进设备的；
        #     管线换了档位而推流不重开 → 设备对外还是旧档，画面被缩放 → 看着像没生效）
        w_new = int(self.pipe_opts.get("width", 1280))
        h_new = int(self.pipe_opts.get("height", 720))
        sync_msg = _obs_sync_resolution(w_new, h_new)
        if sync_msg:
            print(f"[webui] {sync_msg}", flush=True)
        vcam_msg = self._resync_vcam_res(w_new, h_new)
        if vcam_msg:
            print(f"[webui] {vcam_msg}", flush=True)
        return True, "已启动"

    def stop_pipe(self) -> tuple[bool, str]:
        with self.lock:
            self.pipe_wanted = False
            if not self.pipe_running():
                self.pipe = None
                return False, "本来就没在跑"
            _kill_tree(self.pipe)
            self.pipe = None
            # 清掉换脸开关，避免下次启动时状态是「关」
            try:
                SWAP_FLAG.unlink(missing_ok=True)
            except OSError:
                pass
            return True, "已停止"

    # ---- 变声（遥控另一个项目里的实时变声链路）----
    # ---- 变声（RVC 变声服务，端口 14101）---------------------------------
    # 变声本体是**另一个进程**：C:\AI\voice-changer\server\app.py（FastAPI，
    # 本地 RVC v2，GPU）。这里只做三件事：保证它在跑、把参数递给它、
    # 把它的状态读回来。
    #
    # 为什么换掉原来的两条链（2026-12-15）：
    #   · Seed-VC 模型链（ai-avatar-live）：音色靠自己录的参考音频，效果一般
    #   · 「直接处理」DSP 链（本项目）：调了两天还是不对（音高不实、母线一断就哑）
    # RVC 服务的实测数据齐（另一个会话测的）：
    #   每块 60~85 ms、输出欠载 0、端到端 ≈222 ms、Voicemeeter Input→B1 自检通过。

    def voice_service_alive(self) -> bool:
        """变声服务在不在（探活；2 秒超时，别让页面卡住）。"""
        return voice_rvc.service_alive(timeout=2.0)

    def voice_running(self) -> bool:
        """实时变声会话在不在（问服务，不是问本地进程）。"""
        try:
            return bool(voice_rvc.status(timeout=3.0).get("running"))
        except Exception:  # noqa: BLE001
            return False

    def ensure_voice_service(self) -> tuple[bool, str]:
        """服务没在跑就把它拉起来（自动，不问人）。

        paul 的偏好：反复用的工具链要「最宽松的免确认模式」——
        每次都来问等于半自动。
        """
        if voice_rvc.service_alive(timeout=2.0):
            return True, "变声服务已在运行"
        ok, msg = voice_rvc.start_service(str(LOGS / "voice_service.log"))
        if ok:
            print(f"[webui] {msg}", flush=True)
        return ok, msg

    # ---- 设备（**以变声服务为唯一权威**：它在本进程里查设备，不卡、不漏进程）----
    def voice_devices(self) -> dict:
        """设备清单（服务没在跑就现拉起来）。"""
        if not voice_rvc.service_alive(timeout=1.5):
            ok, _ = self.ensure_voice_service()
            if not ok:
                return {"devices": [], "default_input": -1, "default_output": -1}
        return voice_rvc.devices(timeout=10.0)

    def voice_outputs(self) -> list[dict]:
        """Voicemeeter 的虚拟声卡线（变声往哪条写）。"""
        return voice_rvc.virtual_outputs(self.voice_devices())

    def voice_inputs(self) -> list[dict]:
        """能收声音的设备（拾音用）。"""
        return voice_rvc.input_devices(self.voice_devices())

    def monitor_sources(self) -> list[dict]:
        """试听源：原声（各个麦克风）+ 变声后（B1 母线）。"""
        srcs = []
        for d in self.voice_inputs():
            srcs.append({
                "key": f"mic:{d['index']}",
                "label": f"原声：{d['name']}",
                "device": d["name"],
                "note": f"采样率 {d.get('samplerate')} Hz",
            })
        srcs.append({
            "key": "converted",
            "label": "变声后（B1 母线）",
            "device": "Voicemeeter Out B1",
            "note": "变声链路真正送出去的那一路",
        })
        return srcs

    # ---- 实时变声 --------------------------------------------------------
    def start_voice(self) -> tuple[bool, str]:
        """开实时变声：麦克风 → RVC → Voicemeeter 虚拟线。

        ⚠ 顺序：先保证服务和 Voicemeeter 都在（没有 B1 母线 → 变声后听不见，
        这是 2026-12-15 晚上踩过的坑），再交给服务开实时会话。
        """
        with self.lock:
            ok, msg = self.ensure_voice_service()
            if not ok:
                return False, msg
            if not voice_control.voicemeeter_running(max_age=0.0):
                ok_vm, vm_msg = voice_control.start_voicemeeter()
                if not ok_vm:
                    return False, ("Voicemeeter 没在跑，而且自动启动也失败了：\n" + vm_msg)
                time.sleep(2.5)      # 等它把音频设备开出来
            cfg = {
                "model": self.rvc_model,
                "pitch": self.rvc_pitch,
                "index_rate": self.rvc_index_rate,
                # 拾音：空 = 跟随系统默认
                "input": self.rvc_input or "default",
                "input_api": -1,
                "output": self.rvc_output or RVC_DEFAULT_OUTPUT,
                # ⚠ 输出端必须走 **MME(api=0)**：Voicemeeter 的 WASAPI 条目是 48 kHz，
                #   而麦克风是 44.1 kHz → 采样率对不上，块级写会不稳。
                "api": 0,
                "output_api": 0,
                "block_ms": self.rvc_block_ms,
                "ctx": self.rvc_ctx,
                "gain": self.rvc_gain,
                "out_channels": 0,
                "out_rate": 0,
                # 噪声门限（灵敏度）：输入块电平低于它就当噪音，不送模型
                "noise_gate_dbfs": self.rvc_gate_dbfs,
                # 第二路输出（tee）：变声声音**额外**送到这个物理播放设备（自己听）
                "output2": self.rvc_output2 or "",
                # 副路用 WASAPI（端点延迟 6.7ms）；MME 是 192ms，
                # 大块写容易让设备缓冲欠载 → 耳朵里出现"哒哒哒"（2026-12-15 实测）
                "output2_api": 0,
            }
        try:
            st = voice_rvc.start_realtime(cfg, timeout=150.0)
        except Exception as e:  # noqa: BLE001
            return False, f"变声起不来：{e}"
        if st.get("state") != "running":
            return False, f"变声起不来：{st.get('error') or '未知原因'}"
        self._save_voice_prefs()
        return True, ("变声已启动（模型加载 + 预热，约 10~20 秒后出声；"
                      "端到端延迟约 220 毫秒）")

    def stop_voice(self) -> tuple[bool, str]:
        """停实时变声（麦克风释放）。"""
        try:
            voice_rvc.stop_realtime(timeout=30.0)
        except Exception as e:  # noqa: BLE001
            return False, f"停变声失败：{e}"
        return True, "变声已停止（麦克风已释放）"

    def set_voice_params(self, model: str | None = None, pitch: int | None = None,
                         index_rate: float | None = None,
                         noise_gate_dbfs: float | None = None) -> tuple[bool, str]:
        """热切换音色 / 变调 / 相似度。

        · **变调 / 相似度**：真热切换 —— 服务里的模型池换引擎参数，
          下个处理块就生效（不用重启实时会话）。
        · **换音色**：⚠ 必须重启实时会话 —— 服务里的实时会话在启动时
          就把引擎对象抓在手里了（`core/realtime.py` 的 `engine = self.pool.engine`），
          模型池换引擎**不会**让正在跑的会话用上新引擎。
          所以这里换完音色后重启一次会话（约 10 秒）。
        """
        with self.lock:
            model_changed = False
            if model:
                names = {str(m.get("name")) for m in self.voice_models()}
                if names and model not in names:
                    return False, f"没有这个音色：{model}"
                model_changed = (model != self.rvc_model)
                self.rvc_model = model
            if pitch is not None:
                self.rvc_pitch = max(-24, min(24, int(pitch)))
            if index_rate is not None:
                self.rvc_index_rate = max(0.0, min(1.0, float(index_rate)))
            if noise_gate_dbfs is not None:
                self.rvc_gate_dbfs = max(-99.0, min(0.0, float(noise_gate_dbfs)))
            self._save_voice_prefs()
            model_name, pit, rate = self.rvc_model, self.rvc_pitch, self.rvc_index_rate
            running = self.voice_running()
        try:
            only_gate = (model is None and pitch is None and index_rate is None
                         and noise_gate_dbfs is not None)
            if only_gate:
                # ⚠ 只改门限 → **不要传 model**（服务收到 model 会重载引擎，~7 秒）
                r = voice_rvc.set_voice(noise_gate_dbfs=self.rvc_gate_dbfs, timeout=30.0)
            else:
                r = voice_rvc.set_voice(model=model_name, pitch=pit, index_rate=rate,
                                        timeout=120.0)
        except Exception as e:  # noqa: BLE001
            return False, f"换音色失败：{e}"
        msg = (f"已切到「{model_name}」（{pit:+d} 个半音，"
               f"加载 {float(r.get('load_ms', 0)):.0f} 毫秒）")
        if model_changed and running:
            ok, m2 = self.start_voice()
            if not ok:
                return False, msg + "，但重启实时会话失败：" + m2
            return True, msg + "，实时会话已重启（约 10 秒后恢复）"
        return True, msg

    def set_voice_output(self, device: str) -> tuple[bool, str]:
        """换输出到哪条虚拟声卡线（链在跑的话要重启一次）。"""
        with self.lock:
            device = (device or "").strip()
            if device:
                names = [d["name"] for d in self.voice_outputs()]
                if names and device not in names:
                    return False, f"这个虚拟声卡线不存在：{device}"
            changed = device != self.rvc_output
            self.rvc_output = device or RVC_DEFAULT_OUTPUT
            self._save_voice_prefs()
            running = self.voice_running()
        if changed and running:
            ok, msg = self.start_voice()
            return ok, ("输出已换成「" + self.rvc_output + "」：" if ok
                        else "换输出失败：") + msg
        return True, f"输出线已设为「{self.rvc_output}」" + ("（下次启动变声时生效）"
                                                          if not running else "")

    def set_voice_output2(self, device: str) -> tuple[bool, str]:
        """改「自己听」那一路（变声声音额外写到哪个物理播放设备）。

        ⚠ 要**重启实时会话**才生效（副输出流是会话启动时打开的）。
        """
        with self.lock:
            device = (device or "").strip()
            if device and device != "default":
                names = [d["name"] for d in voice_rvc.playback_devices(self.voice_devices())]
                if names and device not in names:
                    return False, f"这个播放设备不存在：{device}"
            changed = device != self.rvc_output2
            self.rvc_output2 = device
            self._save_voice_prefs()
            running = self.voice_running()
        if changed and running:
            ok, msg = self.start_voice()
            return ok, ("自己听那一路已换成「" + (device or "关闭") + "」：" if ok
                        else "换输出失败：") + msg
        return True, ("自己听那一路已设为「" + (device or "关闭") + "」"
                      + ("（下次启动变声时生效）" if not running else ""))

    def set_voice_input(self, device: str) -> tuple[bool, str]:
        """换拾音设备（空 = 跟随系统默认；链在跑的话要重启一次）。"""
        with self.lock:
            device = (device or "").strip()
            if device:
                names = [d["name"] for d in self.voice_inputs()]
                if names and device not in names:
                    return False, f"这个拾音设备不存在：{device}"
            changed = device != self.rvc_input
            self.rvc_input = device
            self._save_voice_prefs()
            running = self.voice_running()
        if changed and running:
            ok, msg = self.start_voice()
            return ok, ("拾音设备已换成「" + (device or "跟随系统默认") + "」："
                        if ok else "换拾音设备失败：") + msg
        return True, ("拾音设备已设为「" + (device or "跟随系统默认") + "」"
                      + ("（下次启动变声时生效）" if not running else ""))

    # ---- 音色表（服务侧的模型清单）----------------------------------------
    def voice_models(self) -> list[dict]:
        """可用音色（RVC v2 模型）。

        ⚠ 这个接口很贵（要 torch.load 整个 .pth，5 个模型约 10 秒），
        所以**服务端缓存 60 秒**，页面每秒刷状态也不至于卡住。
        """
        now = time.time()
        if now - getattr(self, "_models_at", 0) < 60.0 and getattr(self, "_models", None):
            return self._models
        if not voice_rvc.service_alive(timeout=1.5):
            ok, _ = self.ensure_voice_service()
            if not ok:
                return []
        try:
            ms = voice_rvc.models(timeout=60.0)
        except Exception:  # noqa: BLE001
            ms = []
        self._models = ms
        self._models_at = now
        return ms

    # ---- 状态 -------------------------------------------------------------
    def voice_status(self) -> dict:
        """变声状态（页面每秒读一次 → 要快）。"""
        svc_alive = voice_rvc.service_alive(timeout=1.5)
        st = {}
        conf = {}
        if svc_alive:
            try:
                st = voice_rvc.status(timeout=3.0)
            except Exception:  # noqa: BLE001
                st = {}
            try:
                # ⚠ 变调是**热切换**：会话里的 cfg 是**启动那一刻**的快照，
                #   变调之后它不会变 → 显示要从服务的**当前配置**读
                #   （/api/voice 会把新值写回服务的 CONFIG）。
                conf = voice_rvc.get("/api/config", timeout=3.0)
            except Exception:  # noqa: BLE001
                conf = {}
        cfg = st.get("cfg") or {}
        dev = st.get("devices") or {}
        return {
            "backend": "rvc",
            "service_running": svc_alive,
            "service_port": voice_rvc.PORT,
            "running": bool(st.get("running")),
            "model": conf.get("model") or cfg.get("model") or self.rvc_model,
            "pitch": int(conf.get("pitch", cfg.get("pitch", self.rvc_pitch))),
            "index_rate": float(conf.get("index_rate",
                                         cfg.get("index_rate", self.rvc_index_rate))),
            "block_ms": int(cfg.get("block_ms", self.rvc_block_ms)),
            "ctx": float(cfg.get("ctx", self.rvc_ctx)),
            "gain": float(cfg.get("gain", self.rvc_gain)),
            "input": cfg.get("input") or (self.rvc_input or "default"),
            # **实际用的**输出设备名（页面的下拉框按它对齐；
            # 端口名字被 PortAudio 截断，所以要用服务返回的这条，别用配置里的简称）
            "output": (dev.get("output") or {}).get("name") or cfg.get("output") or self.rvc_output,
            "output_spec": cfg.get("output") or self.rvc_output,
            "input_device": (dev.get("input") or {}).get("name", ""),
            "output_device": (dev.get("output") or {}).get("name", ""),
            "engine_sr": dev.get("engine_sr", 0),
            # 噪声门限（灵敏度）+ 输入电平（用来定门限）+ 第二路输出（自己听）
            "noise_gate_dbfs": float(conf.get("noise_gate_dbfs",
                                              cfg.get("noise_gate_dbfs",
                                                      self.rvc_gate_dbfs))),
            "in_db": round(float(st.get("in_db") or 0.0), 1),
            "gated": int(st.get("gated") or 0),
            "out2_blocks": int(st.get("out2_blocks") or 0),
            "output2_spec": cfg.get("output2") or self.rvc_output2,
            "default_output": voice_rvc.default_output_name(self.voice_devices()),
            "playbacks": voice_rvc.playback_devices(self.voice_devices()),
            "error": st.get("error", ""),
            "stats": {
                "blocks": st.get("blocks", 0),
                "avg_proc_ms": round(float(st.get("avg_proc_ms") or 0), 1),
                "max_proc_ms": round(float(st.get("max_proc_ms") or 0), 1),
                "late": st.get("late", 0),
                "underrun": st.get("underrun", 0),
                "limited": st.get("limited", 0),
                "uptime": round(float(st.get("uptime") or 0), 1),
            },
            "voicemeeter": voice_control.voicemeeter_running(),
            "chat_device": voice_control.CHAT_DEVICE,
            "outputs": self.voice_outputs(),
            "inputs": self.voice_inputs(),
            # 页面要用"候选设备列表"（拾音下拉框）
            "input": self.voice_input_info(),
        }

    def voice_input_info(self) -> dict:
        """拾音设备信息（跟随系统 / 手动指定）。"""
        devs = self.voice_inputs()
        default_name = ""
        try:
            default_name = voice_rvc.default_input_name(self.voice_devices())
        except Exception:  # noqa: BLE001
            pass
        cur = self.rvc_input or default_name
        return {
            "follows_system": not self.rvc_input,
            "device": cur,
            "label": ("跟随系统默认" if not self.rvc_input else "手动指定"),
            "candidates": devs,
            "system_default_changed": False,
            "running_device": "",
            "stale_device": "",
        }

    # ---- 设置持久化 -------------------------------------------------------
    def _save_voice_prefs(self) -> None:
        """把变声设置落盘（重启 WebUI 不丢）。"""
        data = {
            "backend": "rvc",
            "model": self.rvc_model,
            "pitch": self.rvc_pitch,
            "index_rate": self.rvc_index_rate,
            "input": self.rvc_input,
            "output": self.rvc_output,
            "noise_gate_dbfs": self.rvc_gate_dbfs,
            "output2": self.rvc_output2,
            "block_ms": self.rvc_block_ms,
            "ctx": self.rvc_ctx,
            "gain": self.rvc_gain,
        }
        try:
            (LOGS / "voice_prefs.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass

    def _load_voice_prefs(self) -> None:
        """读回变声设置。"""
        p = LOGS / "voice_prefs.json"
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        model = str(data.get("model") or "").strip()
        if model:
            self.rvc_model = model
        try:
            self.rvc_pitch = int(data.get("pitch", self.rvc_pitch))
            self.rvc_block_ms = int(data.get("block_ms", self.rvc_block_ms))
            self.rvc_ctx = float(data.get("ctx", self.rvc_ctx))
            self.rvc_gain = float(data.get("gain", self.rvc_gain))
            self.rvc_index_rate = float(data.get("index_rate", self.rvc_index_rate))
        except (TypeError, ValueError):
            pass
        self.rvc_input = str(data.get("input") or "").strip()
        out = str(data.get("output") or "").strip()
        if out:
            self.rvc_output = out
        try:
            self.rvc_gate_dbfs = float(data.get("noise_gate_dbfs", self.rvc_gate_dbfs))
        except (TypeError, ValueError):
            pass
        self.rvc_output2 = str(data.get("output2") or "").strip()

    # ---- 试听（把设备声音流给网页）----
    def monitor_running(self) -> bool:
        return self.monitor is not None and self.monitor.poll() is None

    def start_monitor(self, key: str) -> tuple[bool, str]:
        """起一个采集进程，把某个设备的实时声音流到网页。

        key: mic（原声）/ converted（变声后的 B1 母线）
        """
        with self.lock:
            if self.monitor_running():
                if self.monitor_key == key:
                    # 2026-12-14 修：同一个源已经在监听时，**当成成功**。
                    # 原来这里返回 False，网页端 `if (d.ok)` 就跳过了
                    # "起浏览器端播放"这一步 → 点「重新开始监听」一声不响。
                    return True, "已经在监听了（沿用当前采集）"
                self.stop_monitor()
            srcs = {s["key"]: s for s in self.monitor_sources()}
            if key not in srcs:
                return False, f"没有这个监听源：{key}"
            src = srcs[key]
            # 监听「变声后（B1 母线）」时，Voicemeeter 没在跑 = 母线上没有信号
            # → 监听器会**安安静静地录到一片静音**（2026-12-15 实测踩到）。
            # 这里直接把 Voicemeeter 拉起来，别让"没人听得到"变成无声故障。
            if key == "converted" and not voice_control.voicemeeter_running(max_age=0.0):
                ok_vm, vm_msg = voice_control.start_voicemeeter()
                if ok_vm:
                    time.sleep(2.5)
                else:
                    print(f"[webui] 自动启动 Voicemeeter 失败：{vm_msg}", flush=True)
            script = ROOT / "scripts" / "voice_monitor.py"
            if not script.exists():
                return False, f"找不到监听脚本：{script}"
            if not VOICE_PROJECT.python.exists():
                return False, "找不到变声项目的 Python（.venv-rvc），没法采集音频"
            LOGS.mkdir(parents=True, exist_ok=True)
            cmd = [str(VOICE_PROJECT.python), "-u", str(script),
                   "--device", src["device"], "--port", str(MONITOR_PORT)]
            log = open(MONITOR_LOG, "wb", buffering=0)
            self.monitor_log = log
            try:
                self.monitor = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT,
                    cwd=str(VOICE_PROJECT.project),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as e:  # noqa: BLE001
                return False, f"监听起不来: {e}"
            self.monitor_device = src["device"]
            self.monitor_key = key
            print(f"[webui] 起监听：{key} → {src['device']}（pid {self.monitor.pid}）",
                  flush=True)
        # 等它把端口开起来（采集设备也要一点时间）
        deadline = time.time() + 12.0
        while time.time() < deadline:
            time.sleep(0.4)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{MONITOR_PORT}/state",
                                            timeout=2) as r:
                    if r.status == 200:
                        return True, f"开始监听：{src['label']}（{src['device']}）"
            except Exception:  # noqa: BLE001
                pass
            if self.monitor is not None and self.monitor.poll() is not None:
                tail = ""
                try:
                    if MONITOR_LOG.exists():
                        tail = MONITOR_LOG.read_bytes()[-400:].decode("utf-8", "replace").strip()
                except OSError:
                    pass
                self.monitor = None
                return False, f"监听进程退出了：{tail.splitlines()[-1][:160] if tail else '未知原因'}"
        return True, f"开始监听：{src['label']}（稍等一会儿就有声音）"

    def stop_monitor(self) -> tuple[bool, str]:
        print(f"[webui] 停止监听（device={self.monitor_device}）", flush=True)
        with self.lock:
            if not self.monitor_running():
                self.monitor = None
                return False, "本来就没在监听"
            _kill_tree(self.monitor)
            self.monitor = None
            self.monitor_key = ""
            return True, "已停止监听"

    def monitor_status(self) -> dict:
        with self.lock:
            running = self.monitor_running()
            device = self.monitor_device
            key = self.monitor_key
            # 进程没了但我们还不知道它是怎么没的（2026-12-15 实测：
            # 监听进程会**无日志地消失** —— Windows 事件日志里也没有崩溃记录）
            dead = (self.monitor is not None and self.monitor.poll() is not None)
        if dead and key:
            # 看门狗：监听进程自己退了 → 自动拉起来（paul 说过"重启了也没用"，
            # 这种无声消失最烦人，不能让页面就这么哑掉）
            with self.lock:
                code = self.monitor.poll()
                self.monitor = None
            print(f"[webui] 监听进程退出了（退出码 {code}），自动重启（{key}）", flush=True)
            try:
                self.start_monitor(key)
            except Exception as e:  # noqa: BLE001
                print(f"[webui] 监听自动重启失败：{e}", flush=True)
            with self.lock:
                running = self.monitor_running()
        peak, blocks = 0.0, 0
        peak_recent = 0.0
        dev_rate = 0.0
        if running:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{MONITOR_PORT}/state",
                                            timeout=2) as r:
                    d = json.loads(r.read().decode("utf-8"))
                    peak = d.get("peak", 0.0)
                    # 最近 ~1 秒的峰值 = 页面上的「实时电平」。
                    # peak 是**历史最大值**，母线中途断了它也不掉回 0 →
                    # "听不见"这件事在页面上完全看不出来（2026-12-15 实测的坑）。
                    peak_recent = d.get("peak_recent", 0.0)
                    blocks = d.get("blocks", 0)
                    dev_rate = d.get("in_rate", 0.0)
            except Exception:  # noqa: BLE001
                pass
        return {
            "running": running,
            "key": key,
            "device": device,
            "peak": peak,
            # 实时电平（最近 ~1 秒峰值，0~1 线性幅度）
            "peak_recent": peak_recent,
            "blocks": blocks,
            # 设备**实际**送来的采样率（实测）。和声明的 48 kHz 有出入时，
            # 服务端会做重采样校正；页面把它显示出来，方便一眼看出异常。
            "in_rate": dev_rate,
            "port": MONITOR_PORT,
            "sources": self.monitor_sources(),
        }

    # ---- 虚拟摄像头 ----
    def vcam_running(self) -> bool:
        return self.vcam is not None and self.vcam.poll() is None

    def _vcam_current_res(self) -> tuple[int, int] | None:
        """正在跑的推流进程用的宽高（从它自己的命令行读；读不到返回 None）。"""
        cmd = list(self.vcam_cmd or [])
        try:
            return int(cmd[cmd.index("--width") + 1]), int(cmd[cmd.index("--height") + 1])
        except (ValueError, IndexError):
            return None

    def _resync_vcam_res(self, width: int, height: int) -> str:
        """管线换档位后，把正在推的虚拟摄像头按新档位重开（2026-12-16 补）。

        为什么必须重开：pyvirtualcam 的宽高是**打开设备那一刻**写进设备的
        （虚拟摄像头对外只声明一个分辨率）。管线从 720p 调成 1080p 而推流不动
        → 设备对外还是 720p，vcam_pusher 把 1080p 画面缩回 720p →
        看着像「调了没生效」。这里和 OBS 那条路一样，管线重启后一起对齐。
        """
        if not self.vcam_running():
            return ""
        cur = self._vcam_current_res()
        if cur is None or cur == (width, height):
            return ""
        cmd = list(self.vcam_cmd or [])

        def _arg(name: str, default: str) -> str:
            try:
                return cmd[cmd.index(name) + 1]
            except (ValueError, IndexError):
                return default

        stream = _arg("--stream", f"http://127.0.0.1:{PIPE_PORT}/stream")
        try:
            fps = int(_arg("--fps", "30") or 30)
        except ValueError:
            fps = 30
        device = self.vcam_device or VCAM_PRODUCER_NAME
        had_loop = self.loopback_running()
        self.stop_vcam()
        if had_loop:
            self.stop_loopback()
        time.sleep(0.8)   # 等设备真正释放（否则新推流打不开设备）
        ok, msg = self.start_vcam(
            {"stream": stream, "width": width, "height": height,
             "fps": fps, "device": device},
            auto_loopback=True,
        )
        if not ok:
            return f"虚拟摄像头没能按 {width}×{height} 重开：{msg}"
        return f"虚拟摄像头已按新分辨率 {width}×{height} 重开（原 {cur[0]}×{cur[1]}）"

    def start_vcam(self, opts: dict, auto_loopback: bool = True) -> tuple[bool, str]:
        with self.lock:
            # 任何一次「启动」都把看门狗的冷却重新计时 ——
            # 否则看门狗可能和页面同时起同一个东西，起出两个进程互相抢设备。
            self._wd_last = time.time()
            if self.vcam_running():
                return False, "虚拟摄像头已经在推流了"
            # ⚠ 护栏（2026-12-16）：OBS 本体也在驱动同一个虚拟摄像头时，
            #   这再拉一个 pyvirtualcam 推流进程 → **两个生产者抢同一个设备**
            #   → 设备反复被 close/open → 客户端正好撞上「开着但没帧」的窗口 → 对方黑屏。
            #   所以：先问 OBS 要不要让位，OBS 让位了才起 pyvirtualcam。
            if _obs_virtualcam_active():
                if not opts.get("force"):
                    return False, ("虚拟摄像头现在由 OBS 本体在驱动（OBS 的虚拟摄像头输出是激活的）。"
                                   "两个生产者不能同时用一个设备，否则对方会黑屏。"
                                   "要改用本项目的推流，请先跑 scripts\\obs_vcam_switch.py off，"
                                   "或在请求里带 force=true 强制接管。")
                _obs_stop_virtualcam()
                time.sleep(1.0)
            # ⚠ 生产者名：pyvirtualcam 原生后端只认 "OBS Virtual Camera"（硬编码），
            #   外部枚举名（腾讯看到的）是另一个，两者都指向同一个设备。
            device = opts.get("device") or VCAM_PRODUCER_NAME
            bad = _compile_check("vcam_pusher.py")
            if bad:
                return False, bad
            # 虚拟摄像头必须有画面源：管线没在跑的话，13005 端口没人监听，
            # 推流进程会一直连不上（WinError 10061）。这里自动把管线带起来。
            auto_started = False
            if not self.pipe_running():
                ok, msg = self.start_pipe(
                    {
                        "source": self.source,
                        "enhance": opts.get("enhance", True),
                        "trt": opts.get("trt", True),
                        "width": opts.get("width", 1280),
                        "height": opts.get("height", 720),
                    }
                )
                if not ok:
                    return False, "起不来换脸管线，虚拟摄像头没有画面源：" + msg
                auto_started = True
            cmd = [
                str(PY), str(ROOT / "scripts" / "vcam_pusher.py"),
                "--stream", opts.get("stream", f"http://127.0.0.1:{PIPE_PORT}/stream"),
                "--width", str(opts.get("width", 1280)),
                "--height", str(opts.get("height", 720)),
                "--fps", str(opts.get("fps", 30)),
                "--stats", str(VCAM_STATS),
            ]
            if device:
                cmd += ["--device", device]
            # ⚠⚠ 先清掉所有遗留的推流进程（2026-12-16 加，QQ 视频黑屏排查的副产物）。
            #   为什么必须清：OBS Virtual Camera 这个设备**只能被一个生产者持有**。
            #   两个推流进程同时在 → 后起来的那个拿不到设备
            #   （pyvirtualcam 报 "virtual camera output could not be started"）→
            #   两个进程轮着抢、轮着失败 → 设备反复被 close/open →
            #   客户端（QQ）正好撞上「设备开着但没帧」的窗口 → 一帧都收不到。
            #   实测踩到：webui_vcam.log 里「已打开虚拟摄像头」出现了 175 次。
            killed = _kill_stray_vcam_pushers(keep_pid=self.vcam.pid if self.vcam else None)
            if killed:
                print(f"[webui] 清掉 {killed} 个遗留的推流进程（防抢设备）", flush=True)
                time.sleep(1.0)
            log = open(VCAM_LOG, "ab", buffering=0)
            self.vcam_log = log   # 留住句柄（见 start_pipe 的注释）
            try:
                self.vcam = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                    # 独立的无窗口控制台（理由见 start_pipe 里的注释）：
                    # 继承服务的控制台时，这个子进程会被静默杀掉（实测推了 150 帧就没了）
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as e:  # noqa: BLE001
                return False, f"起不来: {e}"
            self.vcam_cmd = cmd
            self.vcam_device = device
            self.vcam_started_at = time.time()
            self.vcam_wanted = True
            started = time.time()
        # 锁外等一下：确认推流进程**真的起来了**。
        # 以前只要 spawn 成功就回「已启动」，可推流进程可能秒退（设备打不开），
        # 页面就变成「已启动然后没动静」——看不出到底为什么。
        ok, msg = self._wait_vcam_up(started, timeout=6.0)
        if not ok:
            return False, msg
        extra = ""
        # 虚拟摄像头开了 → 顺手把「设备回路」也带起来。
        # 为什么：页面预览区默认就看设备回路（那才是「别的软件看到的那一路」），
        # 让人再点一次「在页面里预览」纯属多余，还容易出现
        # 「虚拟摄像头明明开着，预览却说没开」这种对不上账的情况。
        if auto_loopback and not self.loopback_running():
            lb_ok, lb_msg = self.start_loopback(opts)
            if lb_ok:
                extra = "（设备回路预览也已自动打开）"
            else:
                extra = f"（设备回路没起来：{lb_msg}）"
        if auto_started:
            return True, "已启动（换脸管线也一并带起来了，虚拟摄像头才有画面）" + extra
        return True, "已启动" + extra

    def _wait_vcam_up(self, started: float, timeout: float = 6.0) -> tuple[bool, str]:
        """等推流进程真的推上帧；起不来就把**它自己的错误**报出来。

        注意：这里只看**自己刚起的那个进程**（用局部 proc），不看 self.vcam ——
        2026-12-13 实测踩过：看门狗和页面同时点「开启虚拟摄像头」，
        起了两个推流进程，self.vcam 被换成后一个，于是前一个明明在推、
        后一个因为设备被占用退出了 → 页面报「虚拟摄像头没起来」，推流其实好好的。
        """
        proc = self.vcam
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc is not None and proc.poll() is not None:
                # 进程已经退出 → 读它写下的错误
                err = ""
                if VCAM_STATS.exists():
                    try:
                        err = json.loads(VCAM_STATS.read_text(encoding="utf-8")).get("error") or ""
                    except (OSError, json.JSONDecodeError):
                        err = ""
                return False, ("虚拟摄像头没起来" + (f"：{err}" if err else "（推流进程退出了）"))
            if VCAM_STATS.exists():
                try:
                    st = json.loads(VCAM_STATS.read_text(encoding="utf-8"))
                    fresh = VCAM_STATS.stat().st_mtime >= started - 1
                    if fresh and (st.get("ok") or st.get("waiting")):
                        return True, ""
                except (OSError, json.JSONDecodeError):
                    pass
            time.sleep(0.4)
        return True, ""   # 超时但进程还在 → 交给状态面板显示（可能是「等待画面源」）

    def stop_vcam(self) -> tuple[bool, str]:
        with self.lock:
            self.vcam_wanted = False
            stopped = False
            if self.vcam_running():
                _kill_tree(self.vcam)
                self.vcam = None
                stopped = True
            # OBS 在驱动的话也一并关掉（否则设备一直被 OBS 占着，
            # 「关闭虚拟摄像头」后设备还开着但没帧 → 客户端看到黑屏）
            if _obs_virtualcam_active():
                _obs_stop_virtualcam()
                stopped = True
            if not stopped:
                self.vcam = None
                return False, "本来就没在跑"
            return True, "已停止"

    # ---- 设备回路预览（把虚拟摄像头读回来）----
    def loopback_running(self) -> bool:
        return self.loopback is not None and self.loopback.poll() is None

    def start_loopback(self, opts: dict) -> tuple[bool, str]:
        """开启「设备回路」预览：读回虚拟摄像头设备，页面里看到的是「别的软件看到的那一路」。"""
        with self.lock:
            self._wd_last = time.time()
        if self.loopback_running():
            # 已经在预览了 → 这不是错误（推流启动时会自动带起它）。
            # 以前这里返回 ok=False，页面上就显示成红色报错，看着像「坏了」。
            return True, "已经在预览这个虚拟摄像头了"
        bad = _compile_check("vcam_loopback.py")
        if bad:
            return False, bad
        # 设备回路要有画面，得先有人在往设备里推 → 自动把虚拟摄像头（和管线）带起来
        # 注意：这一步放在锁外面（start_vcam 要等几秒确认推流起来了）
        # auto_loopback=False：这里就是在起回路本身，别再反过来去起自己（会递归）
        if not self.vcam_running():
            ok, msg = self.start_vcam(opts, auto_loopback=False)
            if not ok:
                return False, "起不了虚拟摄像头，没法读回设备：" + msg
        with self.lock:
            if self.loopback_running():
                return True, "已经在预览这个虚拟摄像头了"
            # 设备回路要读的，必须是**外部枚举名**（腾讯/Chrome/ffmpeg 看到的那个）。
            # ⚠ 2026-12-16：**不能用 opts 里的 device** —— 那是**生产者名**
            #   （pyvirtualcam 只认 "OBS Virtual Camera"），拿它去读会读到 0 帧；
            #   也不能用 self.vcam_device（同样是生产者名）。
            #   推流的 stats 里 "device" 写的正是外部枚举名 → 从那儿取。
            device = ""
            if VCAM_STATS.exists():
                try:
                    device = json.loads(VCAM_STATS.read_text(encoding="utf-8")).get("device") or ""
                except (OSError, json.JSONDecodeError):
                    device = ""
            device = device or VCAM_DEVICE_NAME
            cmd = [
                str(PY), str(ROOT / "scripts" / "vcam_loopback.py"),
                "--device", device,
                "--port", str(LOOPBACK_PORT),
                "--stats", str(LOOPBACK_STATS),
            ]
            log = open(LOOPBACK_LOG, "ab", buffering=0)
            self.loopback_log = log   # 留住句柄（见 start_pipe 的注释）
            try:
                self.loopback = subprocess.Popen(
                    cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception as e:  # noqa: BLE001
                return False, f"起不来: {e}"
            self.loopback_cmd = cmd
            self.loopback_device = device
            self.loopback_started_at = time.time()
            self.loopback_wanted = True
            return True, f"已开始读回虚拟摄像头（{device}）"

    def stop_loopback(self) -> tuple[bool, str]:
        with self.lock:
            self.loopback_wanted = False
            if not self.loopback_running():
                self.loopback = None
                return False, "本来就没在预览"
            _kill_tree(self.loopback)
            self.loopback = None
            return True, "已停止预览"

    # ---- 看门狗：进程自己死了就把它拉回来 ----
    @staticmethod
    def other_pipeline_pids() -> list[int]:
        """项目里**别的**换脸管线进程（不是 ours）。

        为什么要有：同一个摄像头被两个进程同时用，MSMF 会直接 native 崩
        （实测退出码 0xC0000102，崩在第一次读帧）。
        WebUI 只知道「自己起的那条」在不在跑，管不住别人手起的
        （或者上一轮留下的孤儿）→ 所以起之前先查一遍。
        """
        if os.name != "nt":
            return []
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                 "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                errors="replace", check=False,
                # 无窗口标志：powershell 是控制台程序，不加会弹终端窗口（2026-12-14 修）
                creationflags=_NO_WINDOW,
            )
            raw = (r.stdout or "").strip()
            if not raw:
                return []
            data = json.loads(raw)
        except Exception:  # noqa: BLE001
            return []
        if isinstance(data, dict):
            data = [data]
        out = []
        for item in data:
            pid = int(item.get("ProcessId", 0))
            cmd = (item.get("CommandLine") or "").lower().replace("/", "\\")
            if pid and "live-faceswap\\scripts\\faceswap.py" in cmd:
                out.append(pid)
        return out

    def watchdog(self) -> None:
        """每 3 秒查一次：本来该在跑、却自己没了的进程，重新拉起来。

        为什么需要（2026-12-13 实测）：
          设备回路进程被外部干掉后，页面只会一直显示「虚拟摄像头预览没开」，
          而虚拟摄像头推流其实好好地在推 —— 两边对不上账，用户完全看不出发生了什么。
          （那次就是：回路 12:26 就没了，页面到 14:07 还在说「没开」。）

        恢复顺序：**管线 → 推流 → 设备回路**（后面两个依赖前面那个有画面）。

        两条重要的约束（都是踩出来的）：
          1. **切面孔时不插手**：switch_face 自己在停旧起新，这时插一脚必然打架。
          2. **管线刚死不要马上重拉**：摄像头刚被强杀时 MSMF 还没释放设备，
             新管线一读就崩（实测退出码 0xC0000102，崩在打开摄像头那一步）。
             所以要等 **15 秒**让设备释放，再拉。
             （以前没看门狗时这个坑表现为「切换面孔失败」，看不出是设备没释放。）

        不无限重试：同一个组件连续失败 5 次就放弃（并把「用户希望它开着」清掉），
        否则起不来的东西会被每 15 秒重试一次，日志和进程都被刷爆。
        """
        fails = {"pipe": 0, "vcam": 0, "loop": 0}
        missing_since: dict[str, float] = {}
        while True:
            time.sleep(3.0)
            try:
                with self.lock:
                    if self.switching:
                        continue          # 切面孔过程中一律不插手
                    now = time.time()
                    if now - self._wd_last < 15.0:
                        continue
                    # 变声本体在**别的进程**里（变声服务 14101），这里不管它的死活。
                    need_pipe = self.pipe_wanted and not self.pipe_running()
                    need_vcam = self.vcam_wanted and not self.vcam_running()
                    need_loop = self.loopback_wanted and not self.loopback_running()
                    if not (need_pipe or need_vcam or need_loop):
                        fails = {"pipe": 0, "vcam": 0, "loop": 0}
                        missing_since.clear()
                        continue
                    self._wd_last = now
                    opts = dict(self.pipe_opts)
                    opts.setdefault("device", self.vcam_device or "")
                    opts.setdefault("width", 1280)
                    opts.setdefault("height", 720)
                    opts.setdefault("fps", 30)

                # 管线刚没的，先等设备释放（见上面的约束 2）
                if need_pipe:
                    first = missing_since.setdefault("pipe", now)
                    if now - first < 15.0:
                        need_pipe = False
                    else:
                        missing_since.pop("pipe", None)
                if need_vcam:
                    missing_since.pop("vcam", None)
                    # ⚠ OBS 本体在驱动同一个设备时，**不要**去抢（2026-12-16 加）。
                    #   抢的结果：推流进程一起来就报 "virtual camera output could not be started"，
                    #   连续 5 次后放弃；同时设备被反复 close/open →
                    #   客户端撞上「开着但没帧」的窗口 → 对方黑屏。
                    #   这里直接放弃推流重拉（用户想要 OBS 那条路就别抢）。
                    if _obs_virtualcam_active():
                        self.vcam_wanted = False
                        need_vcam = False
                        print("[webui] 看门狗：虚拟摄像头由 OBS 本体在驱动，不抢设备（已放弃推流重拉）",
                              flush=True)
                if need_loop:
                    missing_since.pop("loop", None)

                def _try(key: str, label: str, fn):
                    ok = False
                    try:
                        ok, msg = fn()
                    except Exception as e:  # noqa: BLE001
                        msg = f"{type(e).__name__}: {e}"
                    if ok:
                        fails[key] = 0
                        print(f"[webui] 看门狗：{label}没了，已重新拉起", flush=True)
                    else:
                        fails[key] += 1
                        print(f"[webui] 看门狗：{label}重拉失败（{fails[key]}/5）：{msg}", flush=True)
                        if fails[key] >= 5:
                            print(
                                f"[webui] 看门狗：{label}连续 5 次拉不起来，先不再自动重试。"
                                f"请在页面上手动点一次，或看 logs\\ 下的日志。",
                                flush=True,
                            )
                            if key == "pipe":
                                self.pipe_wanted = False
                            elif key == "vcam":
                                self.vcam_wanted = False
                            else:
                                self.loopback_wanted = False

                if need_pipe:
                    _try("pipe", "换脸管线", lambda: self.start_pipe(dict(self.pipe_opts)))
                if need_vcam:
                    _try("vcam", "推流进程", lambda: self.start_vcam(opts, auto_loopback=False))
                if need_loop:
                    _try("loop", "设备回路", lambda: self.start_loopback(opts))
            except Exception as e:  # noqa: BLE001
                print(f"[webui] 看门狗异常: {type(e).__name__}: {e}", flush=True)

    def snapshot(self) -> dict:
        with self.lock:
            pipe_running = self.pipe_running()
            vcam_running = self.vcam_running()
            source = self.source
            pipe_elapsed = round(time.time() - self.pipe_started_at, 1) if pipe_running else 0
            vcam_elapsed = round(time.time() - self.vcam_started_at, 1) if vcam_running else 0
        stats = {}
        if LIVE_STATS.exists():
            try:
                stats = json.loads(LIVE_STATS.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                stats = {}
        vstats = {}
        if VCAM_STATS.exists():
            try:
                vstats = json.loads(VCAM_STATS.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                vstats = {}
        lstats = {}
        if LOOPBACK_STATS.exists():
            try:
                lstats = json.loads(LOOPBACK_STATS.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                lstats = {}
        loopback_running = self.loopback_running()
        swap_on = self.swap_enabled()
        return {
            "pipeline": {
                "running": pipe_running,
                "source": source,
                "elapsed_sec": pipe_elapsed,
                "stats": stats if pipe_running else {},
            },
            "vcam": {
                "running": vcam_running,
                "device": self.vcam_device or (vstats.get("device") or ""),
                "elapsed_sec": vcam_elapsed,
                # 即使进程已经死了也带上最后一次状态 → 页面能把「打不开设备」这类错误显示出来
                "stats": vstats,
            },
            "loopback": {
                "running": loopback_running,
                "device": self.loopback_device or (lstats.get("device") or ""),
                "elapsed_sec": round(time.time() - self.loopback_started_at, 1)
                if loopback_running
                else 0,
                "stats": lstats if loopback_running else {},
            },
            "swap": {
                "enabled": swap_on,
                "passthrough": pipe_running and not swap_on,
                "available": pipe_running,
            },
            "flip": {
                "mode": self.flip_mode(),
                "labels": dict(FLIP_LABELS),
            },
            "lipsync": {
                "video_delay_ms": self.video_delay_ms(),
                "voice_latency_ms": VOICE_LATENCY_MS,
                "options": [0, 100, 150, 200, 250, 300, 400, 500, 700, 1000, 1500, 2000, 2500, 3000],
            },
            "voice": self.voice_status(),
            "monitor": self.monitor_status(),
            "preview_url": f"http://127.0.0.1:{PIPE_PORT}/stream",
            "obs_url": f"http://127.0.0.1:{PIPE_PORT}/obs",
            "stream_url": f"http://127.0.0.1:{PIPE_PORT}/stream",
            "loopback_url": f"http://127.0.0.1:{LOOPBACK_PORT}/stream",
            "port": WEBUI_PORT,
        }


def _compile_check(script: str) -> str:
    """跑前自检：先编译一遍，语法错就别拉起一个秒退的子进程。"""
    import py_compile

    try:
        py_compile.compile(str(ROOT / "scripts" / script), doraise=True)
    except py_compile.PyCompileError as e:
        return f"{script} 语法错误：{e}"
    except Exception as e:  # noqa: BLE001
        return f"{script} 自检失败：{e}"
    return ""


def _kill_tree(proc: subprocess.Popen) -> None:
    """杀掉子进程及其后代（Windows 用 taskkill /T）。"""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            # 无窗口标志：taskkill 是控制台程序（2026-12-14 修）
            creationflags=_NO_WINDOW,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


def _kill_stray_vcam_pushers(keep_pid: int | None = None) -> int:
    """杀掉**所有**遗留的 vcam_pusher 进程，返回杀掉几个。

    为什么需要（2026-12-16，QQ 视频黑屏排查的副产物）：
      OBS Virtual Camera 这个设备**只能被一个生产者持有**。
      两个推流进程同时在 → 后起来那个拿不到设备
      （pyvirtualcam: "virtual camera output could not be started"）→
      两个进程轮着抢、轮着失败 → 设备被反复 close/open →
      客户端（QQ）正好撞上「设备开着但没帧」的窗口 → 一帧都收不到 → 黑屏。
      实测：webui_vcam.log 里「已打开虚拟摄像头」出现了 **175 次**。

    keep_pid：要保留的那个（一般是 WebUI 自己刚启动的那个）。

    ⚠ venv 的 python.exe 是 **shim**：它把任务转交给系统 Python 执行，
      所以同一个逻辑进程在进程表里是父子两个（.venv\\python.exe → 系统 python.exe）。
      → 杀的时候要**连父子一起杀**（taskkill /T），否则真执行者还活着在抢设备。
      → keep_pid 是 shim 的 pid；它的**后代**（真执行者）必须一起保留，
        所以这里把「keep_pid 的所有后代」也算作要保留的。
    """
    try:
        # ⚠ pattern 拆开写：webui 自己拉起的子进程命令行里可能含完整 pattern
        #   → 不拆的话会把自己刚起的那个也算成「遗留」。
        pat = "vcam_" + "pusher"
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Process | Where-Object { "
             "$_.Name -match '^python(w)?\\.exe$' "
             f"-and $_.CommandLine -match '{pat}' }} | "
             "ForEach-Object { \"$($_.ProcessId) $($_.ParentProcessId)\" })"],
            capture_output=True, text=True, errors="replace", timeout=30)
        rows = []
        for line in (r.stdout or "").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                rows.append((int(parts[0]), int(parts[1])))
    except Exception:  # noqa: BLE001
        return 0
    if not rows:
        return 0

    # keep_pid 的后代（shim → 真执行者）也要保留
    keep = {keep_pid} if keep_pid else set()
    changed = True
    while changed:
        changed = False
        for pid, parent in rows:
            if parent in keep and pid not in keep:
                keep.add(pid)
                changed = True

    killed = 0
    for pid, _parent in rows:
        if pid in keep:
            continue
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                    creationflags=_NO_WINDOW,
                )
            else:
                os.kill(pid, 15)
            killed += 1
        except Exception:  # noqa: BLE001
            continue
    return killed


def list_sources() -> list[dict]:
    """列出可选的源脸。

    两类来源：
      1. `source_face*.jpg/png`、`source_portrait.jpg`（本机自带的）
      2. **上传的**脸（名字不匹配上面规则的，登记在 outputs\\uploaded_faces.json）
         —— 不登记的话，上传完就既看不见也删不了。
    """
    out = []
    seen = set()
    for pattern in SOURCE_GLOBS:
        for p in sorted(ASSETS.glob(pattern)):
            if p.name in seen:
                continue
            seen.add(p.name)
            out.append({"name": p.name, "url": f"/face/{p.name}"})
    for name in read_uploaded_faces():
        if name in seen or not (ASSETS / name).exists():
            continue
        seen.add(name)
        out.append({"name": name, "url": f"/face/{name}"})
    return out


def read_uploaded_faces() -> list[str]:
    if not UPLOADED_FACES.exists():
        return []
    try:
        # utf-8-sig：顺手吃掉 BOM —— 这个文件偶尔被 PowerShell 的 Set-Content 改过，
        # 带上 BOM 的话 json.loads 会直接报「Unexpected UTF-8 BOM」→ 整个列表读不出来。
        data = json.loads(UPLOADED_FACES.read_text(encoding="utf-8-sig"))
        return [str(x) for x in data] if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def write_uploaded_faces(names: list[str]) -> None:
    UPLOADED_FACES.parent.mkdir(parents=True, exist_ok=True)
    UPLOADED_FACES.write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")


def read_log(path: Path, n: int = 30) -> list[str]:
    if not path.exists():
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-n:]


# --------------------------------------------------------------------------- 页面
PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>live-faceswap 控制台</title>
<style>
  :root {
    color-scheme: dark;
    --bg:#12141a; --card:#1b1e27; --card2:#161a24; --field:#12141a;
    --border:#2b3040; --input-border:#343a4d; --btn-border:#3a4257;
    --tab-border:#333b4d; --vstat-border:#262c3a;
    --fg:#e6e8ee; --fg2:#cfd6e4; --muted:#9aa3b8; --dim:#79839b;
    --pill-bg:#2b3040; --pill-fg:#9aa3b8;
    --pill-on-bg:#1e6f42; --pill-on-fg:#b6f2ce;
    --pill-off-bg:#3a2026; --pill-off-fg:#f0a9b4;
    --btn-bg:#2a3040; --btn-hover:#343b50;
    --tab-bg:#232838; --meter-bg:#242a38;
    --sel-bg:#16202c; --sel-border:#4da3ff;
    --vdot-bg:#4a5163; --vdot-on:#39d98a;
    --ok:#8ee2a8; --err:#f0a9b4; --warn:#ff6b6b; --warn-ok:#5f6a80;
    --sb:#3a4257; --handle:#5a6a8f;
  }
  /* 2026-12-17：浅色视图（白底）。顶栏按钮切换，选择记在 localStorage；
     只影响控制台页面，预览画面 / 预览弹窗保持黑底 */
  body.light {
    color-scheme: light;
    --bg:#f4f6f9; --card:#ffffff; --card2:#eef2f7; --field:#f8fafc;
    --border:#d8dee8; --input-border:#c6cedb; --btn-border:#c4ccda;
    --tab-border:#ccd4e0; --vstat-border:#dde3ec;
    --fg:#1b2330; --fg2:#2c3547; --muted:#566176; --dim:#76839a;
    --pill-bg:#e3e8f0; --pill-fg:#4d5a70;
    --pill-on-bg:#d3f3e0; --pill-on-fg:#146c3c;
    --pill-off-bg:#fde3e7; --pill-off-fg:#a3283c;
    --btn-bg:#e9edf4; --btn-hover:#dde3ec;
    --tab-bg:#e9edf4; --meter-bg:#e1e7f0;
    --sel-bg:#e8f1fe; --sel-border:#2563eb;
    --vdot-bg:#b9c2d2; --vdot-on:#1fa961;
    --ok:#148550; --err:#b4233a; --warn:#c62828; --warn-ok:#98a3b5;
    --sb:#b9c4d6; --handle:#9aa6bb;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  /* 2026-12-17：body 改成纵向 flex —— 顶栏不滚，main 占满剩余高度，三栏各自滚动 */
  body { margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.6 "Microsoft YaHei",system-ui,sans-serif;
         display:flex; flex-direction:column; overflow:hidden; }
  header { padding:14px 20px; background:var(--card); border-bottom:1px solid var(--border);
           display:flex; align-items:center; gap:14px; flex:none; }
  header h1 { font-size:16px; margin:0; font-weight:600; }
  #btnTheme { padding:4px 10px; font-size:12px; border-radius:999px; }
  .pill { padding:2px 10px; border-radius:999px; font-size:12px; background:var(--pill-bg); color:var(--pill-fg); }
  .pill.on { background:var(--pill-on-bg); color:var(--pill-on-fg); }
  .pill.off { background:var(--pill-off-bg); color:var(--pill-off-fg); }
  /* 三栏：左=换脸操作，中=视频预览，右=变声相关（贴紧浏览器右边缘）；每栏各自滚动 */
  main { display:grid; grid-template-columns: 340px minmax(0,1fr) 380px; gap:16px;
         padding:16px 0 16px 16px; align-items:start; grid-template-rows:minmax(0,1fr);
         flex:1; min-height:0; overflow:hidden; }
  main > .col-voice { padding-right:0; }
  /* 2026-12-17：每栏独立滚动（min-height:0 才能在 grid 里限制高度）；滚动条细一点、颜色跟主题 */
  main > div { min-width:0; min-height:0; height:100%; overflow-y:auto; overflow-x:hidden;
               scrollbar-width:thin; scrollbar-color:var(--sb) transparent; }
  main > div::-webkit-scrollbar { width:9px; }
  main > div::-webkit-scrollbar-thumb { background:var(--sb); border-radius:5px; }
  main > div::-webkit-scrollbar-track { background:transparent; }
  /* 窄屏（<1200px）：右栏整块落到下面一行，三张卡横排；这时恢复整页滚动。
     必须放在上面 main > div 那条规则之后 —— 同权重，写在前面会被它盖掉（实测踩到）。 */
  @media (max-width:1200px) {
    html, body { height:auto; }
    body { display:block; overflow:auto; }
    main { grid-template-columns: 340px minmax(0,1fr); grid-template-rows:none;
           padding:16px; flex:none; min-height:0; overflow:visible; }
    main > div { height:auto; overflow:visible; }
    main > .col-voice { grid-column:1 / -1; display:grid;
                         grid-template-columns:repeat(3,1fr); gap:16px; align-items:start; }
    main > .col-voice .card { margin-bottom:0; }
    /* 页签条横跨整行，内容卡落在它正下方的第一列（否则按钮在第 1 列、卡片在第 2 列，被拆开） */
    main > .col-voice .tabs { grid-column:1 / -1; }
  }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; margin-bottom:16px; }
  .card h2 { font-size:13px; margin:0 0 10px; color:var(--muted); font-weight:600;
             text-transform:none; letter-spacing:.3px; }
  label { display:block; font-size:12px; color:var(--muted); margin:10px 0 4px; }
  select, input[type=number], input[type=text] { width:100%; padding:7px 9px; background:var(--field);
      border:1px solid var(--input-border); border-radius:6px; color:var(--fg); font:inherit; }
  button { padding:8px 12px; border-radius:6px; border:1px solid var(--btn-border); cursor:pointer;
           font:inherit; background:var(--btn-bg); color:var(--fg); }
  button:hover { background:var(--btn-hover); }
  button.primary { background:#2563eb; border-color:#2563eb; color:#fff; font-weight:600; }
  button.danger { background:#8b2c3a; border-color:#8b2c3a; color:#fff; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .faces { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-top:6px; }
  .voices { display:flex; flex-direction:column; gap:6px; margin:8px 0; }
  .voices .vrow { display:flex; align-items:center; gap:8px; padding:7px 9px;
          border:1px solid var(--border); border-radius:8px; background:var(--field);
          cursor:pointer; font-size:12px; color:var(--fg2); }
  .voices .vrow.sel { border-color:var(--sel-border); background:var(--sel-bg); }
  .voices .vrow .tag { font-size:10px; padding:1px 6px; border-radius:999px;
          background:var(--pill-bg); color:var(--pill-fg); flex:none; }
  .voices .vrow .nm { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }  .face { border:2px solid transparent; border-radius:8px; overflow:hidden; cursor:pointer;
          background:var(--field); padding:0; }
  .face img { width:100%; display:block; aspect-ratio:1/1; object-fit:cover; }
  .face.sel { border-color:#2563eb; }
  .face span { display:block; font-size:10px; padding:3px 4px; color:var(--muted);
               overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  #preview { position:absolute; inset:0; width:100%; height:100%; object-fit:contain;
            display:block; background:#000; }
  /* 「只翻我看的预览」档：纯 CSS 翻转，不碰画面、不掉帧 */
  #preview.flip { transform:scaleX(-1); }
  .prevbar { display:flex; align-items:center; gap:10px; margin-bottom:8px; flex-wrap:wrap; }
  .prevbar button { padding:4px 10px; font-size:12px; }
  #prevBox { position:relative; width:100%; aspect-ratio:16/9; background:#000;
             border:1px solid var(--border); border-radius:8px; overflow:hidden; max-width:100%; }
  #prevHandle { position:absolute; right:0; bottom:0; width:22px; height:22px;
                cursor:nwse-resize; z-index:3;
                background:linear-gradient(135deg,transparent 48%,var(--handle) 48%,var(--handle) 60%,transparent 60%);
                opacity:.55; }
  #prevHandle:hover { opacity:1; }
  #prevOverlay { position:absolute; inset:auto 0 0 0; padding:6px 10px; font-size:12px;
                 color:#e6e8ee; background:rgba(0,0,0,.55); display:none; }
  .stats { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-top:10px; }
  .stat { background:var(--field); border:1px solid var(--border); border-radius:8px; padding:8px; }
  .stat b { display:block; font-size:18px; }
  .stat small { color:var(--muted); font-size:11px; }
  .msg { font-size:12px; margin-top:8px; min-height:18px; }
  .msg.ok { color:var(--ok); } .msg.err { color:var(--err); }
  pre.log { background:var(--field); border:1px solid var(--border); border-radius:8px; padding:8px;
            max-height:150px; overflow:auto; font-size:11px; color:var(--muted); margin:8px 0 0;
            white-space:pre-wrap; word-break:break-all; }
  .hint { font-size:11px; color:var(--dim); margin-top:6px; }
  /* ---- 变声实时状态带（2026-12-14 加）---- */
  .vstat { border:1px solid var(--vstat-border); border-radius:8px; padding:8px 10px;
           margin:0 0 12px; background:var(--card2); font-size:12px; }
  .vrow { display:flex; align-items:center; gap:8px; margin:3px 0; }
  .vrow-right { margin-left:auto; color:var(--dim); font-size:11px; }
  .vlabel { width:64px; color:var(--dim); flex:none; }
  .vnum { width:72px; flex:none; color:var(--muted); font-variant-numeric:tabular-nums; }
  .vmeter { flex:1; height:8px; background:var(--meter-bg); border-radius:4px;
            overflow:hidden; min-width:80px; }
  .vbar { display:block; height:100%; width:0%; background:#4ea1ff; transition:width .15s; }
  .vbar.hot { background:#ffb020; }
  .vbar.clip { background:#ff5a5a; }
  .vdot { width:10px; height:10px; border-radius:50%; background:var(--vdot-bg); flex:none; }
  .vdot.on { background:var(--vdot-on); box-shadow:0 0 6px var(--vdot-on); }

  /* 右栏页签（变声 / 试听） */
  .tabs { display:flex; gap:6px; margin:0 0 10px; }
  .tabs .tab { background:var(--tab-bg); border:1px solid var(--tab-border); color:var(--muted);
               padding:6px 16px; border-radius:8px 8px 0 0; font-size:13px; cursor:pointer; }
  .tabs .tab.on { background:var(--card); color:var(--fg); border-bottom-color:var(--card); }
  .tabpane.hidden { display:none; }
  .vwarn { color:var(--warn); font-size:11px; }
  .vwarn.ok { color:var(--warn-ok); }
</style>
</head>
<body>
<header>
  <h1>live-faceswap 控制台</h1>
  <span id="pipePill" class="pill">换脸：检测中</span>
  <span id="vcamPill" class="pill">虚拟摄像头：检测中</span>
  <span id="voicePill" class="pill">变声：检测中</span>
  <span style="flex:1"></span>
  <button id="btnTheme" title="切换深色 / 浅色界面（选择会记在浏览器里）">☀ 切到浅色</button>
  <span class="pill">本机地址 <b id="portTxt">—</b></span>
</header>

<main>
  <div>
    <div class="card">
      <h2>① 选人脸（源脸）</h2>
      <div class="faces" id="faceGrid"></div>
      <label>或上传一张新的人脸图</label>
      <input type="file" id="fileInput" accept="image/*">
      <div class="hint">上传后存到 assets\，下次启动仍可用。选「证件照/自然光、不浓妆」的效果最好。<br>
        <b>双击</b>缩略图 = 换成这张脸（会重启换脸管线）；下面的「删除选中的面孔」可以删掉它。</div>
      <div class="row" style="margin-top:8px">
        <button class="danger" id="btnDelFace">删除选中的面孔</button>
        <button id="btnUndoFace" style="display:none">撤销删除</button>
        <span class="hint" id="delMsg" style="margin-top:0"></span>
      </div>
    </div>

    <div class="card">
      <h2>② 人脸替换</h2>
      <label>采集分辨率（分辨率只在点「启动换脸」重启管线时生效）</label>
      <div class="row">
        <select id="res">
          <option value="2560x1440">2560 × 1440（2K）</option>
          <option value="1920x1080">1920 × 1080（1080P）</option>
          <option value="1280x720" selected>1280 × 720</option>
          <option value="960x540">960 × 540</option>
          <option value="640x480">640 × 480</option>
        </select>
      </div>
      <div class="hint" id="resHint">改了分辨率不会立刻生效，要点「启动换脸」重启管线；重启时 OBS 画布和正开着的虚拟摄像头会自动跟着换成这一档。<br>
        <b>开 QQ / 微信 前先定好这一档</b>：虚拟摄像头对外只声明当前这一个分辨率
        （OBS 那条路跟着 OBS 画布走）；聊天软件认不出设备或对方黑屏时，就把分辨率改成和它一致再试，
        并<b>完全退出后重开</b>那个聊天软件（它只在启动时读设备列表）。<br>
        管线实测（开增强）：640×480 ≈13 fps、1280×720 ≈10.7 fps、1920×1080 ≈8.1 fps、2560×1440 ≈5.9 fps。
        越清晰越慢——摄像头采集走 MJPEG 到 30 fps 没问题，瓶颈是换脸计算。</div>
      <label>画质增强（GFPGAN）</label>
      <div class="row">
        <input type="checkbox" id="enhance" checked style="width:auto"> <span>开启（更清晰，帧率更低）</span>
      </div>
      <label>TensorRT 加速增强（<b style="color:var(--ok)">已验证</b>：fp32 引擎已建好，画质与 CUDA 一致）</label>
      <div class="row">
        <input type="checkbox" id="trt" checked style="width:auto"> <span>开启（默认开，实测省 8ms/帧）</span>
      </div>
      <div class="row" style="margin-top:12px">
        <button class="primary" id="btnStart">启动换脸</button>
        <button id="btnSwitchFace">切换面孔</button>
        <button class="danger" id="btnStop">完全停止（释放摄像头）</button>
      </div>
      <div class="msg" id="pipeMsg"></div>
      <div class="hint">「关闭换脸」＝ 管线继续跑、画面直通原始画面（不用重载模型，秒切）。<br>
        「切换面孔」＝ 用卡①选中的脸**完全停止管线再启动**（换脸模型启动时就绑定了源脸，
        不重启还是旧脸；重启要 1~2 秒）。</div>
    </div>

    <div class="card">
      <h2>③ 虚拟摄像头（把换脸画面当摄像头给别的软件用）</h2>
      <label>设备</label>
      <select id="vcamDev"><option value="">自动（第一个可用设备）</option></select>
      <div class="hint" id="vcamDevNote"></div>
      <div class="row" style="margin-top:12px">
        <button class="primary" id="btnVcamStart">开启虚拟摄像头</button>
        <button class="danger" id="btnVcamStop">关闭</button>
      </div>
      <div class="row" style="margin-top:8px">
        <button id="btnLoop">在页面里预览这个虚拟摄像头</button>
      </div>
      <div class="msg" id="vcamMsg"></div>
      <pre class="log" id="vcamLog"></pre>
      <div class="hint">开启后，在 OBS / 微信 / 会议软件里把摄像头选成 “OBS Virtual Camera”。
        点「在页面里预览」会把设备**读回来**显示在右下角预览区（别的软件看到的那一路）。</div>
    </div>

  </div>

  <div>
    <div class="card">
      <h2>⑦ 预览区（固定区域，不弹框）</h2>
      <div class="prevbar">
        <span id="prevSrc" class="pill">管线输出</span>
        <button id="btnSrc">切到：设备回路</button>
        <button id="btnFlip">翻转：不翻转</button>
        <button id="btnPopup">预览弹窗</button>
        <span class="hint" id="popupMsg" style="margin-top:0"></span>
        <span class="hint" id="flipMsg" style="margin-top:0"></span>
        <span class="hint" id="prevRes" style="margin-top:0"></span>
      </div>
      <div id="prevBox">
        <img id="preview" alt="预览">
        <div id="prevOverlay"></div>
        <div id="prevHandle" title="拖这个角改预览区大小（双击恢复自动）"></div>
      </div>
      <div class="stats">
        <div class="stat"><b id="sFps">—</b><small>FPS</small></div>
        <div class="stat"><b id="sFrame">—</b><small>单帧 ms</small></div>
        <div class="stat"><b id="sHit">—</b><small>人脸命中率</small></div>
        <div class="stat"><b id="sFrames">—</b><small>已处理帧</small></div>
      </div>
      <div class="msg" id="previewMsg"></div>
      <div class="hint">预览区长宽比跟着画面走（16:9 = 1280×720）；<b>拖右下角的小三角可以改大小</b>
        （等比缩放，尺寸会记住；双击那个角恢复自动）。「设备回路」＝读回虚拟摄像头，
        「管线输出」＝换脸管线的画面。启停换脸时这里自动在原始画面/换脸画面之间切换。<br>
        <b>「翻转」按钮</b>是三档循环：<b>不翻转</b> → <b>只翻我看的预览</b>（只有你看的是镜像，
        OBS/微信 那边还是原样）→ <b>连输出一起翻</b>（整路画面镜像，别人看到的也是镜像）。
        不用重启管线，点一下就切。<br>
        <b>「预览弹窗」按钮</b>把画面单独弹成一个独立小窗口（能拖到另一块屏、能拉大拉小，
        右上角有关闭）；关掉后再点这个按钮就又弹出来。弹窗里的画面跟这边同一个源，
        你在这边切「设备回路 / 管线输出」，弹窗也跟着切。</div>
    </div>
    <div class="card">
      <h2>运行日志（管线）</h2>
      <pre class="log" id="pipeLog"></pre>
    </div>
  </div>

  <div class="col-voice">
    <div class="tabs" id="vtabs">
      <button class="tab on" data-pane="tabVoice">变声</button>
      <button class="tab" data-pane="tabListen">试听</button>
    </div>

    <div class="card tabpane" id="tabVoice">
      <h2>变声（RVC v2 · 本地 GPU）</h2>
      <div class="vstat">
        <div class="vrow">
          <span class="vdot" id="vstatDot"></span>
          <span id="vstatText">变声：未运行</span>
          <span class="vrow-right" id="vstatExtra"></span>
        </div>
        <div class="vrow">
          <span class="vlabel">处理耗时</span>
          <span id="vstatProc">—</span>
        </div>
        <div class="vrow">
          <span class="vlabel">声音去哪了</span>
          <span id="vstatOutDev">—</span>
        </div>
        <div class="vrow">
          <span class="vwarn" id="vstatWarn"></span>
        </div>
        <div class="vrow">
          <button id="btnVoiceToggle">开启变声</button>
          <button class="danger" id="btnVoiceStop">停止变声（释放麦克风）</button>
          <span class="hint" id="vstatHint" style="margin-top:0"></span>
        </div>
      </div>

      <label>变声音色（RVC v2 模型，本地 GPU 换声）</label>
      <div class="row">
        <select id="voiceSel"></select>
        <button id="btnVm" style="display:none">启动 Voicemeeter</button>
        <span class="hint" id="voiceNote" style="margin-top:0"></span>
      </div>

      <label>变调（半音，正=升调；+12 大约是男声变女声）</label>
      <div class="row">
        <input type="range" id="rvcPitch" min="-12" max="12" step="1" value="12"
               style="flex:1;min-width:180px">
        <span class="hint" id="rvcPitchTxt" style="margin-top:0;min-width:96px">+12 半音</span>
      </div>
      <div class="hint" style="margin-top:0">变调**不用重启**，改完下一个处理块就换过去了。
        数值越大声音越高；0 = 不变调；负数 = 变低沉。</div>

      <label>音色相似度（越高越像目标音色，也越容易发金属味）</label>
      <div class="row">
        <input type="range" id="rvcRate" min="0" max="100" step="5" value="75"
               style="flex:1;min-width:180px">
        <span class="hint" id="rvcRateTxt" style="margin-top:0;min-width:96px">75%</span>
      </div>

      <label>虚拟麦克风（变声输出到哪条虚拟声卡线）</label>
      <div class="row">
        <select id="voiceOut"></select>
        <span class="hint" id="voiceOutNote" style="margin-top:0"></span>
      </div>

      <label>拾音麦克风（默认跟随系统，Windows 里切哪个就用哪个）</label>
      <div class="row">
        <select id="voiceIn"></select>
        <span class="hint" id="voiceInNote" style="margin-top:0"></span>
      </div>

      <label>噪声门限（灵敏度：低于这个音量的当噪音，不送去变声）</label>
      <div class="row">
        <select id="rvcGate">
          <option value="-99">关闭（噪音也送去变声）</option>
          <option value="-60">−60 dBFS（很安静的环境）</option>
          <option value="-55">−55 dBFS</option>
          <option value="-50">−50 dBFS（一般环境）</option>
          <option value="-45">−45 dBFS（有点吵）</option>
          <option value="-40">−40 dBFS（比较吵）</option>
          <option value="-35">−35 dBFS（很吵）</option>
          <option value="-30">−30 dBFS（只留很响的说话）</option>
        </select>
        <span class="hint" id="rvcGateTxt" style="margin-top:0"></span>
      </div>
      <div class="hint" style="margin-top:0">
        现在麦克风电平：<b id="rvcInDb">—</b>（不说话时的噪音底大概就是这个数）。
        门限要设得<b>比噪音底高 5~10 dB</b>；太高会把小声说话也切掉。
        换门限<b>不用重启</b>，热生效。</div>

      <label>自己听（变声声音额外送到这个播放设备，耳机/音箱）</label>
      <div class="row">
        <select id="voiceOut2"></select>
        <button id="btnVoiceApply">重新应用（换了耳机点这里）</button>
        <span class="hint" id="voiceOut2Note" style="margin-top:0"></span>
      </div>
      <div class="hint" style="margin-top:0">
        Windows 当前默认播放设备：<b id="sysDefaultOut">—</b>。<br>
        给聊天软件的变声走上面那条「虚拟麦克风」；
        <b>自己听走这一条</b>——本机的 Voicemeeter 物理输出 A1/A2 是不通的
        （实测 −92 dBFS，声音进不了耳机），所以要单独送一路。
        换耳机后点「重新应用」即可。</div>

      <label>唇音对齐（画面延迟多少毫秒，100~3000 可调，去迁就变声的延迟）</label>
      <div class="row">
        <select id="lipsyncSel">
          <option value="0">关闭（画面不延迟）</option>
          <option value="100">100 ms（几乎看不出来）</option>
          <option value="150">150 ms（轻微）</option>
          <option value="200">200 ms（轻微）</option>
          <option value="250">250 ms（轻微）</option>
          <option value="300">300 ms（中等）</option>
          <option value="400">400 ms（中等）</option>
          <option value="500">500 ms（明显）</option>
          <option value="700">700 ms（明显）</option>
          <option value="1000">1000 ms（画面明显滞后）</option>
          <option value="1500">1500 ms（很滞后）</option>
          <option value="2000">2000 ms（很滞后）</option>
          <option value="2500">2500 ms（极滞后）</option>
          <option value="3000">3000 ms（极限：预览也跟着慢 3 秒）</option>
        </select>
        <span class="hint" id="lipsyncNote" style="margin-top:0"></span>
      </div>
      <div class="msg" id="voiceMsg"></div>
      <div class="hint">
        变声本体是<b>另一个会话做出来的本地 RVC v2 服务</b>（端口 14101，
        仓库 <code>C:\AI\voice-changer</code>，接口文档 <code>docs\API.md</code>）：
        麦克风 → RVC（GPU，每块 60~85 ms）→ Voicemeeter 虚拟线 → B1 母线。<br>
        <b>服务没在跑会自动把它拉起来</b>（不用先手动开），模型加载 + 预热约 10~20 秒；
        <b>端到端延迟约 220~300 毫秒</b>（麦克风 → RVC → B1 母线，实测），
        所以画面和声音不会完全对齐 —— 用上面的「唇音对齐」把画面往后压
        （<b>100~3000 毫秒共 13 档</b>，先用 500 一档，再按嘴型上下微调）。<br>
        提醒：延迟调得越大，<b>预览画面也跟着慢</b>（走的是同一条管线）；
        3000 ms 一档大约要缓存 80 帧（≈220 MB 内存）。<br>
        <b>变调</b>是热切换（不用重启链）；<b>换音色</b>会重启一次实时会话（约 10 秒）。<br>
        换虚拟麦克风 = 换变声输出到哪条虚拟线，**实时会话要重启一次**才生效。<br>
        <b>觉得变声刺耳</b>？在 Voicemeeter 里把变声那条 Input 物理条的推子拉低即可
        （代码替不了声卡推子）。</div>
    </div>

    <div class="card tabpane hidden" id="tabListen">
      <h2>试听（听自己的原声 / 变声后的声音）</h2>
      <label>监听源</label>
      <div class="row">
        <select id="monSel"></select>
        <button class="primary" id="btnMonStart">开始监听</button>
        <button class="danger" id="btnMonStop">停止监听</button>
      </div>
      <div class="msg" id="monMsg"></div>
      <div class="hint">声音从你的**默认播放设备**出来（音箱/耳机）。
        <b>监听原声时戴耳机或把音量调小</b> —— 否则会啸叫
        （麦克风把喇叭的声音又收进去，形成回授）。<br>
        「原声」= 直接采麦克风；「变声后」= 采 **Voicemeeter Out B1** 母线（变声真正送出去的那一路）。<br>
        状态行里的<b>「实时 xx dBFS」</b>是最近一秒的实际电平：
        显示「静音」= 那一路现在真的没有声音（不是"没启动"）。</div>
    </div>
  </div>
</main>

<script>
const $ = id => document.getElementById(id);
// 2026-12-17：深色 / 浅色界面切换。按钮文案说「点了会怎样」；选择记在 localStorage。
// 只切 <body> 的 .light class（CSS 变量整套换色），不改任何业务逻辑。
const THEME_KEY = "lf_theme";
function applyTheme(light) {
  document.body.classList.toggle("light", !!light);
  const b = $("btnTheme");
  if (b) b.textContent = light ? "🌙 切到深色" : "☀ 切到浅色";
}
try { applyTheme(localStorage.getItem(THEME_KEY) === "light"); }
catch (e) { applyTheme(false); }
$("btnTheme").addEventListener("click", () => {
  const light = !document.body.classList.contains("light");
  applyTheme(light);
  try { localStorage.setItem(THEME_KEY, light ? "light" : "dark"); } catch (e) { /* 存不了就只本次生效 */ }
});
let selectedFace = "";
let previewSrc = "pipe";      // "pipe"=管线输出  "device"=设备回路（读回虚拟摄像头）
let userPickedSrc = false;   // 用户手动切过预览源后就不再自动跟随
let curPreviewUrl = "";      // 当前 <img> 实际指向（别每秒重设 src，会打断 MJPEG 流）

// 预览区大小：默认自动（宽度最多 720，高度按画面比例）；
// 用户拖过右下角把手后记住**宽度**（存 localStorage，刷新还在），
// 高度每次都按「当前画面的比例」现算 → 换了分辨率也不会比例漂移。
const PREV_SIZE_KEY = "lfs_prev_size";
let prevSize = null;   // {w: 手动宽度}；高度永远是算出来的
try {
  const s = localStorage.getItem(PREV_SIZE_KEY);
  if (s) {
    const p = s.split("x").map(Number);
    const w = p[0] > 0 ? p[0] : 0;
    if (w > 0) prevSize = {w: w};
  }
} catch (e) { /* localStorage 不可用就算了 */ }
let dragging = false, dragStart = null;

function savePrevSize() {
  try { localStorage.setItem(PREV_SIZE_KEY, prevSize.w + "x0"); } catch (e) {}
}
function stopDrag() {
  if (!dragging) return;
  dragging = false;
  if (prevSize) savePrevSize();
}
function beginDrag(e) {
  const r = $("prevBox").getBoundingClientRect();
  dragging = true;
  dragStart = {left: r.left, ratio: r.width / (r.height || 1)};
  // 指针捕获：按住之后即使鼠标移出窗口/页面失焦，后续事件仍然送到这个元素
  if (e.pointerId !== undefined && $("prevHandle").setPointerCapture) {
    try { $("prevHandle").setPointerCapture(e.pointerId); } catch (err) {}
  }
  e.preventDefault();
}
function moveDrag(e) {
  if (!dragging) return;
  if (e.buttons === 0) { stopDrag(); return; }   // 保险：按钮其实已经松开了
  const box = $("prevBox");
  const maxW = box.parentElement.clientWidth || 1200;
  let w = Math.round(e.clientX - dragStart.left);
  w = Math.max(280, Math.min(w, maxW));
  const h = Math.round(w / dragStart.ratio);   // 锁比例 → 永远是「与画面同比例」
  box.style.aspectRatio = "auto";
  box.style.width = w + "px";
  box.style.height = h + "px";
  prevSize = {w: w};
  $("prevRes").textContent = w + "×" + h + "（手动拖过，双击角恢复自动）";
}
// pointer 事件为主（自带指针捕获），mouse 事件兜底（老环境/合成事件）
$("prevHandle").addEventListener("pointerdown", beginDrag);
document.addEventListener("pointermove", moveDrag);
document.addEventListener("pointerup", stopDrag);
document.addEventListener("pointercancel", stopDrag);
$("prevHandle").addEventListener("mousedown", beginDrag);
document.addEventListener("mousemove", moveDrag);
document.addEventListener("mouseup", stopDrag);
$("prevHandle").addEventListener("dblclick", (e) => {
  e.preventDefault();
  prevSize = null;
  try { localStorage.removeItem(PREV_SIZE_KEY); } catch (err) {}
  refresh();
});

const FLIP_KEY = "lfs_flip";
const FLIP_ORDER = ["none", "preview", "output"];
const FLIP_TEXT = {
  "none": "翻转：不翻转",
  "preview": "翻转：只翻我看的预览",
  "output": "翻转：连输出一起翻",
};
let flipMode = "none";   // 当前档位（服务端开关文件才是真相，这里只做显示缓存）
try {
  const fm = localStorage.getItem(FLIP_KEY);
  if (fm && FLIP_ORDER.indexOf(fm) >= 0) flipMode = fm;
} catch (e) { /* localStorage 不可用就算了 */ }

// 翻转显示：
//   preview 档 → 给 <img> 加 .flip（CSS 镜像，纯显示层，不掉帧）
//   output  档 → 画面本身已经被管线镜像了（cv2.flip）→ **不能再叠 CSS**，否则翻两次=原样
function applyFlip(s) {
  const fl = s.flip || {};
  const m = fl.mode || "none";
  flipMode = m;
  try { localStorage.setItem(FLIP_KEY, m); } catch (e) {}
  $("btnFlip").textContent = FLIP_TEXT[m] || FLIP_TEXT["none"];
  if (m === "preview") $("preview").classList.add("flip");
  else $("preview").classList.remove("flip");
  // 旁边那行说明永远跟着当前档位走（别留着上一次的旧文案误导人）。
  // 除非当前是错误提示（err）—— 那种要留着给人看。
  if ($("flipMsg").className !== "hint err") {
    const d = {
      "none": "画面不翻：OBS/微信 那边看到的和现在一样",
      "preview": "只有你看的是镜像，OBS/微信 那边还是原样",
      "output": "整路画面镜像：推出去的、别人看到的都是镜像",
    };
    $("flipMsg").textContent = d[m] || "";
    $("flipMsg").className = "hint";
  }
}

$("btnFlip").onclick = async () => {
  const st = await getJson("/api/state");
  const i = FLIP_ORDER.indexOf(st.flip && st.flip.mode ? st.flip.mode : "none");
  const next = FLIP_ORDER[(i + 1) % FLIP_ORDER.length];
  if (next === "output" && !(st.pipeline && st.pipeline.running)) {
    $("flipMsg").textContent = "「连输出一起翻」要换脸管线在跑才能把整路画面镜像，先点卡②「启动换脸」";
    $("flipMsg").className = "hint err";
    return;
  }
  const d = await api("/api/flip/set", {mode: next});
  $("flipMsg").textContent = d.message;
  $("flipMsg").className = "hint";
  refresh();
};

// ---- 变声 / 试听 ----
// 变声本体在另一个项目（C:\\AI\\ai-avatar-live）里跑，本页面只是遥控器。
const VOICE_OFF = "__off__";
let voiceList = [];          // RVC 音色（RVC v2 模型）
let voiceBusy = false;       // 请求在飞的时候不要把下拉框同步回旧值
let monCtx = null, monNode = null, monGain = null, monAbort = null;
let monLagMs = 0, monDropped = 0, monUnderruns = 0;   // 试听实际排队延迟（毫秒）/ 累计丢弃样本 / 欠载次数
let monCtxRate = 0;      // 浏览器 AudioContext 实际跑的采样率
let monSrcRate = 0;      // 服务端音频流的采样率（声明）
let monDevRate = 0;      // 设备**实际**送来的采样率（实测）

// ---- 右栏页签（变声 / 试听）----------------------------------------------
document.querySelectorAll("#vtabs .tab").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll("#vtabs .tab").forEach(b => b.classList.remove("on"));
    btn.classList.add("on");
    const pane = btn.dataset.pane;
    document.querySelectorAll(".col-voice .tabpane").forEach(p => {
      p.classList.toggle("hidden", p.id !== pane);
    });
  };
});

// ---- 音色表（RVC v2 模型）-------------------------------------------------
async function loadVoices() {
  const d = await getJson("/api/voice/voices");
  voiceList = d.voices || [];
  const sel = $("voiceSel");
  const cur = sel.value;
  sel.innerHTML = "";
  voiceList.forEach(v => {
    const opt = document.createElement("option");
    opt.value = v.name;
    opt.textContent = v.label || v.name;
    sel.appendChild(opt);
  });
  if (cur && voiceList.some(v => v.name === cur)) sel.value = cur;
  updateVoiceModelNote();
}

function updateVoiceModelNote() {
  const sel = $("voiceSel");
  const v = voiceList.find(x => x.name === sel.value);
  const note = $("voiceNote");
  if (!note) return;
  if (!v) { note.textContent = ""; return; }
  const bits = [];
  if (v.source) bits.push(v.source);
  if (v.license_note) bits.push(v.license_note);
  if (v.sample_rate) bits.push(v.sample_rate + " Hz");
  note.textContent = bits.join(" · ");
}

$("voiceSel").onchange = async (ev) => {
  if (ev && ev.isTrusted === false) return;   // 程序性改动，不是用户点的
  const v = $("voiceSel").value;
  if (!v) return;
  voiceBusy = true;
  $("voiceMsg").textContent = "正在切到「" + v + "」（换音色要重启一次实时会话，约 10 秒）...";
  $("voiceMsg").className = "msg";
  try {
    const d = await api("/api/voice/set", {model: v, user: true});
    $("voiceMsg").textContent = d.message;
    $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  } finally {
    voiceBusy = false;
    refresh();
  }
};

// ---- 变调（半音）----------------------------------------------------------
$("rvcPitch").oninput = (ev) => {
  const v = Number(ev.target.value);
  $("rvcPitchTxt").textContent = (v > 0 ? "+" : "") + v + " 半音";
};
$("rvcPitch").onchange = (ev) => {
  const v = Number(ev.target.value);
  $("voiceMsg").textContent = "正在变调到 " + (v > 0 ? "+" : "") + v + " 个半音...";
  $("voiceMsg").className = "msg";
  api("/api/voice/set", {pitch: v, user: true}).then(d => {
    $("voiceMsg").textContent = d.message;
    $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
    refresh();
  });
};

// ---- 音色相似度（索引比例）------------------------------------------------
$("rvcRate").oninput = (ev) => {
  $("rvcRateTxt").textContent = ev.target.value + "%";
};
$("rvcRate").onchange = (ev) => {
  const v = Number(ev.target.value) / 100;
  $("voiceMsg").textContent = "正在把音色相似度调到 " + ev.target.value + "%...";
  $("voiceMsg").className = "msg";
  api("/api/voice/set", {index_rate: v, user: true}).then(d => {
    $("voiceMsg").textContent = d.message;
    $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
    refresh();
  });
};

// ---- 启停 ------------------------------------------------------------------
$("btnVoiceToggle").onclick = async () => {
  const st = (await getJson("/api/state")).voice || {};
  if (st.running) {
    const d = await api("/api/voice/stop", {});
    $("voiceMsg").textContent = d.message;
  } else {
    $("voiceMsg").textContent = "正在启动变声（服务没跑会自动拉起来，模型加载 + 预热约 10~20 秒）...";
    $("voiceMsg").className = "msg";
    const d = await api("/api/voice/start", {user: true});
    $("voiceMsg").textContent = d.message;
    $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  }
  refresh();
};
$("btnVoiceStop").onclick = async () => {
  const d = await api("/api/voice/stop", {});
  $("voiceMsg").textContent = d.message;
  $("voiceMsg").className = "msg";
  refresh();
};

$("btnVm").onclick = async () => {
  const d = await api("/api/voice/voicemeeter/start", {});
  $("voiceMsg").textContent = d.message;
  $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  setTimeout(refresh, 2000);
};

// 虚拟麦克风：换变声输出到哪条虚拟线（实时会话要重启一次才生效）
$("voiceOut").onchange = async (ev) => {
  if (ev && ev.isTrusted === false) return;
  const dev = $("voiceOut").value;
  $("voiceMsg").textContent = "正在切换虚拟麦克风（实时会话在跑的话要重启一次）...";
  $("voiceMsg").className = "msg";
  const d = await api("/api/voice/output/set", {device: dev});
  $("voiceMsg").textContent = d.message;
  $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  refresh();
};

// 唇音对齐：画面延迟多少毫秒（运行时生效，不用重启管线）
// ⚠ 这段是在「变声换 RVC」那轮被误删的（路由 /api/lipsync/set 也没了）→ 下拉点了没反应
$("lipsyncSel").onchange = async (ev) => {
  // 这里**故意不挡** isTrusted===false：程序改 .value 本身不会触发 change 事件，
  // 所以没有"程序性改动回灌"的风险；而挡了会让自动化验收（select_option）测不出来。
  const ms = parseInt($("lipsyncSel").value, 10) || 0;
  $("voiceMsg").textContent = "正在改画面延迟...";
  $("voiceMsg").className = "msg";
  const d = await api("/api/lipsync/set", {ms: ms});
  $("voiceMsg").textContent = d.message;
  $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  refresh();
};

// 噪声门限（灵敏度）：热生效
$("rvcGate").onchange = async (ev) => {
  // 这里**故意不挡** isTrusted===false：程序改 .value 本身不会触发 change 事件，
  // 没有"程序性改动回灌"的风险；挡了会让自动化验收测不出来（同 lipsyncSel）。
  const db = Number($("rvcGate").value);
  $("voiceMsg").textContent = "正在改噪声门限...";
  $("voiceMsg").className = "msg";
  const d = await api("/api/voice/set", {noise_gate_dbfs: db, user: true});
  $("voiceMsg").textContent = d.message;
  $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  refresh();
};

// 自己听那一路（第二路输出）：要重启实时会话
$("voiceOut2").onchange = async (ev) => {
  // 同上：不挡 isTrusted===false（程序改 .value 不会触发 change 事件）
  const dev = $("voiceOut2").value;
  $("voiceMsg").textContent = "正在换「自己听」的输出（要重启一次变声，约 10 秒）...";
  $("voiceMsg").className = "msg";
  const d = await api("/api/voice/output2/set", {device: dev});
  $("voiceMsg").textContent = d.message;
  $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  refresh();
};

// 重新应用（换了耳机/换了设备后点它）
$("btnVoiceApply").onclick = async () => {
  $("voiceMsg").textContent = "正在重新应用变声设置（重启一次会话，约 10 秒）...";
  $("voiceMsg").className = "msg";
  const d = await api("/api/voice/restart", {user: true});
  $("voiceMsg").textContent = d.message;
  $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  refresh();
};

// 拾音麦克风：默认「跟随系统」
$("voiceIn").onchange = async (ev) => {
  if (ev && ev.isTrusted === false) return;
  const dev = $("voiceIn").value;
  $("voiceMsg").textContent = "正在切换拾音麦克风（实时会话在跑的话要重启一次）...";
  $("voiceMsg").className = "msg";
  const d = await api("/api/voice/input/set", {device: dev});
  $("voiceMsg").textContent = d.message;
  $("voiceMsg").className = "msg " + (d.ok ? "ok" : "err");
  refresh();
};
async function monStopPlayback() {
  if (monAbort) { try { monAbort.abort(); } catch (e) {} monAbort = null; }
}
async function monStartPlayback(url, attempt) {
  await monStopPlayback();
  attempt = attempt || 0;
  // 计数归零：worklet 节点是复用的，不清零的话"断流 N 次"会一直累加
  monLagMs = 0; monDropped = 0; monUnderruns = 0; monCtxRate = 0;
  try {
    // ⚠ 每次「开始监听」都**重建 AudioContext**（2026-12-15 晚加）：
    //   Chrome 的 AudioContext 一旦创建就绑定了当时的默认播放设备，
    //   换了耳机（Windows 默认设备变了）它**不会**自动跟过去 →
    //   听起来就是"换了耳机就没声"。重建一次就会用上当前的默认设备。
    try { if (monCtx) { try { await monCtx.close(); } catch (e) {} } } catch (e) {}
    monCtx = null; monNode = null; monGain = null;
    if (true) {
      // ⚠ 采样率必须和音频流**一致**（2026-12-15 修"原声也抖"的根因）：
      //   浏览器的 AudioContext 默认跟随**输出设备**（本机是 SPDIF@96 kHz），
      //   而采集流是 48 kHz → 播放端消耗速度是送来的两倍 →
      //   浏览器缓冲被抽干 → 页面上的「断流 N 次」一路涨 → 听起来就是抖。
      //   Chrome 支持指定采样率（实测 new AudioContext({sampleRate:48000})
      //   会真的跑在 48000），由系统/驱动负责转成设备需要的 96 kHz。
      //   先问服务端要它用的速率，避免两边写死。
      let want = 48000;
      try {
        const st = await fetch(url.replace(/\/pcm.*$/, "/state"));
        const j = await st.json();
        if (j && j.rate) want = j.rate;
        monSrcRate = j.rate || want;
        monDevRate = j.in_rate || 0;
      } catch (e) { /* 拿不到就用默认 48000 */ }
      monCtx = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: want, latencyHint: "interactive"});
      await monCtx.audioWorklet.addModule("/audio-worklet.js");
    }
    await monCtx.resume();
    {
      monNode = new AudioWorkletNode(monCtx, "pcm-player");
      monGain = monCtx.createGain();
      monGain.gain.value = 0.9;
      monNode.connect(monGain);
      monGain.connect(monCtx.destination);
      // worklet 每 0.5 秒报一次实际排队量 → 延迟可见
      monNode.port.onmessage = (e) => {
        const d = e.data || {};
        monLagMs = d.lagMs;
        monDropped = d.dropped;
        monUnderruns = d.underruns || 0;
        monCtxRate = d.ctxRate || 0;
        if (d.dataRate) monSrcRate = d.dataRate;
      };
    }
    try { monNode.port.postMessage({reset: true, dataRate: monSrcRate || 48000}); } catch (e) {}
    // 兜底：3 秒后如果还没攒够缓冲（理论上服务端一定会送来），强制开播，
    // 免得"一直不出声"。2026-12-15 起 worklet 不再自己数 tick 兜底
    //（Chrome 起播预热会把那 150 个 tick 瞬间跑完 → 起播瞬间一串欠载）。
    setTimeout(() => {
      try { if (monNode) monNode.port.postMessage({forceStart: true}); } catch (e) {}
    }, 3000);
    monAbort = new AbortController();
    const resp = await fetch(url, {signal: monAbort.signal});
    const reader = resp.body.getReader();
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      const n = value.byteLength >> 1;
      const buf = new Int16Array(n);
      for (let i = 0; i < n; i++) buf[i] = value[2 * i] | (value[2 * i + 1] << 8);
      monNode.port.postMessage(buf, [buf.buffer]);
    }
    // 服务端把监听重启了（比如换了监听源）→ 连接被掐断，这里自动接回去
    if (monAbort && !monAbort.signal.aborted && attempt < 5) {
      setTimeout(() => monStartPlayback(url, attempt + 1), 1500);
    }
  } catch (e) {
    if (monAbort && !monAbort.signal.aborted) {
      console.warn("[试听]", e);
      if (attempt < 5) setTimeout(() => monStartPlayback(url, attempt + 1), 1500);
    }
  }
}
$("btnMonStart").onclick = async () => {
  const key = $("monSel").value;
  $("monMsg").textContent = "正在起监听…";
  $("monMsg").className = "msg";
  const d = await api("/api/voice/monitor/start", {source: key});
  $("monMsg").textContent = d.message;
  $("monMsg").className = "msg " + (d.ok ? "ok" : "err");
  // 2026-12-14 修：只要监听进程在跑，**浏览器端就一定要起播放**。
  // 原来只看 d.ok，服务端回「已经在监听了」时 d.ok=false → 点按钮一声不响。
  const mon = d.monitor || {};
  if (d.ok || mon.running) {
    const port = mon.port || 13006;
    monStartPlayback("http://127.0.0.1:" + port + "/pcm");
  }
  refresh();
};
$("btnMonStop").onclick = async () => {
  await monStopPlayback();
  const d = await api("/api/voice/monitor/stop", {});
  $("monMsg").textContent = d.message;
  $("monMsg").className = "msg";
  refresh();
};

// ---- 预览弹窗（独立小窗口）----
// 需求：把预览画面单独拎出来弹一个窗；弹窗能关；关掉后再点这个按钮能再弹出来。
// 实现要点：
//   ① window.open 必须**在用户点击事件里**直接调用，否则会被浏览器当弹窗拦掉；
//   ② 不加 noopener —— 加了就拿不到窗口引用，没法判断「还开着没有」/没法聚焦；
//      同源页面之间没有跨域风险；
//   ③ 预览源用 localStorage 同步给弹窗（同源两窗口共享，storage 事件会通知对面），
//      这样主页面切到「设备回路」时，弹窗也跟着切；
//   ④ 弹窗自己拉 /api/state，主页面关了它照样能看画面。
const PREV_SRC_KEY = "lfs_prev_src";
let popupWin = null;
let lastSavedSrc = "";
function savePrevSrc() {
  try { localStorage.setItem(PREV_SRC_KEY, previewSrc); } catch (e) {}
}
$("btnPopup").onclick = () => {
  savePrevSrc();
  if (popupWin && !popupWin.closed) {
    try { popupWin.focus(); } catch (e) {}
    $("popupMsg").textContent = "预览弹窗已经开着（在前面呢）";
    $("popupMsg").className = "hint";
    return;
  }
  const w = 1000;
  const h = Math.round(w * 9 / 16) + 90;      // 按 16:9 画面算窗口高 + 标题栏
  popupWin = window.open("/popup?src=" + encodeURIComponent(previewSrc),
                         "lfs_preview_popup",
                         "width=" + w + ",height=" + h +
                         ",menubar=no,toolbar=no,location=no,status=no" +
                         ",resizable=yes,scrollbars=no");
  if (!popupWin) {
    $("popupMsg").textContent = "浏览器把这个弹窗拦了：允许本页「弹出窗口」后再点一次";
    $("popupMsg").className = "hint err";
    return;
  }
  $("popupMsg").textContent = "预览弹窗已打开（把它关掉后，再点这个按钮就能再弹出来）";
  $("popupMsg").className = "hint";
};

async function getJson(path) {
  const r = await fetch(path);
  return await r.json();
}

async function api(path, body) {
  // 所有控制接口都是 POST（body 可空）。返回非 JSON 时也要给出可读信息，别静默抛错。
  const opt = {method: "POST", headers: {"Content-Type": "application/json"},
                body: JSON.stringify(body || {})};
  const r = await fetch(path, opt);
  const t = await r.text();
  try { return JSON.parse(t); }
  catch (e) { return {ok: false, message: (r.status ? ("HTTP " + r.status + " ") : "") + t}; }
}

async function loadFaces() {
  const r = await fetch("/api/sources");
  const d = await r.json();
  const grid = $("faceGrid");
  grid.innerHTML = "";
  d.sources.forEach(s => {
    const b = document.createElement("button");
    b.className = "face" + (s.name === selectedFace ? " sel" : "");
    b.innerHTML = `<img src="${s.url}"><span>${s.name}</span>`;
    b.title = "单击选中；双击直接换成这张脸";
    b.onclick = () => { selectedFace = s.name; loadFaces(); };
    b.ondblclick = async () => { selectedFace = s.name; await loadFaces(); await switchFace(); };
    grid.appendChild(b);
  });
  if (!selectedFace && d.sources.length) { selectedFace = d.sources[0].name; loadFaces(); }
}

async function loadDevices() {
  const r = await fetch("/api/vcam/devices");
  const d = await r.json();
  const sel = $("vcamDev");
  const cur = sel.value;
  sel.innerHTML = '<option value="">自动（第一个可用设备）</option>';
  (d.devices || []).forEach(n => {
    const o = document.createElement("option"); o.value = n; o.textContent = n; sel.appendChild(o);
  });
  if (cur) sel.value = cur;
  $("vcamDevNote").textContent = d.note || "";
  if (!d.devices || !d.devices.length) {
    $("vcamDevNote").textContent = d.note || "没找到可写入的虚拟摄像头设备";
  }
}

// ---- 变声实时状态带（2026-12-14 加）----
// 为什么加：变声"没声音"的时候，页面上完全看不出来——声音可能没进
// 虚拟条（选错）、可能被门限压成静音、也可能被 GPU 挤到丢块。
// 这里把这三件事都摆到台面上。
function dbToPct(db) {
  if (db === null || db === undefined || db < -90) return 0;
  const p = (db + 60) / 60 * 100;          // -60..0 dBFS -> 0..100%
  return Math.max(0, Math.min(100, p));
}
function updateVoiceStat(vo) {
  const running = !!vo.running;
  const st = vo.stats || {};
  $("vstatDot").className = "vdot" + (running ? " on" : "");
  $("vstatText").textContent = running
    ? ("变声运行中 · " + (vo.model || "") + "（" + (vo.pitch > 0 ? "+" : "") +
       vo.pitch + " 半音）")
    : (vo.service_running ? "变声：已关闭（变声服务在跑）" : "变声：未运行（变声服务没起来）");
  $("vstatProc").textContent = running
    ? ("每块 " + (st.avg_proc_ms || 0) + " ms（最大 " + (st.max_proc_ms || 0) + " ms）"
       + " · 输出欠载 " + (st.underrun || 0)
       + " · 丢弃 " + (st.late || 0)
       + " · 限幅 " + (st.limited || 0)
       + " · 已跑 " + Math.round(st.uptime || 0) + " 秒")
    : "—";
  const dev = vo.output_device || vo.output || "";
  $("vstatOutDev").textContent = dev || "—";
  const warn = $("vstatWarn");
  if (running && dev && dev.indexOf("Voicemeeter Input") !== 0) {
    warn.className = "vwarn";
    warn.textContent = "⚠ 输出接的是「" + dev + "」，这条虚拟条默认没接 B1 → 对面听不到！"
                     + "请把「虚拟麦克风」选成「Voicemeeter Input …」。";
  } else if (running) {
    warn.className = "vwarn ok";
    warn.textContent = "✓ 输出已接 Voicemeeter Input（B1 = 聊天软件里选的虚拟麦克风）";
  } else {
    warn.className = "vwarn ok";
    warn.textContent = "";
  }
  $("vstatExtra").textContent = running ? ("音色 " + (vo.model || "")) : "";
  $("btnVoiceToggle").textContent = running ? "停止变声" : "开启变声";
  $("vstatHint").textContent = running ? "" : "选好上面的音色，点「开启变声」";
}
async function refresh() {
  const s = await getJson("/api/state");
  $("portTxt").textContent = s.port;
  const p = s.pipeline, v = s.vcam;
  const lb = s.loopback || {running: false, stats: {}};
  const sw = s.swap || {};
  // 采集分辨率下拉框跟管线实际档位对齐（服务端是唯一真相）；
  // 用户手动改过但还没重启管线时不覆盖他的选择（靠 resTouched 记住）。
  if (!resTouched && p.running && p.stats && p.stats.width && p.stats.height) {
    const want = p.stats.width + "x" + p.stats.height;
    const has = Array.prototype.some.call($("res").options, o => o.value === want);
    if (has && $("res").value !== want) $("res").value = want;
  }
  $("pipePill").textContent = !p.running ? "换脸：已停止"
                        : (sw.enabled ? "换脸：运行中" : "换脸：直通原画面");
  $("pipePill").className = "pill " + (p.running ? "on" : "off");
  $("vcamPill").textContent = v.running ? ("虚拟摄像头：推送中 " + (v.device || "")) : "虚拟摄像头：已关闭";
  $("vcamPill").className = "pill " + (v.running ? "on" : "off");
  // 变声：下拉框跟服务端状态对齐（服务端是唯一真相）
  const vo = s.voice || {};
  $("voicePill").textContent = vo.running
    ? ("变声：" + (vo.model || "运行中"))
    : "变声：已关闭";
  $("voicePill").className = "pill " + (vo.running ? "on" : "off");
  updateVoiceStat(vo);
  // 变调 / 音色相似度滑块（服务端是唯一真相）
  if (vo.pitch !== undefined && vo.pitch !== null) {
    const pv = Number(vo.pitch);
    if (parseInt($("rvcPitch").value, 10) !== pv) $("rvcPitch").value = pv;
    $("rvcPitchTxt").textContent = (pv > 0 ? "+" : "") + pv + " 半音";
  }
  if (vo.index_rate !== undefined && vo.index_rate !== null) {
    const rv = Math.round(Number(vo.index_rate) * 100);
    if (parseInt($("rvcRate").value, 10) !== rv) $("rvcRate").value = rv;
    $("rvcRateTxt").textContent = rv + "%";
  }
  if (!voiceBusy && voiceList.length && vo.model) {
    if ($("voiceSel").value !== vo.model) $("voiceSel").value = vo.model;
  }
  $("btnVm").style.display = vo.voicemeeter ? "none" : "inline-block";
  // 虚拟麦克风（变声输出到哪条虚拟线）
  const outs = vo.outputs || [];
  if (outs.length && $("voiceOut").options.length !== outs.length) {
    const osel = $("voiceOut");
    const cur = osel.value || vo.output || "";
    osel.innerHTML = "";
    outs.forEach(o => {
      const opt = document.createElement("option");
      opt.value = o.name;
      opt.textContent = o.name;
      osel.appendChild(opt);
    });
    osel.value = cur;
  }
  if (vo.output && $("voiceOut").value !== vo.output) {
    // ⚠ PortAudio 会截断设备名（"Voicemeeter Input (VB-Audio Voi"），
    //   服务里存的是简称 → 找不到完全一样的就按前缀配。
    const osel = $("voiceOut");
    const exact = Array.prototype.slice.call(osel.options).find(o => o.value === vo.output);
    if (exact) {
      osel.value = vo.output;
    } else {
      const pre = Array.prototype.slice.call(osel.options).find(
        o => o.value.indexOf(vo.output) === 0 || vo.output.indexOf(o.value) === 0);
      if (pre) osel.value = pre.value;
    }
  }
  const curOut = (vo.outputs || []).find(o => o.name === vo.output);
  $("voiceOutNote").textContent = curOut ? (curOut.note || "") : "";
  // 拾音麦克风：默认「跟随系统」，其它设备可选
  const vin = vo.input || {};
  const cands = vin.candidates || [];
  if (cands.length && $("voiceIn").options.length !== cands.length + 1) {
    const isel = $("voiceIn");
    isel.innerHTML = "";
    const auto = document.createElement("option");
    auto.value = "";
    auto.textContent = "跟随系统（Windows 当前默认）";
    isel.appendChild(auto);
    cands.forEach(c => {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = c.name;
      isel.appendChild(opt);
    });
  }
  const wantIn = vin.follows_system ? "" : (vin.device || "");
  if ($("voiceIn").value !== wantIn) $("voiceIn").value = wantIn;
  $("voiceInNote").textContent = vin.follows_system
    ? ("现在用的是：" + (vin.device || "（没读到系统默认设备）"))
    : ("手动指定：" + (vin.device || ""));
  // 唇音对齐
  const lip = s.lipsync || {};
  const lsel = $("lipsyncSel");
  if (lip.video_delay_ms != null) {
    const cur = String(lip.video_delay_ms);
    // 当前生效值可能不在档位表里（比如以前设的 240 ms）→ 补一条「当前值」
    if (![].slice.call(lsel.options).some(o => o.value === cur)) {
      const o = document.createElement("option");
      o.value = cur;
      o.textContent = cur + " ms（当前值）";
      lsel.appendChild(o);
    }
    if (lsel.value !== cur) lsel.value = cur;
  }
  $("lipsyncNote").textContent = lip.video_delay_ms
    ? ("变声链路慢约 " + (lip.voice_latency_ms || 222) + " ms，现在画面慢 " +
       lip.video_delay_ms + " ms（先用 500 一档，再按嘴型上下微调）")
    : ("变声链路慢约 " + (lip.voice_latency_ms || 222) + " ms（没补偿时嘴会跑在声音前面）");
  // 噪声门限 + 输入电平 + 自己听那一路
  const gate = s.voice || {};
  if (gate.noise_gate_dbfs != null) {
    const g = String(gate.noise_gate_dbfs);
    const gsel = $("rvcGate");
    if (![].slice.call(gsel.options).some(o => o.value === g)) {
      const o = document.createElement("option");
      o.value = g; o.textContent = g + " dBFS（当前值）";
      gsel.appendChild(o);
    }
    if (gsel.value !== g) gsel.value = g;
  }
  const inDb = gate.in_db;
  $("rvcInDb").textContent = (inDb != null && inDb !== 0)
    ? (inDb.toFixed(1) + " dBFS") : "（变声没在跑）";
  $("rvcGateTxt").textContent = "已挡掉 " + (gate.gated || 0) + " 块";

  // 「自己听」那一路的下拉
  const pbs = gate.playbacks || [];
  const o2 = $("voiceOut2");
  const want2 = ["default"].concat(pbs.map(p => p.name));
  const have2 = [].slice.call(o2.options).map(o => o.value);
  if (have2.length !== want2.length || have2.some((v, i) => v !== want2[i])) {
    const cur = o2.value;
    o2.innerHTML = "";
    const oDef = document.createElement("option");
    oDef.value = "default";
    oDef.textContent = "系统默认播放设备（跟随 Windows）";
    o2.appendChild(oDef);
    pbs.forEach(p => {
      const o = document.createElement("option");
      o.value = p.name;
      o.textContent = p.name;
      o2.appendChild(o);
    });
    if (cur && want2.indexOf(cur) >= 0) o2.value = cur;
  }
  const spec2 = gate.output2_spec || "";
  if (spec2 && o2.value !== spec2) {
    if ([].slice.call(o2.options).some(o => o.value === spec2)) o2.value = spec2;
  }
  $("sysDefaultOut").textContent = gate.default_output || "（没读到）";
  $("voiceOut2Note").textContent = gate.out2_blocks
    ? ("已写 " + gate.out2_blocks + " 块到这一路")
    : (gate.running ? "（还没写）" : "（变声没在跑）");

  // 试听
  const mo = s.monitor || {};
  const srcs = mo.sources || [];
  if (srcs.length && $("monSel").options.length !== srcs.length) {
    const msel = $("monSel");
    const cur = msel.value || (srcs[0] && srcs[0].key) || "";
    msel.innerHTML = "";
    srcs.forEach(x => {
      const opt = document.createElement("option");
      opt.value = x.key;
      opt.textContent = x.label;
      msel.appendChild(opt);
    });
    msel.value = cur;
  }
  // 下拉框要跟服务端的**当前监听源**对齐（2026-12-14 深夜修）：
  // 原来只有"选项数量变了"才重建，重建后保留的是**页面上的旧值**，
  // 于是下拉框显示的和实际在采的不是一个东西 ——
  // 点「开始监听」会按那个旧值去 POST，静默把监听源换了（本轮实测踩到：
  // 服务端在采 USB 麦，页面下拉还停在"变声后"，一点就切回 B1）。
  if (mo.key && $("monSel").value !== mo.key) $("monSel").value = mo.key;
  $("btnMonStart").textContent = mo.running ? "重新开始监听" : "开始监听";
  if (mo.running) {
    // 试听延迟可见：worklet 报的排队毫秒数 + 累计丢弃的样本数
    // 采样率也要看得见：流和浏览器不一致 = 缓冲必被抽干 = 抖动（2026-12-15）
    const rateBad = monCtxRate && monSrcRate && Math.abs(monCtxRate - monSrcRate) > 1;
    const rateTxt = monCtxRate
      ? ("　采样率 流 " + (monSrcRate / 1000).toFixed(0) + " kHz / 浏览器 " +
         (monCtxRate / 1000).toFixed(0) + " kHz" +
         (rateBad ? " ⚠ 不一致（会抖动）" : " ✓"))
      : "";
    // 实时电平（2026-12-15 加）：peak 是**历史最大值**，母线中途断了也不掉回 0，
    // 于是"听不见"这件事在页面上完全看不出来。peak_recent 是最近 ~1 秒的峰值。
    const pr = mo.peak_recent || 0;
    const lvlTxt = pr > 0.001
      ? ("实时 " + (20 * Math.log10(pr)).toFixed(1) + " dBFS")
      : "实时 静音";
    $("monMsg").textContent = "正在监听：" + (mo.device || "") +
      "（peak " + (mo.peak || 0) + " · " + lvlTxt + "）" +
      " · 播放延迟 " + (monLagMs || 0) + " ms" +
      (monDropped ? " · 已丢弃 " + Math.round(monDropped / 48) + " ms" : "") +
      (monUnderruns ? " · 断流 " + monUnderruns + " 次" : "") +
      rateTxt;
    $("monMsg").className = "msg" + (rateBad ? " err" : " ok");
  } else {
    // 监听停了就把这行清掉：留着上一行的数字会让人以为还在听
    $("monMsg").textContent = "未在监听";
    $("monMsg").className = "msg";
  }
  // 变声说明：现在变声本体在**变声服务**里，延迟/欠载看上面「处理耗时」那行
  $("voiceNote").textContent = "";
  // 卡②按钮三态：没跑→启动换脸 / 换脸中→关闭换脸(直通) / 直通中→恢复换脸
  if (!p.running) $("btnStart").textContent = "启动换脸";
  else $("btnStart").textContent = sw.enabled ? "关闭换脸（直通原画面）" : "恢复换脸";
  // 卡③按钮：虚拟摄像头预览的启停
  $("btnLoop").textContent = lb.running ? "停止预览虚拟摄像头" : "在页面里预览这个虚拟摄像头";
  if (p.running) {
    const st = p.stats || {};
    $("sFps").textContent = st.fps ?? "—";
    $("sFrame").textContent = st.avg_frame_ms ?? "—";
    $("sHit").textContent = st.face_hit_rate != null ? (st.face_hit_rate * 100).toFixed(1) + "%"
                        : (sw.enabled ? "—" : "直通中");
    $("sFrames").textContent = st.frames ?? "—";
    // 摄像头被别的程序抢走（最常见：QQ 视频通话用同一个摄像头）。
    // 2026-12-16：管线不再因为读不到帧而死掉，会一直等摄像头放回来。
    if (st.camera_lost) {
      $("previewMsg").textContent =
        "摄像头被别的程序占着（多半是 QQ 视频通话）—— 管线在等，" +
        "摄像头一放回来就自动恢复换脸，不用重启。" +
        "想让 QQ 看到换脸画面：QQ 里摄像头选“OBS Virtual Camera”，" +
        "并且选完完全退出 QQ 再重开。";
      $("previewMsg").className = "msg err";
    }
  } else {
    ["sFps","sFrame","sHit","sFrames"].forEach(k => $(k).textContent = "—");
  }
  // 预览源：开了设备回路预览就默认显示设备回路（用户手动切过就不动）
  if (!userPickedSrc && lb.running) previewSrc = "device";
  // 源变了就同步给预览弹窗（localStorage 同源共享）
  if (previewSrc !== lastSavedSrc) { lastSavedSrc = previewSrc; savePrevSrc(); }
  $("prevSrc").textContent = previewSrc === "device" ? "设备回路（虚拟摄像头读回）" : "管线输出";
  $("btnSrc").textContent = previewSrc === "device" ? "切到：管线输出" : "切到：设备回路";
  applyFlip(s);
  applyPreview(s);
  const lg = await fetch("/api/log?which=pipe").then(r => r.json());
  $("pipeLog").textContent = (lg.lines || []).join("\n");
  const vl = await fetch("/api/log?which=vcam").then(r => r.json());
  $("vcamLog").textContent = (vl.lines || []).join("\n");
  if (v.stats && v.stats.error) {
    $("vcamMsg").textContent = "错误：" + v.stats.error;
    $("vcamMsg").className = "msg err";
  } else if (v.running && v.stats && v.stats.waiting) {
    $("vcamMsg").textContent = "等待画面源：换脸管线还没出画面（点卡②「启动换脸」）";
    $("vcamMsg").className = "msg";
  }
}

function applyPreview(s) {
  const p = s.pipeline, lb = s.loopback || {running: false, stats: {}};
  const ps = p.stats || {}, ls = lb.stats || {};
  // 预览区长宽比跟着「实际画面」走
  let w = 0, h = 0;
  if (previewSrc === "device" && ls.width) { w = ls.width; h = ls.height; }
  else if (ps.width) { w = ps.width; h = ps.height; }
  if (!w) { const [rw, rh] = $("res").value.split("x").map(Number); w = rw; h = rh; }
  if (prevSize) {
    // 用户手动拖过 → 宽度用他拖出来的，**高度按当前画面的比例现算**
    // （换了分辨率/换了源，比例也不会漂）
    const hh = Math.round(prevSize.w * h / w);
    $("prevBox").style.aspectRatio = "auto";
    $("prevBox").style.maxWidth = "100%";
    $("prevBox").style.width = prevSize.w + "px";
    $("prevBox").style.height = hh + "px";
    $("prevRes").textContent = prevSize.w + "×" + hh +
      (previewSrc === "device" ? "（手动拖过；画面 " + w + "×" + h + "）" : "（手动拖过）");
  } else {
    // 自动：跟着画面比例，但**不要铺满整栏**（paul 反馈「太大了」）
    //   → 默认最多 720 宽；拖右下角可以自由改，双击恢复这个默认
    $("prevBox").style.aspectRatio = w + "/" + h;
    $("prevBox").style.maxWidth = "720px";
    $("prevBox").style.width = "";
    $("prevBox").style.height = "";
    $("prevRes").textContent = w + "×" + h + (previewSrc === "device" ? "（设备回路读回的实际分辨率）" : "");
  }

  const running = previewSrc === "device" ? lb.running : p.running;
  if (!running) {
    if (curPreviewUrl) { $("preview").removeAttribute("src"); curPreviewUrl = ""; }
    $("prevOverlay").style.display = "block";
    // 说清楚到底是「推流」还是「设备回路」没开 —— 这两件事以前混成一句
    // 「虚拟摄像头预览没开」，害得人以为虚拟摄像头明明开着、页面却说有冲突。
    $("prevOverlay").textContent = previewSrc === "device"
      ? (s.vcam && s.vcam.running
          ? "设备回路没开（虚拟摄像头推流是开着的）→ 点卡③「在页面里预览这个虚拟摄像头」"
          : "虚拟摄像头没在推流 → 点卡③「开启虚拟摄像头」")
      : "换脸管线没在跑 → 点卡②「启动换脸」";
    $("previewMsg").textContent = "";
    return;
  }
  const url = previewSrc === "device" ? s.loopback_url : s.preview_url;
  if (url !== curPreviewUrl) { $("preview").src = url; curPreviewUrl = url; }
  $("prevOverlay").style.display = "none";
  if (previewSrc === "device") {
    const f = ls.fps != null ? ls.fps + " fps" : "—";
    $("previewMsg").textContent = "设备回路：" + (lb.device || "") + " " + f +
      "（" + (ls.frames || 0) + " 帧）｜换脸：" + (s.swap && s.swap.enabled ? "开" : "直通原画面");
    $("previewMsg").className = "msg";
  } else {
    $("previewMsg").textContent = "管线输出：换脸管线自己的画面（虚拟摄像头推的就是它）";
    $("previewMsg").className = "msg";
  }
}

let resTouched = false;   // 用户手动改了分辨率下拉框但还没重启管线 → 轮询别把档位改回去
$("res").onchange = () => { resTouched = true; };
function res() { const [w,h] = $("res").value.split("x").map(Number); return {width:w, height:h}; }

async function switchFace() {
  if (!selectedFace) {
    $("pipeMsg").textContent = "先在卡①选一张脸";
    $("pipeMsg").className = "msg err";
    return;
  }
  $("pipeMsg").textContent = "正在切换到 " + selectedFace + "（重启管线，1~2 秒）...";
  $("pipeMsg").className = "msg";
  const d = await api("/api/face/switch", {source: selectedFace});
  $("pipeMsg").textContent = d.message;
  $("pipeMsg").className = "msg " + (d.ok ? "ok" : "err");
  setTimeout(refresh, 1000);
}
$("btnSwitchFace").onclick = switchFace;
$("btnDelFace").onclick = async () => {
  if (!selectedFace) {
    $("delMsg").textContent = "先选一张脸再删";
    return;
  }
  const name = selectedFace;
  const d = await api("/api/face/delete", {name: name});
  $("delMsg").textContent = d.message;
  if (d.ok) {
    selectedFace = "";
    await loadFaces();
    $("btnUndoFace").style.display = d.trash ? "inline-block" : "none";
    $("btnUndoFace").dataset.trash = d.trash || "";
  }
  setTimeout(refresh, 800);
};
$("btnUndoFace").onclick = async () => {
  const trash = $("btnUndoFace").dataset.trash || "";
  const d = await api("/api/face/undo", {trash: trash});
  $("delMsg").textContent = d.message;
  if (d.ok) { $("btnUndoFace").style.display = "none"; await loadFaces(); }
};

$("btnStart").onclick = async () => {
  const st = await getJson("/api/state");
  if (!st.pipeline.running) {
    const o = Object.assign({source: selectedFace, enhance: $("enhance").checked, trt: $("trt").checked}, res());
    const d = await api("/api/pipeline/start", o);
    if (d.ok) resTouched = false;   // 已按选的档位重启 → 之后下拉框跟管线（服务端）对齐
    $("pipeMsg").textContent = d.message; $("pipeMsg").className = "msg " + (d.ok ? "ok" : "err");
  } else {
    // 已经在跑 → 这个按钮变成「关闭换脸（直通原画面）/ 恢复换脸」
    const on = !(st.swap && st.swap.enabled);
    const d = await api("/api/swap/set", {on: on});
    $("pipeMsg").textContent = d.message; $("pipeMsg").className = "msg " + (d.ok ? "ok" : "err");
  }
  setTimeout(refresh, 800);
};
$("btnStop").onclick = async () => {
  const d = await api("/api/pipeline/stop");
  $("pipeMsg").textContent = d.message; $("pipeMsg").className = "msg " + (d.ok ? "ok" : "err");
  setTimeout(refresh, 800);
};
$("btnSrc").onclick = () => {
  previewSrc = (previewSrc === "pipe") ? "device" : "pipe";
  userPickedSrc = true;
  refresh();
};
$("btnLoop").onclick = async () => {
  const st = await getJson("/api/state");
  const on = !(st.loopback && st.loopback.running);
  const d = await api(on ? "/api/vcam/preview/start" : "/api/vcam/preview/stop",
                      {device: $("vcamDev").value});
  $("vcamMsg").textContent = d.message; $("vcamMsg").className = "msg " + (d.ok ? "ok" : "err");
  if (on && d.ok) { previewSrc = "device"; userPickedSrc = false; }
  setTimeout(refresh, 1500);
};
$("btnVcamStart").onclick = async () => {
  const o = Object.assign({device: $("vcamDev").value}, res());
  const d = await api("/api/vcam/start", o);
  $("vcamMsg").textContent = d.message; $("vcamMsg").className = "msg " + (d.ok ? "ok" : "err");
  setTimeout(refresh, 1200);
};
$("btnVcamStop").onclick = async () => {
  const d = await api("/api/vcam/stop");
  $("vcamMsg").textContent = d.message; $("vcamMsg").className = "msg " + (d.ok ? "ok" : "err");
};
$("fileInput").onchange = async () => {
  const f = $("fileInput").files[0];
  if (!f) return;
  const buf = await f.arrayBuffer();
  const r = await fetch("/api/upload?name=" + encodeURIComponent(f.name), {method:"POST", body: buf});
  const d = await r.json();
  if (d.ok) { selectedFace = d.name; await loadFaces(); $("pipeMsg").textContent = "已上传 " + d.name; $("pipeMsg").className="msg ok"; }
  else { $("pipeMsg").textContent = d.message; $("pipeMsg").className="msg err"; }
};

loadFaces(); loadDevices(); loadVoices(); refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- 预览弹窗页面
# 独立小窗口（window.open）：把预览画面单独拎出来，可以拖到另一块屏、可以拉大拉小。
# 弹窗自己拉 /api/state，所以主页面关掉它照样能看；主页面切源靠 localStorage 同步
# （同源的两个窗口共享 localStorage，storage 事件会通知到对面）。
POPUP_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>live-faceswap 预览弹窗</title>
<style>
  html, body { margin:0; padding:0; height:100%; background:#000; color:#e6e8ee;
               font-family:"Microsoft YaHei", system-ui, sans-serif; overflow:hidden; }
  #stage { position:relative; width:100%; height:100%; display:flex; align-items:center; justify-content:center; }
  #pimg { max-width:100%; max-height:100%; display:block; background:#000; }
  /* 「只翻我看的预览」档：显示层翻转（output 档画面本身已是镜像，不能再翻） */
  #pimg.flip { transform:scaleX(-1); }
  #pbar { position:absolute; left:0; top:0; right:0; display:flex; gap:10px; align-items:center;
          padding:5px 10px; font-size:12px; color:#cfd6e4; background:rgba(0,0,0,.55); }
  #pclose { margin-left:auto; padding:3px 10px; font-size:12px; cursor:pointer; font-family:inherit;
            background:#2a3040; color:#e6e8ee; border:1px solid #3a4257; border-radius:6px; }
  #pclose:hover { background:#343b50; }
  #pmsg { position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
          color:#9aa3b8; font-size:14px; pointer-events:none; }
  .hidden { display:none !important; }
</style>
</head>
<body>
<div id="stage">
  <img id="pimg" alt="预览">
  <div id="pbar">
    <span id="psrc">—</span>
    <span id="pfps">—</span>
    <span id="pflip">—</span>
    <button id="pclose">关闭</button>
  </div>
  <div id="pmsg">等待画面…</div>
</div>
<script>
const $ = id => document.getElementById(id);
const SRC_KEY = "lfs_prev_src";
let curSrc = "pipe";
let curUrl = "";

// 初始源：**URL 参数优先**（主页面打开时带上当前源），没有就退回 localStorage
function initialSrc() {
  try {
    const q = new URLSearchParams(location.search).get("src");
    if (q === "pipe" || q === "device") return q;
  } catch (e) { /* 没有 URLSearchParams 就走 localStorage */ }
  return srcFromStorage() || "pipe";
}
// 跟随主页面：只认 localStorage（**不能走 initialSrc** —— 那儿 URL 参数优先级更高，
// 会把主页面后来的切换挡住 → 弹窗就再也不跟着切源了）
function srcFromStorage() {
  try {
    const v = localStorage.getItem(SRC_KEY);
    if (v === "pipe" || v === "device") return v;
  } catch (e) { /* localStorage 不可用就算了 */ }
  return null;
}
curSrc = initialSrc();
// 主页面切源时同步过来（同一浏览器的两个窗口共享 localStorage）
window.addEventListener("storage", (e) => {
  if (e.key !== SRC_KEY) return;
  const v = srcFromStorage();
  if (v && v !== curSrc) { curSrc = v; refresh(); }
});

async function refresh() {
  let s = null;
  try { s = await (await fetch("/api/state")).json(); } catch (e) { s = null; }
  if (!s) {
    $("pmsg").textContent = "连不上控制台服务（127.0.0.1:13008）";
    $("pmsg").classList.remove("hidden");
    return;
  }
  const lb = s.loopback || {running:false, stats:{}};
  const p = s.pipeline || {running:false, stats:{}};
  const running = curSrc === "device" ? lb.running : p.running;
  const st = curSrc === "device" ? (lb.stats||{}) : (p.stats||{});
  $("psrc").textContent = curSrc === "device"
    ? ("设备回路 " + (lb.device || "")) : "管线输出";
  $("pfps").textContent = st.fps != null ? (st.fps + " fps") : "—";
  const fm = (s.flip && s.flip.mode) || "none";
  $("pflip").textContent = "翻转：" + (({none:"不翻转", preview:"只翻我看的预览",
                                       output:"连输出一起翻"})[fm] || fm);
  if (fm === "preview") $("pimg").classList.add("flip");
  else $("pimg").classList.remove("flip");
  if (!running) {
    $("pmsg").textContent = curSrc === "device"
      ? "设备回路没开（虚拟摄像头没在推流）" : "换脸管线没在跑";
    $("pmsg").classList.remove("hidden");
    if (curUrl) { $("pimg").removeAttribute("src"); curUrl = ""; }
    return;
  }
  $("pmsg").classList.add("hidden");
  const url = curSrc === "device" ? s.loopback_url : s.preview_url;
  if (url !== curUrl) { $("pimg").src = url; curUrl = url; }
}

$("pclose").onclick = () => window.close();
refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- HTTP
# 试听用的 AudioWorklet：把页面收到的 PCM 连续播出来（不断片、不用解码 WAV）
AUDIO_WORKLET_JS = r"""
// 收到主线程发来的 Int16 PCM 块（s16le / 48kHz / 单声道），
// 在音频线程里连续补进输出缓冲；不够就补 0（静音），不会卡。
//
// 2026-12-14 修（"延迟 5~10 秒"的根因之一）：
//   原来这个 queue **只进不出**——主线程 fetch 到多少就 push 多少，
//   而播放端只按 AudioContext 的节奏消费。一旦生产快过消费
//   （或者网络抖动造成突发），队列里就堆起几秒的陈旧音频，
//   而且**永远不会释放** → 听到的声音越拖越远。
//   现在：队列总长度超过 MAX_LAG_SAMPLES 就**丢最旧的**，
//   把延迟钉死在上限以内；顺便在状态里报出实际排队毫秒数。
class PcmPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.queued = 0;             // 当前排队样本数
    this.dropped = 0;            // 累计丢弃样本数
    this.maxLagSamples = 48000;  // 最多允许排队 1 秒
    // 预缓冲：攒够才开播。2026-12-14 晚从 12000（0.25 秒）降到 4800（0.1 秒）：
    // 服务端现在是匀速送的（到达间隔中位 21.3 ms、p95 21.7 ms），
    // 不需要那么大的缓冲，而缓冲有多大就等于延时有多大。
    this.targetBuf = 4800;
    this.started = false;
    this.startTick = 0;
    this.forceStart = false;      // 页面兜底：3 秒还没攒够就强制开播
    this.off = 0;                // 当前队首块已消费到的位置
    this.underruns = 0;          // 累计欠载次数（缓冲被抽干）
    // 2026-12-15：起播瞬间的那次抽干**不算**断流。
    //   Chrome 起播会预热（先把音频渲染出来填输出缓冲），那段时间里
    //   缓冲会被一口抽干（实测起播 0.5 秒内 90 次欠载），
    //   但那是"还没开播"的正常现象，不是运行中断流。
    //   判据：缓冲连续两次报告都满 → 之后才算"稳"，这时才统计欠载。
    this.settled = false;
    this.lastQueued = 0;
    this.gain = 1;               // 输出增益（欠载时淡出、恢复时淡入）
    this.dataRate = 48000;       // 音频流的采样率（主线程告诉它）
    this.port.onmessage = (e) => {
      const buf = e.data;
      // 兜底开播：页面在起播 3 秒后发来（那时还没攒够缓冲就别再等了）
      if (buf && typeof buf === "object" && buf.forceStart) {
        this.forceStart = true;
        return;
      }
      // 重新开始监听时把计数清零（worklet 节点是复用的，计数不会自己归零）
      if (buf && typeof buf === "object" && buf.reset) {
        this.dropped = 0;
        this.underruns = 0;
        this.gain = 1;
        this.started = false;
        this.startTick = 0;
        this.forceStart = false;
        this.queue = [];
        this.queued = 0;
        this.off = 0;
        if (buf.dataRate) this.dataRate = buf.dataRate;
        return;
      }
      this.queue.push(buf);
      this.queued += buf.length;
      while (this.queued > this.maxLagSamples && this.queue.length > 1) {
        const old = this.queue.shift();
        this.queued -= old.length;
        this.dropped += old.length;
      }
    };
  }
  process(inputs, outputs) {
    const out = outputs[0];
    const left = out[0];
    const right = out.length > 1 ? out[1] : null;
    const n = left.length;
    left.fill(0);
    if (right) right.fill(0);
    // -- 预缓冲：没攒够先不出声（2026-12-14 修"抖动"）------------------ //
    // 服务器端已经改成匀速发送了，但浏览器这边仍要留一段缓冲，
    // 才能扛住网络/采集的瞬时抖动。攒够之前一律输出静音。
    //
    // 2026-12-15 修：原来还有"攒 150 个 tick 就强制开播"的兜底，
    //   但 Chrome 起播时会**预热**（先把音频渲染出来填输出缓冲），
    //   那 150 个 tick 在墙钟上只有 0.1~0.4 秒就被跑完 →
    //   兜底提前触发 → 缓冲还没到就开始播 → 一串欠载（实测起播瞬间 86 次）。
    // 现在改成：**等真数据**（服务端一定会送来，即使是静音），
    //   万一 3 秒还没到，由页面发 forceStart 兜底。
    if (!this.started) {
      if (this.queued < this.targetBuf && !this.forceStart) {
        this.startTick++;
        return true;
      }
      this.started = true;
    }
    // -- 消费（2026-12-14 重写）--------------------------------------- //
    // 原来这里用"逐样本指针"推进，但 **this.queued 从不递减** ——
    // 于是它只增不减，越过 maxLagSamples 后"丢最旧"逻辑就一直触发，
    // 持续丢数据 → 播放永远落后 1 秒而且断断续续。
    // 现在改成按块消费，消费多少就减多少，queued 才是真的排队量。
    let produced = 0;
    while (produced < n && this.queue.length) {
      const head = this.queue[0];
      const avail = head.length - this.off;
      const take = Math.min(avail, n - produced);
      for (let i = 0; i < take; i++) {
        const v = head[this.off + i] / 32768;
        left[produced + i] = v;
        if (right) right[produced + i] = v;
      }
      this.off += take;
      produced += take;
      this.queued -= take;
      if (this.off >= head.length) { this.queue.shift(); this.off = 0; }
    }
    if (produced < n) {
      // -- 欠载：不要"一刀切"到 0（那一下就是咔哒）------------------- //
      // 2026-12-14 修：原来这段淡出是**死代码** —— 它乘的是"没填出来的那段"，
      // 而那段在开头已经被 fill(0) 成 0 了，再乘还是 0，欠载依然是一次硬切。
      // 现在改成对**真正输出的样本**做增益斜坡：
      //   缓冲不够 → 2 ms 内淡出；缓冲恢复 → 2 ms 内淡入。
      // 宁可短暂小声，也不要一个突兀的断点。
      this.gain = Math.max(0, this.gain - n / 48000 / 0.002);
      if (this.settled) this.underruns++;
    } else {
      this.gain = Math.min(1, this.gain + n / 48000 / 0.002);
    }
    if (this.gain < 1) {
      for (let i = 0; i < produced; i++) {
        left[i] *= this.gain;
        if (right) right[i] *= this.gain;
      }
    }
    // 每 ~0.5 秒报一次实际排队量，页面把它显示出来（延迟可见）
    this._tick = (this._tick || 0) + 1;
    if (this._tick >= 24) {
      this._tick = 0;
      // 缓冲连续两次都满 → 算"已进入稳态"，之后的欠载才算断流
      if (this.queued >= this.targetBuf && this.lastQueued >= this.targetBuf) {
        this.settled = true;
      }
      this.lastQueued = this.queued;
      this.port.postMessage({
        queued: this.queued,
        dropped: this.dropped,
        underruns: this.underruns,
        // ⚠ 单位 bug（2026-12-15 修）：queued 是**样本数**，
        //   除以采样率得到的是**秒**，原来直接当毫秒显示 → 一直显示 "0 ms"，
        //   让人误以为缓冲是空的（其实是 240 ms）。
        lagMs: Math.round(this.queued / (this.dataRate || 48000) * 1000),
        // 采样率体检：流是多少、浏览器实际跑的是多少
        // 不一致 = 缓冲必被抽干 = 抖动（2026-12-15 抓到的主因）
        dataRate: this.dataRate || 48000,
        ctxRate: sampleRate,
      });
    }
    return true;
  }
}
registerProcessor('pcm-player', PcmPlayer);
"""


def _dshow_video_devices() -> list[str]:
    """用 ffmpeg 列出本机的 DirectShow 视频设备名（只是列，不打开设备）。"""
    import shutil
    import subprocess

    ff = ""
    for cand in (Path("C:/AI").glob("ffmpeg-*/bin/ffmpeg.exe"),):
        for p in cand:
            ff = str(p)
            break
        if ff:
            break
    if not ff:
        ff = shutil.which("ffmpeg") or ""
    if not ff:
        return []
    try:
        out = subprocess.run(
            [ff, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20,
            # 无窗口标志：ffmpeg 是控制台程序，不加会弹终端窗口（2026-12-14 修）
            creationflags=_NO_WINDOW,
        ).stdout.decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return []
    names = []
    # 行首可能有 "[dshow @ 0000...] " 这种前缀，用正则抓 `"名字" (video)`
    for m in re.finditer(r'"([^"]+)"\s*\(video\)', out):
        n = m.group(1).strip()
        if n and n not in names:
            names.append(n)
    return names


def vcam_devices(current: str = "") -> tuple[list[str], str]:
    """列出本机可用的（可写入的）虚拟摄像头设备。

    注意：**设备正被本机占用时不算错误**。
    早先的实现只用 pyvirtualcam「打开一个摄像头来问它叫什么」，
    一旦这个设备已经在推流（或者被别的软件占着），就打开失败 →
    页面上直接飘一句红字「没找到可写入的虚拟摄像头设备」，
    看着像坏了，其实设备好好的、正在推流（2026-12-13 实测踩到）。
    现在改成：能开就报它的名字；开不了就用 ffmpeg 列 dshow 设备，
    只保留像虚拟摄像头的那几个（OBS Virtual Camera / Unity Capture 之类）。
    """
    names: list[str] = []
    note = ""
    try:
        import pyvirtualcam
    except ImportError:
        return [], "没装 pyvirtualcam（pip install pyvirtualcam）"
    try:
        with pyvirtualcam.Camera(1280, 720, 30, print_fps=False) as cam:
            names.append(cam.device)
    except Exception as e:  # noqa: BLE001
        note = f"设备暂时打不开（可能正在推流/被别的软件占用）：{type(e).__name__}"
    # 兜底：列 dshow 设备，只留像虚拟摄像头的
    keywords = ("virtual camera", "obs", "unity", "capture")
    for n in _dshow_video_devices():
        low = n.lower()
        if any(k in low for k in keywords) and n not in names:
            names.append(n)
    if current and current not in names:
        names.insert(0, current)
    return names, note


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: State = State()

    def log_message(self, fmt, *args):
        pass
    def _send(self, body: bytes, ctype: str = "application/json; charset=utf-8", code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code: int = 200):
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"), code=code)

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/popup":
            # 预览弹窗（独立小窗口）的页面
            self._send(POPUP_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/audio-worklet.js":
            # 试听用的音频处理模块（AudioWorklet）
            self._send(AUDIO_WORKLET_JS.encode("utf-8"), "application/javascript; charset=utf-8")
            return
        if path == "/api/state":
            self._json(self.state.snapshot())
            return
        if path == "/api/sources":
            self._json({"sources": list_sources()})
            return
        if path == "/api/vcam/devices":
            devs, note = vcam_devices(self.state.vcam_device)
            self._json({"devices": devs, "note": note})
            return
        if path == "/api/log":
            which = "vcam" if "which=vcam" in self.path else ("voice" if "which=voice" in self.path else "pipe")
            src = {"vcam": VCAM_LOG, "voice": VOICE_LOG}.get(which, PIPE_LOG)
            self._json({"lines": read_log(src)})
            return
        if path == "/api/voice/voices":
            # 变声音色 = **RVC v2 模型**（变声服务的 /api/models）
            models = self.state.voice_models()
            voices = []
            for m in models:
                name = str(m.get("name") or "")
                if not name:
                    continue
                voices.append({
                    "name": name,
                    "label": name,
                    "backend": "rvc",
                    "source": str(m.get("source") or ""),
                    "license": str(m.get("license") or ""),
                    "license_note": str(m.get("license_note") or ""),
                    "sample_rate": m.get("sample_rate"),
                    "version": str(m.get("version") or ""),
                    "info": str(m.get("info") or ""),
                    "exists": True,
                })
            self._json({
                "voices": voices,
                "backend": "rvc",
                "service_running": self.state.voice_service_alive(),
                "service_port": voice_rvc.PORT,
                "default": self.state.rvc_model,
                "available": bool(voices),
                "note": "变声服务在 14101 端口（本地 RVC v2，GPU）",
                "chat_device": voice_control.CHAT_DEVICE,
            })
            return
        if path == "/api/voice/outputs":
            self._json({"outputs": self.state.voice_outputs(),
                        "current": self.state.rvc_output})
            return
        if path == "/api/voice/inputs":
            self._json({"inputs": self.state.voice_input_info()})
            return
        if path == "/api/voice/monitor/sources":
            self._json({"sources": self.state.monitor_sources(),
                        "monitor": self.state.monitor_status()})
            return
        if path.startswith("/face/"):
            name = path[len("/face/"):]
            f = ASSETS / name
            if not f.exists() or ".." in name:
                self._send(b"not found", "text/plain", 404)
                return
            data = f.read_bytes()
            ctype = "image/png" if f.suffix.lower() == ".png" else "image/jpeg"
            self._send(data, ctype)
            return
        self._send(b"not found", "text/plain", 404)

    def do_POST(self):  # noqa: N802
        path = self.path.split("?")[0]
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b""

        def body_json() -> dict:
            try:
                return json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError:
                return {}

        if path == "/api/pipeline/start":
            ok, msg = self.state.start_pipe(body_json())
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/pipeline/stop":
            ok, msg = self.state.stop_pipe()
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/vcam/start":
            ok, msg = self.state.start_vcam(body_json())
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/vcam/stop":
            ok, msg = self.state.stop_vcam()
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/vcam/preview/start":
            ok, msg = self.state.start_loopback(body_json())
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/vcam/preview/stop":
            ok, msg = self.state.stop_loopback()
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/swap/set":
            body = body_json()
            want = bool(body.get("on", True))
            ok, msg = self.state.set_swap(want)
            self._json({"ok": ok, "message": msg, "swap": self.state.snapshot()["swap"]})
            return
        if path == "/api/flip/set":
            body = body_json()
            ok, msg = self.state.set_flip(body.get("mode", "none"))
            self._json({"ok": ok, "message": msg,
                        "flip": self.state.snapshot()["flip"]})
            return
        if path == "/api/lipsync/set":
            body = body_json()
            ok, msg = self.state.set_video_delay(body.get("ms", 0))
            self._json({"ok": ok, "message": msg,
                        "lipsync": self.state.snapshot()["lipsync"]})
            return
        if path == "/api/face/switch":
            body = body_json()
            ok, msg = self.state.switch_face(body)
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/face/delete":
            body = body_json()
            ok, msg = self.state.delete_source(body.get("name", ""))
            trash = ""
            if ok:
                # 找到刚移走的那条记录，给页面一个「撤销」用
                tr = ROOT / ".trash"
                if tr.is_dir():
                    cands = sorted(tr.glob(f"{Path(body.get('name','')).stem}_*"), reverse=True)
                    if cands:
                        trash = cands[0].name
            self._json({"ok": ok, "message": msg, "trash": trash})
            return
        if path == "/api/face/undo":
            body = body_json()
            ok, msg = self.state.undo_delete(body.get("trash", ""))
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/voice/set":
            # 热切换音色 / 变调 / 相似度（不用重启实时会话）。
            # ⚠ 页面只在 isTrusted 的事件里发 user:true（防止页面自己把变声开起来），
            #   服务端再挡一道。
            body = body_json()
            user_ok = body.get("user") is True
            print(f"[webui] /api/voice/set {body!r} user={user_ok}", flush=True)
            if not user_ok:
                self._json({"ok": False,
                            "message": "这次启动没有「用户操作」标记，已忽略（防止页面自己启动变声）",
                            "voice": self.state.voice_status()})
                return
            model = str(body.get("model") or "").strip() or None
            pitch = body.get("pitch")
            rate = body.get("index_rate")
            gate = body.get("noise_gate_dbfs")
            ok, msg = self.state.set_voice_params(
                model=model,
                pitch=int(pitch) if pitch is not None else None,
                index_rate=float(rate) if rate is not None else None,
                noise_gate_dbfs=float(gate) if gate is not None else None)
            self._json({"ok": ok, "message": msg,
                        "voice": self.state.voice_status()})
            return
        if path == "/api/voice/start":
            body = body_json()
            if body.get("user") is not True:
                self._json({"ok": False,
                            "message": "这次启动没有「用户操作」标记，已忽略（防止页面自己启动变声）",
                            "voice": self.state.voice_status()})
                return
            ok, msg = self.state.start_voice()
            self._json({"ok": ok, "message": msg,
                        "voice": self.state.voice_status()})
            return
        if path == "/api/voice/voicemeeter/start":
            ok, msg = voice_control.start_voicemeeter()
            self._json({"ok": ok, "message": msg})
            return
        if path == "/api/voice/stop":
            ok, msg = self.state.stop_voice()
            self._json({"ok": ok, "message": msg, "voice": self.state.voice_status()})
            return
        # 虚拟麦克风（输出到哪条线）与拾音设备
        if path == "/api/voice/outputs":
            lines = self.state.voice_outputs()
            self._json({"outputs": lines, "current": self.state.rvc_output})
            return
        if path == "/api/voice/output/set":
            body = body_json()
            ok, msg = self.state.set_voice_output(str(body.get("device") or ""))
            self._json({"ok": ok, "message": msg, "voice": self.state.voice_status()})
            return
        if path == "/api/voice/input/set":
            body = body_json()
            ok, msg = self.state.set_voice_input(str(body.get("device") or ""))
            self._json({"ok": ok, "message": msg, "voice": self.state.voice_status()})
            return
        if path == "/api/voice/output2/set":
            # 「自己听」那一路（变声声音额外写到哪个物理播放设备）
            body = body_json()
            ok, msg = self.state.set_voice_output2(str(body.get("device") or ""))
            self._json({"ok": ok, "message": msg, "voice": self.state.voice_status()})
            return
        if path == "/api/voice/restart":
            # 重新应用变声设置（换了耳机/换了设备后点「重新应用」）
            body = body_json()
            if body.get("user") is not True:
                self._json({"ok": False,
                            "message": "这次重启没有「用户操作」标记，已忽略",
                            "voice": self.state.voice_status()})
                return
            ok, msg = self.state.start_voice()
            self._json({"ok": ok, "message": msg, "voice": self.state.voice_status()})
            return
        if path == "/api/voice/monitor/sources":
            self._json({"sources": self.state.monitor_sources(),
                        "monitor": self.state.monitor_status()})
            return
        if path == "/api/voice/monitor/start":
            body = body_json()
            ok, msg = self.state.start_monitor(str(body.get("source") or ""))
            self._json({"ok": ok, "message": msg,
                        "monitor": self.state.monitor_status()})
            return
        if path == "/api/voice/monitor/stop":
            ok, msg = self.state.stop_monitor()
            self._json({"ok": ok, "message": msg,
                        "monitor": self.state.monitor_status()})
            return
        if path == "/api/upload":
            name = ""
            if "name=" in self.path:
                from urllib.parse import unquote

                name = unquote(self.path.split("name=", 1)[1].split("&")[0])
            name = Path(name).name or "uploaded_face.jpg"
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                name += ".jpg"
            # 先确认是真能解码的图片，别把坏文件存进 assets
            try:
                import cv2
                import numpy as np

                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            except Exception as e:  # noqa: BLE001
                img = None
            if img is None:
                self._json({"ok": False, "message": "这不是能解码的图片（不是 jpg/png？）"})
                return
            (ASSETS / name).write_bytes(raw)
            # 名字不匹配 source_face* 的，登记一下，否则上传完在列表里看不见、也删不掉
            if not any((ASSETS / name).match(g) for g in SOURCE_GLOBS):
                uploads = [n for n in read_uploaded_faces() if n != name]
                uploads.append(name)
                write_uploaded_faces(uploads)
            self._json({"ok": True, "name": name, "message": "已上传 " + name})
            return
        self._send(b"not found", "text/plain", 404)


class _ExclusiveServer(ThreadingHTTPServer):
    """独占端口。

    Windows 上 http.server 默认 allow_reuse_address=True(SO_REUSEADDR) →
    第二个实例会直接抢同一个端口，连接随机落到谁手里，表现为「按钮时灵时不灵」。
    这里关掉它，端口冲突直接报错。
    """

    allow_reuse_address = False
    daemon_threads = True


def main() -> int:
    # 服务可能用 pythonw 启动（不弹控制台窗口）→ 那时 sys.stdout 是 None，
    # print() 会静默丢掉（比如看门狗的日志）。这里自己接管一份日志文件。
    # 好处：服务**完全不依附任何控制台** → 用户双击启动后把黑窗口关掉，服务照样活着。
    if os.environ.get("LIVE_FSWAP_LOG_STDOUT") or sys.stdout is None:
        try:
            LOGS.mkdir(parents=True, exist_ok=True)
            sys.stdout = open(LOGS / "webui_stdout.log", "a", buffering=1,
                              encoding="utf-8", errors="replace")
            sys.stderr = open(LOGS / "webui_stderr.log", "a", buffering=1,
                              encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    if not PY.exists():
        print(f"[webui] 找不到虚拟环境里的 python: {PY}", file=sys.stderr)
        return 2
    import socket

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", WEBUI_PORT))
    except OSError as e:
        probe.close()
        print(
            f"[webui] 端口 {WEBUI_PORT} 已被占用——上一轮的控制台还开着？"
            f"先跑 stop_webui.bat（或 scripts\\stop_webui.py）。({e})",
            file=sys.stderr,
        )
        return 2
    probe.close()

    LOGS.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    # pid 文件**原子写**：先写临时文件再替换。
    # 以前直接 write_text，别的进程正好在读的时候会读到半截内容
    # （实测读到过以 0xb3 开头的乱码 → stop 脚本解析失败 → 服务根本没被停掉）。
    try:
        tmp_pid = LOGS / "webui.pid.tmp"
        tmp_pid.write_text(str(os.getpid()), encoding="ascii")
        os.replace(tmp_pid, PID_FILE)
    except OSError:
        pass

    Handler.state = State()
    # 看门狗：进程自己死了就拉回来（推流 / 设备回路）
    threading.Thread(target=Handler.state.watchdog, daemon=True).start()
    httpd = _ExclusiveServer(("127.0.0.1", WEBUI_PORT), Handler)
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{WEBUI_PORT}/"
    print(f"[webui] 控制台已启动: {url}", flush=True)
    print(f"[webui] 预览流端口 {PIPE_PORT}（换脸启动后可用 http://127.0.0.1:{PIPE_PORT}/obs）", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("[webui] 手动停止", flush=True)
    finally:
        try:
            Handler.state.stop_pipe()
            Handler.state.stop_vcam()
            # 设备回路也要一起停 —— 漏了它会变成孤儿进程占着虚拟摄像头设备，
            # 下次再开就会报「已经在预览这个虚拟摄像头了」。
            Handler.state.stop_loopback()
        except Exception:  # noqa: BLE001
            pass
        httpd.server_close()
        if PID_FILE.exists():
            PID_FILE.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

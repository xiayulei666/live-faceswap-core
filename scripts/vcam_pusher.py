"""把换脸后的画面推进**虚拟摄像头设备**（本机实测可用：OBS Virtual Camera）。

为什么单独一个进程：
  虚拟摄像头出口要能**独立启停**（不重启换脸管线），所以它不挂在 faceswap.py 里，
  而是自己去拉 MJPEG 流（http://127.0.0.1:<port>/stream），再推给虚拟摄像头设备。

为什么需要「可写入」的虚拟摄像头：
  - 本机自带的真实摄像头是**只读**的，写不进去。
  - OBS 的「虚拟摄像头」驱动是**可写**的（本机已安装，设备名 'OBS Virtual Camera'）。
  - YY 那个虚拟摄像头当前是禁用态（见 C:\\AI\\SYSTEM_CHANGES.md）。

用法：
    python scripts\\vcam_pusher.py --stream http://127.0.0.1:13005/stream

写状态 JSON（给 WebUI 读）：
    python scripts\\vcam_pusher.py --stats outputs\\vcam_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
# 虚拟摄像头设备名的唯一真源（2026-12-16：设备改名，见 scripts\vcam_device.py）
try:
    import vcam_device as _vd
except Exception:  # noqa: BLE001  独立运行且路径异常时不至于崩
    _vd = None

BOUNDARY = b"--livefaceswapframe"


def _vcam_device_name() -> str:
    """返回**生产者**用的设备名（pyvirtualcam 原生后端只认 PRODUCER_NAME）。"""
    if _vd is None:
        return "OBS Virtual Camera"
    try:
        return _vd.PRODUCER_NAME
    except Exception:  # noqa: BLE001
        return "OBS Virtual Camera"


def _vcam_external_name() -> str:
    """返回**外部枚举**的设备名（腾讯 LiteAV / Chrome / ffmpeg 看到的那个）。"""
    if _vd is None:
        return "OBS Virtual Camera"
    try:
        return _vd.device_name()
    except Exception:  # noqa: BLE001
        return "OBS Virtual Camera"


def iter_jpeg(resp):
    """从一个已连上的 multipart 流里逐帧取出 JPEG 字节。"""
    buf = b""
    while True:
        chunk = resp.read(16384)
        if not chunk:
            break
        buf += chunk
        while True:
            idx = buf.find(BOUNDARY)
            if idx < 0:
                # 丢弃过长的头部残留，避免无限增长
                if len(buf) > 1 << 20:
                    buf = buf[-4096:]
                break
            head_end = buf.find(b"\r\n\r\n", idx)
            if head_end < 0:
                break
            header = buf[idx:head_end]
            length = None
            for line in header.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":", 1)[1].strip())
            if length is None:
                buf = buf[head_end + 4:]
                continue
            start = head_end + 4
            if len(buf) < start + length:
                break
            jpeg = buf[start:start + length]
            buf = buf[start + length:]
            yield jpeg



def open_stream(url: str, wait_sec: float, stats_path: str = "", device: str = "",
               sent: int = 0, wait_txt: str = ""):
    """连上流；连不上就**等着重连**，而不是直接报错退出。

    背景（2026-12-13 实测踩到）：虚拟摄像头推流依赖换脸管线的 MJPEG 出口，
    管线没在跑 → 13005 端口没人监听 → WinError 10061 连接被拒 → 推流进程直接死掉。
    现在改成：等管线起来（最多 --wait-stream 秒），期间保持设备打开、状态显示「等待画面」。

    ⚠ 2026-12-16：等待期间**不需要**在这里保活推帧了 ——
      推帧已经交给后台线程常驻做（见 main() 的 pusher_loop），
      所以主循环卡在 urlopen 里时设备也不会「空着」。

    sent：已经推了多少帧（真实帧）。等待期间**不能归零**——
      后台线程在推占位帧，设备一直有帧；
      归零会让 WebUI 显示「0 帧」，也会让 test_webui 的
      「推流有帧数 frames_sent > 0」这项挂掉（2026-12-16 实测踩到）。
    """
    deadline = time.perf_counter() + max(wait_sec, 0)
    while True:
        try:
            resp = urllib.request.urlopen(url, timeout=10)
            print(f"[vcam] 已连上流: {url}", flush=True)
            return resp
        except Exception as e:  # noqa: BLE001
            if time.perf_counter() >= deadline:
                msg = (
                    f"连不上画面源 {url}（{type(e).__name__}: {e}）。"
                    "换脸管线是不是没在跑？先启动换脸，或用 WebUI 的「开启虚拟摄像头」"
                    "（它会自动把管线带起来）。"
                )
                print(f"[vcam] {msg}", file=sys.stderr)
                _write_stats(stats_path, {"ok": False, "error": msg, "device": device,
                                          "frames_sent": sent})
                raise RuntimeError(msg) from e
            print(f"[vcam] 等待画面源 {url}（{type(e).__name__}），最多等 {wait_txt}s ...", flush=True)
            _write_stats(
                stats_path,
                {"ok": False, "waiting": True, "error": None, "device": device,
                 "frames_sent": sent, "stream": url},
            )
            # ⚠ 等待期间设备不能「空着」——但推帧已由后台线程常驻负责，这里不用管
            time.sleep(2.0)



def open_camera(device: str | None, width: int, height: int, fps: int, retries: int = 6):
    import pyvirtualcam

    kwargs = dict(width=width, height=height, fps=fps, print_fps=False)
    if device:
        # pyvirtualcam 支持 device="OBS Virtual Camera" 这种名字指定
        return pyvirtualcam.Camera(device=device, **kwargs)
    return pyvirtualcam.Camera(**kwargs)


def slate_frame(width: int, height: int) -> "np.ndarray":
    """占位画面：画面源还没来时推给设备的「有内容的帧」。

    为什么必须有它（2026-12-16 实测，QQ 视频黑屏的根因）：
      OBS Virtual Camera 这个 DShow 滤镜**只有在真正推了帧之后**才对客户端
      暴露输出 pin。没推帧时客户端去开这个设备，直接报
        "Could not find output pin from video capture device."
      → 客户端一帧都收不到 → QQ 视频里就是黑屏/推不出去。
      实测三态（diag_vcam_empty.py）：
        无生产者      → ffmpeg 能读（121 帧，均值 52）＝ 滤镜自己还在吐旧帧
        打开但不推帧  → **打不开**（Could not find output pin），0 帧
        正常推帧      → 121 帧，均值 131（我们的品红）
      → 所以「等着画面源」的那段时间里必须持续推占位帧，
        否则任何在这段时间打开设备的客户端（QQ）必然黑屏。

    ⚠ 2026-12-16 早修正：**占位帧只在第一张真实帧到来之前用**。
      稳态下取不到新帧时改为**重发上一张真实帧**（画面连续），
      否则 30fps 推送里 20fps 是占位帧 → 对面看到深色亮带在闪。
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # 深蓝底 + 中间一条亮带：一眼能看出「这是占位帧，不是画面源」
    img[:, :] = (90, 40, 20)          # BGR
    band_h = max(height // 12, 8)
    top = max((height - band_h) // 2, 0)
    img[top:top + band_h, :] = (200, 120, 40)
    return img


def open_camera_retry(device: str | None, width: int, height: int, fps: int, retries: int = 6):
    """打开虚拟摄像头，失败就重试几次。

    实测踩到：刚把推流进程停掉再立刻开一个新的，虚拟摄像头驱动**还没释放完**，
    第一次打开会失败（RuntimeError: ... could not be started / No camera registered）。
    这里每隔 1 秒重试，最多 retries 次。
    """
    last = None
    for i in range(max(retries, 1)):
        try:
            return open_camera(device, width, height, fps)
        except Exception as e:  # noqa: BLE001
            last = e
            if i + 1 < max(retries, 1):
                print(f"[vcam] 打开虚拟摄像头失败（{type(e).__name__}），1s 后重试 "
                      f"({i + 1}/{retries}) ...", flush=True)
                time.sleep(1.0)
    raise last


def main() -> int:
    ap = argparse.ArgumentParser(description="把 MJPEG 流推进虚拟摄像头")
    ap.add_argument("--stream", default="http://127.0.0.1:13005/stream", help="MJPEG 流地址")
    ap.add_argument("--device", default="", help="虚拟摄像头设备名（空=按 vcam_device 唯一真源；再空=自动选第一个可用的）")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stats", default="", help="状态 JSON 输出路径（给 WebUI 读）")
    ap.add_argument(
        "--wait-stream",
        type=float,
        default=0.0,
        help="画面源连不上时最多等多久（秒）。0 = 无限等（推荐，见下面的注释）",
    )
    args = ap.parse_args()

    # ⚠ 为什么默认改成「无限等」（2026-12-16，QQ 视频黑屏排查结论）：
    #   原来等不到画面源就退出（return 3）→ 看门狗 15 秒后重拉 → 设备被 close 再 open。
    #   这个「设备反复重建」的过程中，客户端（QQ）如果正好在这时打开设备，
    #   就会撞上「设备活着但没帧」的窗口 → 一帧收不到 → 对方黑屏。
    #   改成无限等 + 保活推帧：设备从开起到最后一直是「有帧」的状态，
    #   客户端任何时候来开都能拿到画面。
    #   ⚠ 代价：管线一直没起来时，看门狗不会再靠「进程死掉」来触发重拉管线，
    #     但 vcam_pusher 自己会每 2 秒重试连流，管线一上线立刻接上。
    wait_stream = args.wait_stream if args.wait_stream > 0 else 1e9
    # 打印用的等待时长（1e9 秒显示成「无限」好看点）
    wait_txt = "无限" if args.wait_stream <= 0 else f"{int(args.wait_stream)}"

    try:
        # 设备名优先用唯一真源（2026-12-16 改名后要跟着走）
        # ⚠ 生产者名 = PRODUCER_NAME（pyvirtualcam 原生后端只认这个）；
        #   外部枚举名（腾讯看到的）是另一个，两者不同但都指向同一个设备。
        dev = args.device or _vcam_device_name()
        cam = open_camera_retry(dev or None, args.width, args.height, args.fps)
    except Exception as e:  # noqa: BLE001
        msg = f"打不开虚拟摄像头: {type(e).__name__}: {e}"
        print(f"[vcam] {msg}", file=sys.stderr)
        _write_stats(args.stats, {"ok": False, "error": msg, "frames_sent": 0})
        return 2

    device_name = getattr(cam, "device", "?")
    # 外部枚举名（腾讯 LiteAV / Chrome / ffmpeg 看到的那个）—— QQ 里要选的就是它
    external_name = _vcam_external_name()
    print(f"[vcam] 已打开虚拟摄像头: {device_name}（{args.width}x{args.height}@{args.fps}）"
          f"  外部枚举名 = {external_name}", flush=True)

    # ⚠⚠ 关键（2026-12-16 修，QQ 视频黑屏的根因）：
    #   这个 DShow 滤镜**只有真正推了帧之后**才对客户端暴露输出 pin。
    #   客户端（QQ / Chrome / ffmpeg）在「设备开着但没推帧」的窗口期去打开它 →
    #     "Could not find output pin from video capture device." → 一帧都收不到 → 黑屏。
    #   实测三态（scripts/_oneshot_20261215/diag_vcam_empty.py）：
    #     无生产者       → 能读（滤镜自己在吐旧帧）
    #     打开但不推帧   → **打不开**（Could not find output pin），0 帧
    #     正常推帧       → 正常出画面
    #   所以：**一握住设备就必须持续推帧**，没有真实画面时推占位帧。
    #   实现方式 = 后台线程常驻推（下面），主循环只负责从 MJPEG 取真实帧。
    slate = slate_frame(args.width, args.height)
    # sent_total = 已经推给设备的总帧数（真实帧 + 重发帧 + 占位帧）
    #   WebUI 显示的 frames_sent 用它 → 等待画面源时也有帧数（设备确实在推占位帧），
    #   不会显示成 0（那会让 test_webui 的「推流有帧数」项挂掉，2026-12-16 实测踩到）。
    # ⚠ 2026-12-16 早修正（实测发现）：
    #   原来「取不到新帧就推占位帧」——但换脸管线只有 ~10fps，推流按 30fps 走，
    #   于是 30 帧里 10 帧是真画面、20 帧是占位帧 → 对面看到的是深色亮带在闪，
    #   等于把「黑屏」换成了「闪屏」。实测：回路抓帧看到的就是占位帧。
    #   现在改成：**重发上一张真实帧**（画面连续），占位帧只在**第一张真实帧到来之前**用。
    #   这样两个保证同时成立：
    #     · 画面源还没来 → 推占位帧 → 设备有输出 pin，客户端不会「打不开设备」
    #     · 画面源稳态   → 推真实帧 → 对面看到的是脸，不是占位帧
    state = {"frame": None, "last_real": None, "sent_total": 0,
             "real_total": 0, "held_total": 0, "slate_total": 0}
    stop_flag = threading.Event()

    def pusher_loop():
        """后台线程：持续往设备推帧。
        有新真实帧 → 推真实帧；
        没有新帧但以前有 → **重发上一张真实帧**（保持画面连续，不闪占位帧）；
        从来没有过真实帧 → 推占位帧（保证设备有输出 pin，客户端打不开设备的坑不复发）。
        """
        while not stop_flag.is_set():
            fr = state["frame"]
            try:
                if fr is not None:
                    cam.send(fr)
                    state["real_total"] += 1
                    state["last_real"] = fr
                    state["frame"] = None
                elif state["last_real"] is not None:
                    cam.send(state["last_real"])
                    state["held_total"] += 1
                else:
                    cam.send(slate)
                    state["slate_total"] += 1
                state["sent_total"] += 1
                cam.sleep_until_next_frame()
            except Exception as e:  # noqa: BLE001
                print(f"[vcam] 推帧失败: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                return

    th = threading.Thread(target=pusher_loop, daemon=True)
    th.start()
    # 先推几帧占位帧：让设备立刻进入「有输出 pin」状态
    time.sleep(1.0)
    print("[vcam] 已推占位帧（设备已对客户端可见）", flush=True)

    sent = 0
    t0 = time.perf_counter()
    last_report = t0
    # ⚠ fps 要用**滑动窗口**算，不能用「从进程启动算起的累计均值」：
    #   推流进程会先长时间等画面源（管线要加载模型，可能几十秒），
    #   那段时间把空闲摊进均值 → 显示成 5~8 fps，看起来像卡了，
    #   实际推流一直是满帧。实测踩过这个误读。
    win_start = t0
    win_count = 0
    wait = wait_stream
    try:
        while True:
            # 每次连接都重新给一整段等待时间：
            # （早先的写法把等待预算按整个进程生命周期共享，跑了几小时之后一旦断流，
            #   预算早就用光 → 直接退出。实测踩过。）
            try:
                resp = open_stream(args.stream, wait, args.stats, device_name,
                                   sent=state["sent_total"], wait_txt=wait_txt)
            except RuntimeError as e:
                _write_stats(args.stats, {"ok": False, "error": str(e), "device": device_name,
                                          "frames_sent": sent})
                return 3
            try:
                for jpeg in iter_jpeg(resp):
                    buf = np.frombuffer(jpeg, np.uint8)
                    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    if frame.shape[1] != args.width or frame.shape[0] != args.height:
                        frame = cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_LINEAR)
                    # 交给后台线程推（它会优先推真实帧）
                    state["frame"] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    sent += 1
                    win_count += 1
                    now = time.perf_counter()
                    if now - last_report >= 1.0:
                        last_report = now
                        fps = win_count / max(now - win_start, 1e-6)
                        win_count = 0
                        win_start = now
                        total = state["sent_total"]
                        print(f"[vcam] 已推 {sent} 帧（{fps:.1f} fps，"
                              f"共 {total} 帧：真实 {state['real_total']} / "
                              f"重发 {state['held_total']} / 占位 {state['slate_total']}）", flush=True)
                        _write_stats(
                            args.stats,
                            {
                                "ok": True,
                                "device": external_name,
                                "producer_device": device_name,
                                "frames_sent": total,
                                "real_frames": state["real_total"],
                                "held_frames": state["held_total"],
                                "slate_frames": state["slate_total"],
                                "fps": round(fps, 2),
                                "width": args.width,
                                "height": args.height,
                                "stream": args.stream,
                                "error": None,
                            },
                        )
            except Exception as e:  # noqa: BLE001
                # 流断了（管线重启 / 被停）→ 回到上面重连
                print(f"[vcam] 流断了（{type(e).__name__}: {e}），准备重连 ...", flush=True)
            finally:
                try:
                    resp.close()
                except Exception:  # noqa: BLE001
                    pass
            print(f"[vcam] 画面源断了，最多等 {wait_txt}s 等它回来 ...", flush=True)
            _write_stats(
                args.stats,
                {"ok": False, "waiting": True, "error": None, "device": device_name,
                 "frames_sent": state["sent_total"], "stream": args.stream},
            )
    except KeyboardInterrupt:
        print("[vcam] 手动停止", flush=True)
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        print(f"[vcam] 出错: {msg}", file=sys.stderr)
        _write_stats(args.stats, {"ok": False, "error": msg, "device": device_name, "frames_sent": sent})
        return 3
    finally:
        stop_flag.set()
        try:
            th.join(timeout=3)
        except Exception:  # noqa: BLE001
            pass
        try:
            cam.close()
        except Exception:  # noqa: BLE001
            pass

    _write_stats(args.stats, {"ok": True, "device": device_name, "frames_sent": sent, "fps": 0.0, "error": None})
    return 0


def _write_stats(path: str, data: dict) -> None:
    if not path:
        return
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

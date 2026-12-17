# 移植与运行说明（INSTALL）

本项目在 Windows 11 + NVIDIA RTX 5070 Ti (16GB) + Python 3.12 上开发验证。
下面是从零到「跑起来」的步骤。**先看你要用哪个包**：

| 包 | 内容 | 你需要自己准备 |
|---|---|---|
| `live-faceswap-core_V1.5_*.zip`（换脸核心包仓库）/ `face-swap-voice-changer_V1.5_*.zip`（变脸变声整合版仓库） | 代码 + 文档 + 源脸 + 精选产物（**不含模型**） | 模型（见 §3 与 `requirement.md`） |
| `live-faceswap-full_V1.5_*.zip` | 上面全部 **+ 全部模型**（4.0 GB，可直接跑） | 只装依赖 |

> **变声是可选联动的外部仓库**：变声本体现在是独立仓库
> [rvc-voice-changer](https://github.com/xiayulei666/rvc-voice-changer)（本地 RVC v2 服务，端口 14101，
> 带自己的 `install_env.bat` / `requirement.md`），**两个交付包都不含变声模型与变声代码**。
> 启动它的 `启动变声服务.bat` 后，本控制台第三栏自动连上（14101）；
> 没有它 → 第三栏状态显示「变声：未运行（变声服务没起来）」，**换脸部分完全不受影响**。
> 另外还需要装 **Voicemeeter**（VB-Audio）才有 B1 母线（变声的声音从那里出去）。

---

## 1. 系统要求

- Windows 10 / 11（x64）
- NVIDIA 显卡 + 驱动（≥ 驱动支持 CUDA 12.x）；显存 ≥ 8GB（推荐 16GB）
- Python 3.12（64 位）
- 一个虚拟摄像头驱动：Windows 自带的不行，需要 **OBS Virtual Camera**（装 OBS Studio 即带）
  或 Unity Capture 等；本项目用 **pyvirtualcam** 的 Windows `obs` 后端写入
- ffmpeg（可选，用于设备回路预览）：放到 `C:\AI\ffmpeg-*\bin\ffmpeg.exe`，
  或让它在 PATH 里（`vcam_loopback.py` 会自己找）

## 2. 装依赖

**一键（推荐）**：

```powershell
install_env.bat                          # 不走代理
install_env.bat http://127.0.0.1:7897    # 走代理（本机 pip 不读 Windows 系统代理）
```

它做三件事：建 venv → **装 CUDA 版 torch** → 装其余依赖 → 跑一次 `selfcheck.py`。

**手动**：

```powershell
cd <解压目录>
py -3.12 -m venv .venv

# ⚠ 先装 CUDA 版 torch（**必须 --force-reinstall**，见下面的坑 3）
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 ^
    --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-deps

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### ⚠ 三个必须注意的坑

1. **`onnxruntime-gpu` 必须锁 1.22.0**（CUDA 12.2 构建）。
   pip 装 1.32（CUDA 13 构建）在本机起不来；系统 PATH 里的 CUDA 13.2 也会抢在前面 →
   报 `Invalid handle. Cannot load symbol cudnnCreate` 甚至直接崩（0xC0000409）。
   修法见 `scripts\runtime.py`：它会**自动从当前解释器**找出
   `onnxruntime\capi`、`torch\lib`、`tensorrt_libs` 三个目录并插到 PATH 最前。
   **不需要手改任何路径**。如果 torch 装在非常规位置，用环境变量指一下即可：
   ```powershell
   $env:LFS_TORCH_LIB = "D:\AI\torch\lib"
   ```
   > 早期版本的 `runtime.py` 把路径写死成 `ROOT\.venv\...` 和本机 torch 路径，
   > 结果「解压就能跑」是假的 —— 交付包不含 venv，一跑就崩。
   > 这个 bug 是**端到端验证**（把包解压到别处真跑一遍）才抓出来的，现已修好。

2. **pip 走代理**：本机系统代理开着但 pip 不读它 → 拉不动时要显式指定：
   ```powershell
   .\.venv\Scripts\python.exe -m pip install --proxy http://127.0.0.1:7897 -r requirements.txt
   ```
   （换环境同理：`git` / `npm` / `urllib` 都不读 Windows 系统代理。）

3. **torch 必须装 CUDA 版，而且必须 `--force-reinstall`**（2026-12-13 干净环境验证时抓到）：
   - **PyPI 上的 `torch==2.11.0` 是 `+cpu` 纯 CPU 版** → `onnxruntime-gpu` 会**静默退回 CPU EP**，
     **不报任何错**，只是单帧从 17ms 变成 **457ms（≈2 FPS）**。
   - 更阴的是：先装了 CPU 版再 `pip install torch==2.11.0 --index-url .../cu128`，
     pip 会说「Requirement already satisfied」（`2.11.0+cpu` 满足 `==2.11.0`）→ **CPU 版留在原地**。
   - 正确做法：
     ```powershell
     .\.venv\Scripts\python.exe -m pip uninstall -y torch
     .\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 --force-reinstall --no-deps
     ```
   - 自检结果里看这一行就知道对不对：
     `[PASS] CUDA EP 生效 — ['CUDAExecutionProvider', 'CPUExecutionProvider']`
     （只看到 `CPUExecutionProvider` 就是装成 CPU 版了）

## 3. 模型

**全量包里模型已经放好**（`models\`），直接跳到 §4。
核心包需要自己准备，放进 `models\`。**每个文件的官方下载地址、大小、SHA-256 与放置路径见 [`requirement.md`](requirement.md)**，下面只是速查表：

| 文件 | 用途 | 来源 |
|---|---|---|
| `ff_inswapper_128.onnx` | 换脸（默认模型） | 非商用研究授权，见 docs/开发记录.md §6 |
| `buffalo_l.zip` / `w600k_r50.onnx` | ArcFace 识别与对齐 | 非商用研究授权 |
| `face_detection_yunet_2023mar.onnx` | 人脸检测 | Apache-2.0 |
| `gfpgan_1.4.onnx` | 人脸增强 | Apache-2.0 |
| `bisenet_resnet_34.onnx` | 人脸解析（region mask） | MIT |
| `hyperswap_1a_256.onnx` | 换脸型实验模型 | 见模型卡 |

`models\` 里还有几个 inswapper 的**同哈希变体**（`inswapper_128.onnx`、`inswapper_128_alt.onnx`、
`inswapper_img_hacksider.onnx`、`inswapper_img_tbl.onnx`）—— 它们是同一外部化 ArcFace 模型的
不同镜像，**不是官方版**，别以为换源就是换模型。

## 4. 自检与运行

```powershell
# ① 自检（环境、模型、GPU、虚拟摄像头）
.\.venv\Scripts\python.exe scripts\selfcheck.py

# ② 跑起来（双击也行：start_webui.bat）
.\.venv\Scripts\python.exe scripts\webui.py
# 浏览器打开 http://127.0.0.1:13008/
```

双击链路：
- `start_webui.bat` → 用 `pythonw.exe` 启动服务 + 自动开浏览器（关掉黑窗口服务照样活着）
- `stop_webui.bat` → 停服务 + 三个子进程 + 释放摄像头

命令行直接跑管线（对照实验用）：
```powershell
.\.venv\Scripts\python.exe scripts\faceswap.py --source assets\source_face_front.jpg `
  --input camera:0 --mode preview --seconds 0 --width 1280 --height 720 --backend msmf `
  --mjpeg-port 13005 --live-stats outputs\live_stats.json --swap-toggle outputs\swap_on.flag `
  --flip-toggle outputs\flip.flag --no-preview --metrics outputs\live_webui_metrics.json `
  --enhance --enhance-trt
```

## 5. 接到 OBS / 微信

1. WebUI 卡③ → 「开启虚拟摄像头」（会连换脸管线一起带起来）。
2. OBS 里加「视频采集设备」→ 选 **OBS Virtual Camera**；
   或用「浏览器源」填 `http://127.0.0.1:13005/stream`。
3. 卡片④的「翻转」按钮：
   - **只翻我看的预览** → 只有你自己看的是镜像，别人看到的还是原样；
   - **连输出一起翻** → 整路画面镜像，别人看到的也是镜像（照镜子效果）。

## 6. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `Invalid handle. Cannot load symbol cudnnCreate` | CUDA DLL 顺序 / 版本不对 → 见 §2 坑 1 |
| 虚拟摄像头开启失败 `WinError 10061` | 推流连不上管线 → 现在会自动带起管线并等待重连 |
| 页面提示「虚拟摄像头预览没开」但明明开了 | 看是「推流」还是「回路」没开；现在推流会自动带起回路，进程死了看门狗会拉回 |
| 帧率只有 6~7 | 页面 FPS 是 30 帧滚动平均；看「累计帧数 ÷ 时间」。另外确认没人在旁边跑 GPU 任务 |
| 摄像头被占用 / native 崩 0xC0000102 | 同一个摄像头被两个管线同时用 → 先 `stop_webui.bat` 再起 |
| 第三栏状态显示「变声：未运行（变声服务没起来）」或音色下拉框是空的 | 没装或没启动变声服务 → 安装 [rvc-voice-changer](https://github.com/xiayulei666/rvc-voice-changer) 并运行它的 `启动变声服务.bat`（14101）；见本页开头的说明 |
| 变声启动了但对方听到的是原声 | 直播软件里的**麦克风**没选成 `Voicemeeter Out B1`（虚拟摄像头不带声音，这一步必须手动选） |
| 变声启动失败：提示 Voicemeeter 没在跑 | 没有 B1 母线 → 点页面上的「启动 Voicemeeter」或手动开 Voicemeeter |

更细的坑位与验证方法见 `docs/开发记录.md`（§3.2 踩坑表、§5 验证方法）。

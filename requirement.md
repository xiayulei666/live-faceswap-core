# 模型清单与安装（requirement.md）

核心包（core）**不含模型权重**。本页列出缺哪些模型、每个从哪下载、放到哪里、怎么校验。
全量包（full）已经内置 `models\`，可跳过本页。

> Python 依赖在 [`requirements.txt`](requirements.txt)（pip 装）；本页只管**模型权重**。
> 所有模型都不在仓库里（仓库经 `.gitignore` 排除了 `models/`）。

---

## 一、必须装的 3 个（缺一个就跑不起来）

| 放到这个路径 | 用途 | 大小（字节） | 来源 | 授权 |
|---|---|---:|---|---|
| `models\ff_inswapper_128.onnx` | 换脸主模型（默认 `--swap-model inswapper`） | 555,303,150 | FaceFusion `models-3.0.0/inswapper_128.onnx`（**注意：不是 InsightFace 发布的同名文件**，见下方 ⚠） | 非商用研究 |
| `models\face_detection_yunet_2023mar.onnx` | 人脸检测（OpenCV YuNet） | 232,589 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Apache-2.0 |
| `models\buffalo_l\w600k_r50.onnx` | ArcFace 身份向量（`buffalo_l.zip` 解压后取这一个文件） | 174,383,860 | [InsightFace buffalo_l](https://github.com/deepinsight/insightface/releases/tag/v0.7) | 非商用研究 |

> ⚠ **`ff_inswapper_128.onnx` 的坑**：它必须来自 **FaceFusion 的 `models-3.0.0/inswapper_128.onnx`** 并**改名为 `ff_inswapper_128.onnx`**。
> InsightFace 官方发布的 `inswapper_128.onnx`（554,253,681 字节）是**另一份权重**，输入契约和它对不上
>（见 [`docs/开发记录.md`](docs/开发记录.md) §4「输入契约」），**不能直接拿来当默认模型**；
> 它只给对照脚本用（见 §三，可选）。
> 两份文件**大小不同、SHA-256 不同**，下完按 §四 核对就能分清。

## 二、推荐装的 2 个（画质更好；缺了不报错但会降级）

| 放到这个路径 | 用途 | 大小（字节） | 来源 | 授权 |
|---|---|---:|---|---|
| `models\gfpgan_1.4.onnx` | 人脸增强（`--enhance` / 页面「画质增强」）；不装就别开增强 | 340,299,087 | FaceFusion `models-3.0.0/gfpgan_1.4.onnx` | Apache-2.0 |
| `models\bisenet_resnet_34.onnx` | 人脸解析（region mask：只换皮肤/五官，消掉矩形接缝）。**没有它会自动退回 box mask**（日志有提示），画质略差 | 93,632,546 | FaceFusion `models-3.0.0/bisenet_resnet_34.onnx` | MIT |

> FaceFusion 同目录下的 `bisenet_resnet_34.hash` 是它的校验文件，本项目**不用**，可不下载。

## 三、可选：整脸重绘换脸（hyperswap）

| 放到这个路径 | 用途 | 大小（字节） | 来源 | 授权 |
|---|---|---:|---|---|
| `models\hyperswap_1a_256.onnx` | 换脸型实验模型（`--swap-model hyperswap` / `try_hyperswap.py`）：整张脸重绘，会连脸型一起换；默认仍是 inswapper | 402,742,682 | FaceFusion `models-3.3.0/hyperswap_1a_256.onnx` | ResearchRAIL 非商用研究 |

## 四、下载与放置

### 方式 A：一条条下（PowerShell，`curl.exe` 是 Windows 10/11 自带）

```powershell
cd <解压目录>
New-Item -ItemType Directory -Force models, models\buffalo_l | Out-Null

# ① 换脸主模型（555 MB）—— 下完改名 ff_inswapper_128.onnx
curl.exe -L --retry 5 -o models\ff_inswapper_128.onnx https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128.onnx

# ② 人脸检测（0.2 MB）
curl.exe -L -o models\face_detection_yunet_2023mar.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

# ③ ArcFace：下 buffalo_l.zip（275 MB）后解出 w600k_r50.onnx 到 models\buffalo_l\
curl.exe -L --retry 5 -o models\buffalo_l.zip https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
Expand-Archive -Path models\buffalo_l.zip -DestinationPath models\buffalo_l -Force

# ④ 推荐：GFPGAN 增强（325 MB）
curl.exe -L --retry 5 -o models\gfpgan_1.4.onnx https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx

# ⑤ 推荐：人脸解析 region mask（89 MB）
curl.exe -L --retry 5 -o models\bisenet_resnet_34.onnx https://huggingface.co/facefusion/models-3.0.0/resolve/main/bisenet_resnet_34.onnx

# ⑥ 可选：hyperswap 整脸重绘（384 MB）
curl.exe -L --retry 5 -o models\hyperswap_1a_256.onnx https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx
```

- **国内直连慢**：把 `huggingface.co` 换成 `hf-mirror.com`（路径不变）。
- **断点续传**：在 `curl.exe` 后加 `-C -` 重跑同一条命令。
- **FaceFusion 的另一个官方源**（GitHub Release，和上面 HuggingFace 的文件一致）：
  - `https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/<文件名>`
  - `https://github.com/facefusion/facefusion-assets/releases/download/models-3.3.0/hyperswap_1a_256.onnx`
- **需要代理时**：`curl.exe` 不读 Windows 系统代理，加 `-x http://127.0.0.1:7897`（换成你自己的代理端口）。

> `models\buffalo_l.zip` 解压完可以删掉（包里其它 4 个 .onnx 本项目不用，只留 `w600k_r50.onnx` 也可以）。

### 可选对照权重（一般不用下）

| 文件 | 是什么 | 来源 |
|---|---|---|
| `models\inswapper_128.onnx`（以及同哈希的 `inswapper_128_alt.onnx` / `inswapper_img_hacksider.onnx` / `inswapper_img_tbl.onnx`，四者 md5 相同） | **InsightFace 官方** `inswapper_128.onnx`，只给 `scripts\probe_inswapper.py`、`sweep_identity.py`、`variant_test.py` 等对照脚本用；默认管线不用它 | `https://github.com/deepinsight/insightface/releases/download/v0.7/inswapper_128.onnx`（或 HuggingFace `ezioruan/inswapper_128.onnx`） |

## 五、校验

### 1）比对 SHA-256（PowerShell）

```powershell
Get-FileHash -Algorithm SHA256 `
  models\ff_inswapper_128.onnx, `
  models\face_detection_yunet_2023mar.onnx, `
  models\buffalo_l\w600k_r50.onnx, `
  models\gfpgan_1.4.onnx, `
  models\bisenet_resnet_34.onnx, `
  models\hyperswap_1a_256.onnx | Format-Table -AutoSize
```

期望值（官方发布文件实测）：

| 文件 | 大小（字节） | SHA-256 |
|---|---:|---|
| `ff_inswapper_128.onnx` | 555,303,150 | `a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7` |
| `face_detection_yunet_2023mar.onnx` | 232,589 | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `buffalo_l\w600k_r50.onnx` | 174,383,860 | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |
| `gfpgan_1.4.onnx` | 340,299,087 | `accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385` |
| `bisenet_resnet_34.onnx` | 93,632,546 | `4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96` |
| `hyperswap_1a_256.onnx` | 402,742,682 | `c0e98a8a03a238f461ed3d2570e426b49f46745ee400854a60dceeb70c246add` |
| （对照）InsightFace 的 `inswapper_128.onnx` | 554,253,681 | `e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af` |
| （`buffalo_l.zip` 本身） | 288,621,354 | `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` |

### 2）跑自检

```powershell
.\.venv\Scripts\python.exe scripts\selfcheck.py
```

全部通过时关键几行长这样（`scripts\selfcheck.py` 检查 YuNet / ArcFace / inswapper 三个模型 + CUDA EP + 身份迁移）：

```
[PASS] YuNet 检测模型 — face_detection_yunet_2023mar.onnx 0.22 MB
[PASS] ArcFace 识别模型 — w600k_r50.onnx 166.31 MB
[PASS] inswapper 换脸模型 — ff_inswapper_128.onnx 529.58 MB
[PASS] CUDA EP 生效 — ['CUDAExecutionProvider', 'CPUExecutionProvider']
[PASS] 身份迁移成立 — cos(换脸后, 源身份)=0.8x vs cos(换脸后, 原目标)=0.1x
```

## 六、常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `selfcheck.py` 报 `ArcFace 识别模型 FAIL` 或大小 0 | `buffalo_l.zip` 解压后文件跑到了 `models\` 根目录 → 移进 `models\buffalo_l\`（`MODEL_ARCFACE = models\buffalo_l\w600k_r50.onnx`） |
| `selfcheck.py` 报 `CUDA EP 生效 FAIL`（只有 `CPUExecutionProvider`） | 不是模型问题，是 torch 装成了 CPU 版 → 见 [`INSTALL.md`](INSTALL.md) §2 坑 3 |
| 把 InsightFace 的 `inswapper_128.onnx` 改名成了 `ff_inswapper_128.onnx` | SHA-256 对不上（`e4a3…` ≠ `a290…`），契约也不同 → 按 §一 重新下载 FaceFusion 那份 |
| 页面开「画质增强」后报错 / 起不来 | 没放 `models\gfpgan_1.4.onnx` → 关掉增强，或按 §二 补上 |
| 日志出现「找不到人脸解析模型，退回 box mask」 | 没放 `models\bisenet_resnet_34.onnx` → 补上即可；不补也能跑，只是接缝略明显 |
| `--swap-model hyperswap` 报 `找不到 hyperswap 模型` | 没放 `models\hyperswap_1a_256.onnx` → 按 §三 补上，或改回默认 `inswapper` |

---

## 授权提醒（必读）

- `ff_inswapper_128.onnx`、`buffalo_l`（`w600k_r50.onnx`）、`hyperswap_1a_256.onnx` 为 **InsightFace / FaceFusion 的「仅非商用研究」授权**；
  本项目当前为本地 POC / 内测，**商用直播带货不能直接使用这套权重**，需另获授权或换用可商用模型。
- `face_detection_yunet_2023mar.onnx`（Apache-2.0）、`gfpgan_1.4.onnx`（Apache-2.0）、`bisenet_resnet_34.onnx`（MIT）可商用。
- 模型权重版权归各自发布者，本仓库不包含、也不再分发它们；下载即表示你接受其原始授权。

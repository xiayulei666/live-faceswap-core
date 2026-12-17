#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""变声链路的遥控器（live-faceswap V1.1 新增）。

变声本体**不在本项目里**，它是另一个项目：

    C:\\AI\\ai-avatar-live\\
    ├─ .venv-rvc\\Scripts\\python.exe   变声专用环境（torch 2.7.1+cu128 + librosa/sounddevice）
    ├─ scripts\\seedvc_live.py          Seed-VC 实时链路（参考音频，零样本，随时可换）
    ├─ scripts\\rvc_live.py             RVC 实时链路（训练好的模型，保真度高）
    └─ voices\\voices.json              音色注册表（default + 每个音色的 backend/参考文件）

为什么是「遥控」而不是把代码搬过来（这是 V1.1 的集成形态 A）：
  两个项目的 torch 版本不一样（这边 2.11+cu128，那边 2.7.1+cu128），
  硬合到一个 venv 会炸（Seed-VC 还要 librosa/sounddevice/soundfile/torchaudio）。
  正解是**进程隔离**：本模块只干四件轻活 ——
    ① 读音色注册表            ② 拼子进程命令
    ③ 拉起 / 停掉子进程      ④ 从日志里解析 RTF、丢音次数
  真正的推理全在子进程里，GPU 也由子进程自己占。

音频走向（变声项目自己定的，本项目不改）：
    麦克风 → Seed-VC / RVC → Voicemeeter Input → **Voicemeeter Out B1**
  B1 母线就是聊天软件/OBS 里要选的「麦克风」。虚拟摄像头不带声音，
  所以这一步必须在直播软件里手动选，代码替不了。

对外接口（给 webui.py 用）：
    p = VoiceProject()
    p.available()            -> (ok: bool, msg: str)
    p.list_voices()          -> [{name, backend, label, exists}]
    p.build_cmd(name)        -> (cmd: list[str], err: str)
    parse_status(lines)      -> {rtf, blocks, overruns, elapsed}
    other_voice_pids()       -> [pid, ...]   别人手起的变声进程
    voicemeeter_running()    -> bool
    start_voicemeeter()      -> (ok: bool, msg: str)

环境变量 LFS_VOICE_PROJECT 可以改变声项目的位置（默认 C:\\AI\\ai-avatar-live）。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

DEFAULT_PROJECT = r"C:\AI\ai-avatar-live"
CHAT_DEVICE = "Voicemeeter Out B1"        # 聊天软件里要选的麦克风
DEFAULT_OUTPUT = "Voicemeeter Input"       # 变声默认输出到哪条虚拟声卡线
VOICEMEETER_EXE = r"C:\Program Files (x86)\VB\Voicemeeter\voicemeeter_x64.exe"
FFMPEG = r"C:\AI\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"

# 起子进程时的「不要窗口」标志（Windows）。
# ⚠ 2026-12-14 踩到并修掉：powershell / tasklist / ffmpeg / 另一个 venv 的 python
#   都是**控制台程序**，不加这个标志，每次调用都会在桌面弹一个终端窗口
#   （Windows 11 默认终端是 Windows Terminal，窗口一闪而过也照样刺眼）。
#   页面每秒刷状态 → 每 3~5 秒弹一次 → paul 反馈「电脑一直在弹命令框」。
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 本项目的回收站（声音样本删除后挪到这里，可撤销）
TRASH_DIR = Path(r"C:\AI\live-faceswap\.trash")

# ── 变声档位（2026-12-14 实测出来的，不是拍脑袋）────────────────────────────
# 数据来源：scripts\ab_profiles.py → outputs\voice_ab\result_profiles.json
#（固定随机种子 --seed 1234，每组 12 秒真人语音，旁路跑，不占麦克风；
#  不固定种子的话 SeedVC 的 diffusion 采样带随机性，同参数两次跑的结果能差十几个点，
#  之前那版 A/B 表就是这么废掉的）
#
#   组   block steps fp16   内容对齐  原话保持度  高频占比%  RTF(空闲)
#   P0    0.18   6    否      70ms     0.8048     20.13    0.427
#   P1    0.18   6    是      70ms     0.8005     20.24    0.475
#   P2    0.10   4    是      70ms     0.8322     17.92    0.684
#   P3    0.10   6    是      70ms     0.8298     16.62    0.851
#   P4    0.12   6    是      80ms     0.8100     20.03    0.696
#   P5    0.12   6    否      80ms     0.8085     19.96    0.691
#   P6    0.10   4    否      70ms     0.8289     17.40    0.580
#   （输入本身的高频占比 19.33%）
#
# 结论（2026-12-14 全部按固定种子重测过，旧结论作废）：
#   1. **fp16 没有任何收益，反而更慢**（block0.18: 0.427 vs 0.475；
#      block0.10: 0.580 vs 0.684）。这张卡（RTX 5070 Ti）走 fp32+TF32 本来就快，
#      fp16 还要付 autocast 的转换开销 → 三档一律**不开 fp16**。
#   2. **block 越小，"还听得清在说什么"越好**（保持度 0.83 @0.10 → 0.80 @0.18）。
#      小块的时间分辨率更细，块的接缝更少。
#   3. 但 **block 越小，音色细节越少**（高频 17.4% @0.10 → 20.1% @0.18，
#      输入是 19.33%）→ 小 block 听着略"闷"。
#   4. **block 越小，RTF 越高**（0.43 @0.18 → 0.85 @0.10）：小块每秒要算更多块，
#      每块都有固定开销（2.5 秒上下文窗的 DiT）。
#      → 低延迟档在换脸同时跑时 GPU 裕度最小，最容易积压。
#   5. **内容对齐延迟（听感上声音落后多少）约 70~80ms，与 block 无关**；
#      真正随 block 变的是**实时链路的排队延迟**（要攒够一块才能算），
#      实测（变声+换脸+增强同时跑）：链路总延迟 ~97ms，峰值 149ms，丢块 0。
VOICE_PROFILES = {
    "fast": {
        "label": "低延迟（排队最短，听得最清，但音色略闷）",
        "steps": 4, "cfg": 0.3, "block": 0.10, "fp16": False,
        "note": "排队约 100ms；原话保持度最高（0.829）；但高频只剩 17.4%（输入 19.3%）听着偏闷，"
                "RTF 0.58 —— 换脸同时跑时 GPU 裕度最小",
    },
    "balanced": {
        "label": "均衡（默认）",
        "steps": 6, "cfg": 0.3, "block": 0.12, "fp16": False,
        "note": "排队约 120ms；保持度 0.809，高频 19.96%（最接近输入的 19.33%），RTF 0.69",
    },
    "clear": {
        "label": "清晰（音色细节最多，也最不容易积压）",
        "steps": 6, "cfg": 0.3, "block": 0.18, "fp16": False,
        "note": "排队约 180ms；高频 20.13% 最多，且 RTF 0.43 最低（换脸同时跑也稳），"
                "代价是保持度略降到 0.805",
    },
}
DEFAULT_PROFILE = "balanced"

# 旧常量（保留：别的地方还引用）—— 现在由档位决定
SEEDVC_STEPS = 6
SEEDVC_CFG = 0.3
SEEDVC_BLOCK = 0.12
RVC_BLOCK = 0.13

_vm_cache: dict = {"at": 0.0, "value": False}


def _script_supports_flag(script: Path, flag: str) -> bool:
    """这个脚本认不认这个命令行参数。

    为什么需要：拼命令时如果脚本**不支持**该参数，argparse 会直接报错退出
    → 链路根本起不来（表现是「变声起不来」，很难查）。
    所以只给确定支持的脚本加新参数。
    """
    try:
        src = Path(script).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return flag in src



# --------------------------------------------------------------------------- #
# 项目
# --------------------------------------------------------------------------- #
class VoiceProject:
    """变声项目的一层薄封装（只读注册表 + 拼命令，不跑模型）。"""

    def __init__(self, project: str | Path | None = None):
        raw = project or os.environ.get("LFS_VOICE_PROJECT") or DEFAULT_PROJECT
        self.project = Path(raw)

    # -- 路径 ------------------------------------------------------------- #
    @property
    def scripts(self) -> Path:
        return self.project / "scripts"

    @property
    def registry(self) -> Path:
        return self.project / "voices" / "voices.json"

    @property
    def python(self) -> Path:
        return self.project / ".venv-rvc" / "Scripts" / "python.exe"

    # -- 状态 ------------------------------------------------------------- #
    def available(self) -> tuple[bool, str]:
        """变声项目能不能用。返回 (是否可用, 人话说明)。"""
        if not self.project.is_dir():
            return False, (f"找不到变声项目目录：{self.project}\n"
                           "        变声功能需要另一个项目（默认 C:\\AI\\ai-avatar-live），"
                           "可以用环境变量 LFS_VOICE_PROJECT 改位置。")
        if not self.python.exists():
            return False, (f"找不到变声专用 Python：{self.python}\n"
                           "        那个项目还没建 .venv-rvc 环境。")
        if not self.registry.exists():
            return False, f"找不到音色注册表：{self.registry}"
        return True, f"变声项目就绪：{self.project}"

    def _load(self) -> dict:
        try:
            return json.loads(self.registry.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def default_voice(self) -> str:
        return str(self._load().get("default") or "")

    def list_voices(self) -> list[dict]:
        """注册表里的所有音色 + 每个音色的文件是否真的存在。"""
        data = self._load()
        out = []
        for name, spec in (data.get("voices") or {}).items():
            spec = spec or {}
            backend = str(spec.get("backend") or "seedvc")
            rel = str(spec.get("reference") or spec.get("model") or "")
            path = self.project / rel if rel else None
            out.append({
                "name": name,
                "backend": backend,
                "label": str(spec.get("label") or name),
                # dsp 音色没有文件（它是一段处理链，不是一段参考音频）
                "exists": True if backend == "dsp" else bool(path and path.exists()),
                "path": rel,
                "extra": spec.get("extra") or {},
            })
        return out

    def voice(self, name: str) -> dict | None:
        for v in self.list_voices():
            if v["name"] == name:
                return v
        return None

    # -- 注册表写入（加样本 / 删样本）------------------------------------ #
    def write_registry(self, data: dict) -> tuple[bool, str]:
        """原子写回 voices.json，并留一份备份。

        ⚠ 这个文件属于**另一个项目**（变声项目）。改动前先备份，
        写坏了那边就恢复不了音色表了。
        """
        try:
            if self.registry.exists():
                bak = self.registry.with_suffix(".json.bak")
                bak.write_bytes(self.registry.read_bytes())
            tmp = self.registry.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            os.replace(tmp, self.registry)
            return True, ""
        except OSError as e:
            return False, f"写音色注册表失败: {e}"

    def add_sample(self, name: str, raw: bytes, filename: str = "") -> tuple[bool, str]:
        """添加一个声音样本（参考音频）→ 变成一个 Seed-VC 音色。

        流程：任意音频（wav/mp3/m4a/webm）→ ffmpeg 转 **44.1kHz 单声道 wav**
        → 存进变声项目的 `voices\\references\\` → 往注册表加一条（backend=seedvc）。
        """
        name = (name or "").strip()
        if not name:
            base = os.path.splitext(os.path.basename(filename or "sample"))[0]
            name = base or "sample"
        # 名字要能当文件名
        safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_（）()一二三四五六七八九十 ")
        safe = safe.strip() or "sample"
        dest = self.project / "voices" / "references" / f"{safe}.wav"
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            return False, f"建目录失败: {e}"
        ok, err = _to_wav_44k_mono(raw, dest)
        if not ok:
            return False, err
        data = self._load()
        voices = dict(data.get("voices") or {})
        voices[safe] = {
            "backend": "seedvc",
            "label": f"{name}（上传的参考音频）",
            "reference": f"voices/references/{safe}.wav",
        }
        data["voices"] = voices
        ok, err = self.write_registry(data)
        if not ok:
            return False, err
        return True, f"已添加声音样本：{safe}（转成 44.1kHz 单声道 wav，可在上面的下拉里选它）"

    def delete_sample(self, name: str) -> tuple[bool, str]:
        """删除一个声音样本。**可恢复**：文件挪进本项目的回收站，注册表条目存成 sidecar。"""
        data = self._load()
        voices = dict(data.get("voices") or {})
        spec = voices.get(name)
        if not spec:
            return False, f"没有这个音色：{name}"
        rel = str(spec.get("reference") or spec.get("model") or "")
        src = self.project / rel if rel else None
        trash_dir = TRASH_DIR / "voice_samples"
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tid = f"{name}_{stamp}"
        trash_dir.mkdir(parents=True, exist_ok=True)
        moved = ""
        if src is not None and src.exists():
            dst = trash_dir / f"{tid}{src.suffix}"
            try:
                shutil.move(str(src), str(dst))
                moved = dst.name
            except OSError as e:
                return False, f"移动文件失败: {e}"
        record = {"id": tid, "name": name, "spec": spec, "file": moved,
                  "default": data.get("default") or ""}
        try:
            (trash_dir / f"{tid}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as e:
            return False, f"写回收站记录失败: {e}"
        del voices[name]
        data["voices"] = voices
        if data.get("default") == name:
            data["default"] = next(iter(voices), "")
        ok, err = self.write_registry(data)
        if not ok:
            return False, err
        return True, tid

    def undo_sample(self, tid: str) -> tuple[bool, str]:
        """撤销删除：把样本文件和注册表条目放回去。"""
        if not tid or "/" in tid or "\\" in tid or ".." in tid:
            return False, "回收站记录不合法"
        rec_path = TRASH_DIR / "voice_samples" / f"{tid}.json"
        if not rec_path.exists():
            return False, "撤销失败：找不到那条记录"
        try:
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False, "撤销失败：回收站记录读不出来"
        name = rec.get("name") or ""
        spec = rec.get("spec") or {}
        rel = str(spec.get("reference") or spec.get("model") or "")
        if rec.get("file") and rel:
            src = TRASH_DIR / "voice_samples" / rec["file"]
            dst = self.project / rel
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            except OSError as e:
                return False, f"放回文件失败: {e}"
        data = self._load()
        voices = dict(data.get("voices") or {})
        voices[name] = spec
        data["voices"] = voices
        if rec.get("default"):
            data["default"] = rec["default"]
        ok, err = self.write_registry(data)
        if not ok:
            return False, err
        return True, name

    # -- 命令 ------------------------------------------------------------- #
    def build_cmd(self, name: str, output: str = "",
                  input_device: str = "",
                  profile: str = "") -> tuple[list[str], str]:
        """拼出启动某个音色的子进程命令。返回 (cmd, err)；err 非空表示不能起。

        `output` = 变声输出到哪条虚拟声卡线（默认 Voicemeeter Input）。
        换了它 = 换虚拟麦克风 → 链路要重启才生效。
        """
        spec = self.voice(name)
        if not spec:
            return [], f"音色不存在：{name}"
        if not spec["exists"]:
            return [], f"音色 {name} 的文件不在：{spec['path']}"

        out = output or DEFAULT_OUTPUT
        py = str(self.python)
        # 拾音设备：**跟随系统默认**（Windows 里当前默认的录音设备）。
        # 不写死具体设备 —— paul 有好几个麦克风且经常切换（2026-12-14 明确要求）。
        # input_device 为空 = 跟随系统；指定了就是手动指定（页面上的下拉）。
        if input_device:
            inp = str(input_device)
        else:
            inp = "auto"
            try:
                d = default_input_device(project=self)
                if d and d.get("name"):
                    inp = d["name"]
            except Exception:  # noqa: BLE001
                pass
        if spec["backend"] == "rvc":
            script = self.scripts / "rvc_live.py"
            cmd = [py, "-u", str(script),
                   "--model", str(self.project / spec["path"]),
                   "--input", inp,
                   "--output", out,
                   "--block-time", str(RVC_BLOCK)]
        elif spec["backend"] == "dsp":
            # 直接处理声音（不经模型）：变调 / 波形整形。
            # 纯 CPU、延时低、不吃 GPU —— 换脸同时跑的时候最稳。
            # ⚠ 这条分支是「音色下拉里的 dsp 预设」用的；
            #   界面上的音高/共振峰/质感三档走的是 build_dsp_cmd()。
            script = self.scripts / "dsp_live.py"
            ex = spec.get("extra") or {}
            cmd = [py, "-u", str(script),
                   "--input", inp,
                   "--output", out,
                   "--semitones", str(ex.get("semitones", 0.0)),
                   "--formant", str(ex.get("formant", 1.0)),
                   "--formant-mode", str(ex.get("formant_mode", "follow")),
                   "--tone", str(ex.get("tone", "none")),
                   "--tone-amount", str(ex.get("tone_amount", 0.6))]
        else:
            prof = VOICE_PROFILES.get(profile or DEFAULT_PROFILE,
                                      VOICE_PROFILES[DEFAULT_PROFILE])
            script = self.scripts / "seedvc_live.py"
            cmd = [py, "-u", str(script),
                   "--voice", name,
                   "--registry", str(self.registry),
                   "--input", inp,
                   "--output", out,
                   "--block-time", str(prof["block"]),
                   "--steps", str(prof["steps"]),
                   "--cfg", str(prof["cfg"])]
            if prof.get("fp16"):
                cmd.append("--fp16")
        if not script.exists():
            return [], f"变声脚本不存在：{script}"
        return cmd, ""


    def build_dsp_cmd(self, params: dict, output: str = "",
                      input_device: str = "") -> tuple[list[str], str]:
        """拼出「**直接处理声音**」（不经模型）链路的启动命令。

        和模型链路唯一的区别：跑的是 dsp_live.py，参数是
            target_f0：目标基频（Hz，绝对值）—— 0 表示不用 Hz 模式
            ref_f0  ：参考基频（Hz，你的音高）→ 变调比例 = 目标 / 参考
            semitones：音高偏移（半音，正=变高）—— 旧的半音模式，
                        只在 target_f0 <= 0 时用（向后兼容）
            formant ：共振峰策略 follow（跟着变）/ keep（保持原样）/ lower（压低，更粗）
            tone    ：质感 none / robot / telephone / radio

        为什么单独一个方法（而不是往音色表里塞几条 dsp 预设）：
        预设只能覆盖固定的几组参数，而页面上音高是**连续可拖**的，
        每次改参数都要改注册表 → 不现实。直接按当前界面参数拼命令。

        Hz 模式（2026-12-15 加）：变调器内部是「按比例变调（×alpha）」，
        而页面给的是绝对基频（180 Hz）→ 必须把绝对值换算成比例：
            alpha = target_f0 / ref_f0
        半音等效值也一并传过去（--semitones），这样：
          · 新版 dsp_live 走 Hz 模式（target_f0 > 0）
          · 万一跑的是旧版 dsp_live（不认 --target-f0），也不会参数错乱
            —— 但旧版不认这个参数会直接 argparse 报错，所以下面的
            「有没有这个参数」检查不能省。
        """
        out = output or DEFAULT_OUTPUT
        py = str(self.python)
        inp = str(input_device) if input_device else "auto"
        if not input_device:
            try:
                d = default_input_device(project=self)
                if d and d.get("name"):
                    inp = d["name"]
            except Exception:  # noqa: BLE001
                pass
        script = self.scripts / "dsp_live.py"
        if not script.exists():
            return [], f"变声脚本不存在：{script}"
        try:
            semis = float(params.get("semitones", 0.0))
        except (TypeError, ValueError):
            semis = 0.0
        semis = max(-12.0, min(24.0, semis))
        try:
            target_f0 = float(params.get("target_f0", 0.0) or 0.0)
        except (TypeError, ValueError):
            target_f0 = 0.0
        try:
            ref_f0 = float(params.get("ref_f0", 120.0) or 120.0)
        except (TypeError, ValueError):
            ref_f0 = 120.0
        # 目标基频范围和界面滑块一致（80~400 Hz）；0 = 不启用 Hz 模式
        if target_f0 > 0:
            target_f0 = max(80.0, min(400.0, target_f0))
        else:
            target_f0 = 0.0
        ref_f0 = max(20.0, min(400.0, ref_f0))
        formant = str(params.get("formant") or "follow")
        if formant not in ("follow", "keep", "lower"):
            formant = "follow"
        tone = str(params.get("tone") or "none")
        if tone not in ("none", "robot", "telephone", "radio"):
            tone = "none"
        cmd = [py, "-u", str(script),
               "--input", inp,
               "--output", out,
               "--semitones", str(semis),
               "--formant-mode", formant,
               "--tone", tone]
        # 只有脚本真的支持 Hz 参数时才加（旧脚本加了会 argparse 报错 → 链起不来）
        if target_f0 > 0 and _script_supports_flag(script, "--target-f0"):
            cmd += ["--target-f0", f"{target_f0:.1f}",
                    "--ref-f0", f"{ref_f0:.1f}"]
        return cmd, ""


# --------------------------------------------------------------------------- #
# 日志解析
# --------------------------------------------------------------------------- #
_RE_LIVE = re.compile(r"\[live\]\s+(?P<el>[\d.]+)s\s+blocks=(?P<blocks>\d+)")
_RE_RTF = re.compile(r"RTF\s+(?P<rtf>[\d.]+)")
_RE_OVER = re.compile(r"overruns=(?P<over>\d+)")
# 2026-12-14 补丁新增：链路实测延迟 + 输入/输出丢块数
_RE_DELAY = re.compile(r"delay=(?P<d>[\d.]+)ms\(max (?P<dm>[\d.]+)\)")
_RE_DROPS = re.compile(r"drops=(?P<di>\d+)/(?P<do>\d+)")
# 音频仪表（2026-12-14 加）：raw=输入电平 in=整备后电平 thr=判定门限
# voiced=Y/N 有没有人声 mute=Y/N 有没有被强制静音 out=输出电平
_RE_METER = re.compile(
    r"raw=(?P<raw>-?[\d.]+)dB\s+in=(?P<in>-?[\d.]+)dB\s+"
    r"thr=(?P<thr>-?[\d.]+)dB\s+voiced=(?P<voiced>[YNn])\s+"
    r"mute=(?P<mute>[YNn])\s+out=(?P<out>-?[\d.]+)dB")
# 「直接处理」链多两个字段（2026-12-15 加）：
#   f0=139Hz   → 链实时跟踪到的**你的基频**（页面「按我的声音重新校准」用它）
#   alpha=1.23 → 实际生效的变调比例
_RE_F0 = re.compile(r"f0=(?P<f0>[\d.]+)Hz")
_RE_ALPHA = re.compile(r"alpha=(?P<alpha>[\d.]+)")


def parse_status(lines: list[str]) -> dict:
    """从变声日志里抠出实时指标。

    日志行长这样（变声项目自己的格式）：
        [live]  12.0s  blocks=66  infer= 70.1 ms (avg  70.1, RTF 0.39)  \
delay=118ms(max 240)  q=0/0  drops=0/0  overruns=0
    取**最后一条**带这些字段的行（前面的已经被后面的覆盖了）。
    """
    out = {"rtf": None, "blocks": 0, "overruns": 0, "elapsed": 0.0, "alive": False,
           "delay_ms": None, "delay_max_ms": None, "drops_in": 0, "drops_out": 0,
           # 音频仪表：给界面显示用（没有这层，页面上看不出声音去哪了）
           "raw_db": None, "in_db": None, "out_db": None, "thr_db": None,
           "voiced": False, "mute": False,
           # 「直接处理」链特有：跟踪到的输入基频 + 实际生效的变调比例
           "f0": None, "alpha": None}
    for line in reversed(lines or []):
        m = _RE_LIVE.search(line)
        if not m:
            continue
        out["alive"] = True
        try:
            out["elapsed"] = float(m.group("el"))
            out["blocks"] = int(m.group("blocks"))
        except (TypeError, ValueError):
            pass
        r = _RE_RTF.search(line)
        if r:
            try:
                out["rtf"] = float(r.group("rtf"))
            except (TypeError, ValueError):
                pass
        o = _RE_OVER.search(line)
        if o:
            try:
                out["overruns"] = int(o.group("over"))
            except (TypeError, ValueError):
                pass
        d = _RE_DELAY.search(line)
        if d:
            try:
                out["delay_ms"] = float(d.group("d"))
                out["delay_max_ms"] = float(d.group("dm"))
            except (TypeError, ValueError):
                pass
        dr = _RE_DROPS.search(line)
        if dr:
            try:
                out["drops_in"] = int(dr.group("di"))
                out["drops_out"] = int(dr.group("do"))
            except (TypeError, ValueError):
                pass
        m = _RE_METER.search(line)
        if m:
            try:
                out["raw_db"] = float(m.group("raw"))
                out["in_db"] = float(m.group("in"))
                out["thr_db"] = float(m.group("thr"))
                out["out_db"] = float(m.group("out"))
            except (TypeError, ValueError):
                pass
            out["voiced"] = m.group("voiced").upper() == "Y"
            out["mute"] = m.group("mute").upper() == "Y"
        f = _RE_F0.search(line)
        if f:
            try:
                out["f0"] = float(f.group("f0"))
            except (TypeError, ValueError):
                pass
        a = _RE_ALPHA.search(line)
        if a:
            try:
                out["alpha"] = float(a.group("alpha"))
            except (TypeError, ValueError):
                pass
        break
    return out


# --------------------------------------------------------------------------- #
# 进程
# --------------------------------------------------------------------------- #
def _python_processes() -> list[dict]:
    """本机所有 python.exe 的 {pid, ppid, cmd}。和 webui.py 里查管线进程是同一招。"""
    if os.name != "nt":
        return []
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            errors="replace", check=False,
            # ⚠ 必须给「无窗口」标志（2026-12-14 修）：
            #   powershell/tasklist/python 都是控制台程序，不加这个标志，
            #   每次调用都会在桌面弹一个终端窗口（Windows Terminal 默认终端）。
            #   页面每秒刷状态 → 每 3~5 秒弹一次，paul 反馈「一直在弹命令框」。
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
        try:
            pid = int(item.get("ProcessId", 0))
        except (TypeError, ValueError):
            continue
        if not pid:
            continue
        try:
            ppid = int(item.get("ParentProcessId", 0) or 0)
        except (TypeError, ValueError):
            ppid = 0
        out.append({"pid": pid, "ppid": ppid,
                    "cmd": (item.get("CommandLine") or "").lower().replace("/", "\\")})
    return out


def _descendants(procs: list[dict], roots: tuple) -> set:
    """roots 里那些进程的**所有后代**（含孙子）。

    为什么需要：本机 venv 里的 python.exe 只是个**跳板** ——
    `C:\\...\\.venv-rvc\\Scripts\\python.exe -u seedvc_live.py` 起起来之后，
    真正干活的其实是它的**子进程**（基解释器），
    也就是说 Popen 拿到的是「跳板」的 pid。
    只按 pid 排除的话，自家的孙子会被当成「别的变声进程」→ 误报冲突。
    """
    kids: dict = {}
    for p in procs:
        kids.setdefault(p["ppid"], []).append(p["pid"])
    skip = set(roots)
    stack = list(roots)
    while stack:
        pid = stack.pop()
        for c in kids.get(pid, []):
            if c not in skip:
                skip.add(c)
                stack.append(c)
    return skip


def other_voice_pids(exclude: tuple = ()) -> list[int]:
    """**别的**变声进程（不是我们起的，含我们自己的跳板和它的儿子）。

    为什么要在起之前查：变声链路会独占麦克风，两个链路同时开 → 抢设备，
    而且两边都往 B1 母线推 → 声音叠在一起。跟「两个换脸管线抢摄像头」是同一类坑。

    ⚠ dsp_live.py（直接处理声音那条链）也要算进来（2026-12-15 补）：
      之前 marks 里只有 seedvc/rvc → 「模型」和「直接处理」两条链可以同时跑，
      两个都开同一个麦克风 → 抢设备 + 声音叠在一起。
    """
    marks = ("seedvc_live.py", "rvc_live.py", "voice_changer.py", "dsp_live.py")
    procs = _python_processes()
    skip = _descendants(procs, tuple(exclude))
    out = []
    for p in procs:
        if p["pid"] in skip:
            continue
        if any(m in p["cmd"] for m in marks):
            out.append(p["pid"])
    return out


# --------------------------------------------------------------------------- #
# 音频设备
# --------------------------------------------------------------------------- #
_dev_cache: dict = {"at": 0.0, "data": {"inputs": [], "outputs": []}}


def query_devices(max_age: float = 5.0, project: "VoiceProject | None" = None) -> dict:
    """本机音频设备（inputs / outputs）。

    ⚠ 本项目的 `.venv` **没有 sounddevice** → 只能用变声项目那个解释器去查：
    子进程跑 `scripts\\voice_devices.py`，它吐 JSON。查一次缓存几秒
    （页面每秒刷状态，不该每秒起一个子进程）。
    """
    now = time.time()
    if now - _dev_cache["at"] < max_age:
        return _dev_cache["data"]
    p = project or VoiceProject()
    script = Path(__file__).resolve().parent / "voice_devices.py"
    data = {"inputs": [], "outputs": []}
    if p.python.exists() and script.exists():
        try:
            r = subprocess.run([str(p.python), str(script)],
                               capture_output=True, timeout=25,
                               # 无窗口标志：不然每 5 秒弹一个终端窗口（2026-12-14 修）
                               creationflags=_NO_WINDOW)
            out = r.stdout.decode("utf-8", errors="replace").strip()
            if out:
                data = json.loads(out.splitlines()[-1])
        except Exception:  # noqa: BLE001
            pass
    _dev_cache["at"] = now
    _dev_cache["data"] = data
    return data


def virtual_output_lines(project: "VoiceProject | None" = None) -> list[dict]:
    """可以当「虚拟麦克风」的输出线（变声输出到哪条虚拟声卡输入条）。

    本机只有 Voicemeeter 一家虚拟声卡（没装 VB-CABLE），所以能选的是：
        Voicemeeter Input   → **同时**上所有母线（聊天软件里选 B1 即可）
        Voicemeeter In 1~5  → 只上你在 Voicemeeter 界面里分配的那条母线
        Voicemeeter AUX Input
    名字里带 In / Input / AUX 的才算「虚拟输入条」，实体输出（音箱、显示器…）不算。
    """
    data = query_devices(project=project)
    out = []
    for d in data.get("outputs", []):
        name = d["name"]
        low = name.lower()
        if "voicemeeter" not in low and "cable" not in low:
            continue
        base = name.split("(")[0].strip().lower()   # 去掉 (VB-Audio …) 这种尾巴
        if not (base.startswith("voicemeeter in ") or base.startswith("voicemeeter input")
                or base.startswith("voicemeeter aux")):
            continue
        note = "同时上所有母线 → 聊天软件里选 Voicemeeter Out B1 即可"
        if base.startswith("voicemeeter in "):
            n = base.rsplit(" ", 1)[-1]
            note = (f"只上 {n} 号虚拟条（在 Voicemeeter 界面里把它路由到你想要的母线，"
                    "聊天软件里选对应的那条）")
        elif base.startswith("voicemeeter aux"):
            note = "AUX 虚拟条（在 Voicemeeter 界面里路由）"
        out.append({"name": name, "base": base, "note": note,
                    "hostapi": d.get("hostapi", ""), "rate": d.get("rate", 44100)})
    # 同一个设备会出现在 MME / DirectSound / WASAPI 三个 hostapi 里 → 按基名去重，
    # 保留第一个（MME 优先：变声链路默认就用 MME）
    seen, uniq = set(), []
    for o in out:
        if o["base"] in seen:
            continue
        seen.add(o["base"])
        uniq.append(o)
    return uniq


def default_input_device(project: "VoiceProject | None" = None) -> dict | None:
    """**系统当前默认**的录音设备（Windows 里切了哪个，就用哪个）。

    paul 有好几个麦克风、经常切换，所以拾音设备**不能写死**（2026-12-14 明确要求）。
    这里读 portaudio 的默认输入设备，返回它的名字 / index / hostapi。
    读不到就返回 None（调用方退回「按名字挑一个能用的」）。
    """
    p = project or VoiceProject()
    data = query_devices(project=p, max_age=0.0)
    for d in data.get("inputs", []):
        if d.get("default"):
            return d
    name = data.get("default_input") or ""
    for d in data.get("inputs", []):
        if name and d["name"] == name:
            return d
    return None


def voice_input_devices(project: "VoiceProject | None" = None) -> list[dict]:
    """变声链路可用的**拾音麦克风**候选（系统默认那个排第一）。

    只列「像麦克风」的设备 + 系统当前默认的那个（蓝牙耳机的麦名字里没有「麦克风」，
    但它可能就是系统默认 → 必须列进来）。
    """
    p = project or VoiceProject()
    data = query_devices(project=p)
    mics = []
    for d in data.get("inputs", []):
        n = d["name"]
        if "Voicemeeter" in n:
            continue
        if "线性输入" in n or "声音映射器" in n or "主声音捕获" in n:
            continue
        if "麦克风" not in n and "mic" not in n.lower():
            if not d.get("default"):
                continue
        mics.append(d)
    mics.sort(key=lambda d: (not bool(d.get("default")), bool(d.get("virtual"))))
    # 同一个物理设备在 MME / DirectSound / WASAPI 下各出现一次 → 按名字去重，
    # 保留第一条（MME 排在最前；变声链路用的就是 MME）。
    _seen, _uniq = set(), []
    for _d in mics:
        if _d["name"] in _seen:
            continue
        _seen.add(_d["name"])
        _uniq.append(_d)
    mics = _uniq
    return [{"name": d["name"], "index": d["index"],
             "virtual": bool(d.get("virtual")),
             "default": bool(d.get("default")),
             "note": ("系统当前默认" if d.get("default")
                      else ("虚拟设备（VR/PICO）" if d.get("virtual") else "真实麦克风"))}
            for d in mics]


def monitor_sources(project: "VoiceProject | None" = None) -> list[dict]:
    """「试听」可监听的两路信号。

    · 原声   → 直接开麦克风（实测和变声链路可以同时开，不抢设备）
    · 变声后 → 录 Voicemeeter Out B1 母线（变声链路的出口）
    · 其它输入设备（VR 麦克风 / Pico 麦克风…）也列出来，可以手动选

    ⚠ 2026-12-14 修的真 bug：原来取「第一个名字含麦克风的输入设备」，
    而本机设备列表里 **「麦克风 (Virtual Desktop Audio)」排在
    「麦克风 (Web Camera)」前面**（Meta 的虚拟显示驱动把自己注册成了录音设备），
    → 监听的「原声」其实是 **VR 头显麦克风**，不是本人说话的那个摄像头麦克风，
    听起来就是「声音很奇怪、听不清原意」。
    现在改成：优先挑**真麦克风**（设备表里带 virtual/preferred 标记）。
    """
    p = project or VoiceProject()
    data = query_devices(project=p)
    outs = {d["name"] for d in data.get("outputs", [])}
    srcs = []
    mics = []
    for d in data.get("inputs", []):
        n = d["name"]
        if "Voicemeeter" in n:
            continue
        if "线性输入" in n or "声音映射器" in n or "主声音捕获" in n:
            continue
        if "麦克风" not in n and "mic" not in n.lower():
            # 名字不像麦克风的（例如蓝牙耳机的麦「耳机 (EDIFIER …)」）**也要**：
            # 系统默认就可能是它（paul 2026-12-14：拾音跟随系统，不写死）。
            if not d.get("default"):
                continue
        mics.append(d)
    # 真麦克风（摄像头自带）排第一，虚拟设备（VR/Pico）排最后
    mics.sort(key=lambda d: (not bool(d.get("preferred")), bool(d.get("virtual"))))
    # 同一个设备在 MME / DirectSound / WASAPI 里各出现一次 → 按名字去重，
    # 保留第一条（MME 排在最前，变声链路默认就用 MME）。
    _seen, _uniq = set(), []
    for _d in mics:
        if _d["name"] in _seen:
            continue
        _seen.add(_d["name"])
        _uniq.append(_d)
    mics = _uniq
    # **默认那个 = 系统当前默认的录音设备**（paul 要求跟随系统，不写死）。
    # 系统默认不在列表里时，退回第一个真麦克风。
    _sys = next((d for d in mics if d.get("default")), None)
    if _sys is not None:
        mics.remove(_sys)
        mics.insert(0, _sys)
    for _i, _d in enumerate(mics):
        n = _d["name"]
        if _i == 0:
            _tag = "系统默认" if _d.get("default") else "麦克风"
            srcs.append({"key": "mic", "label": f"原声（{_tag}：{n}）", "device": n,
                          "note": ("Windows 当前默认的录音设备（你在系统里切哪个就听哪个）"
                                   if _d.get("default") else "设备表里第一个能用的麦克风")})
        else:
            _tag = "系统默认" if _d.get("default") else (
                "虚拟设备" if _d.get("virtual") else "其它麦克风")
            srcs.append({"key": f"mic:{_d['index']}", "label": f"{_tag}：{n}", "device": n,
                          "note": "不是当前默认那个，想听别的设备时选它"})
    if CHAT_DEVICE in outs or any(CHAT_DEVICE in n for n in
                                  (d["name"] for d in data.get("inputs", []))):
        srcs.append({"key": "converted", "label": "变声后（B1 母线）", "device": CHAT_DEVICE,
                      "note": "变声链路真正送出去的那一路"})
    return srcs


def _to_wav_44k_mono(raw: bytes, dest: Path) -> tuple[bool, str]:
    """任意音频 → 44.1kHz 单声道 wav（Seed-VC 的参考音频要求）。

    用 ffmpeg 转换（wav/mp3/m4a/webm 都能吃）。
    ffmpeg 不在固定路径时，退回 soundfile（只能读 wav/flac/ogg）。
    """
    import tempfile

    if not raw:
        return False, "上传的文件是空的"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as tmp:
        tmp.write(raw)
        src = tmp.name
    try:
        if os.path.exists(FFMPEG):
            cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                   "-i", src, "-ac", "1", "-ar", "44100",
                   "-acodec", "pcm_s16le", str(dest)]
            r = subprocess.run(cmd, capture_output=True, timeout=120,
                               # 无窗口标志：ffmpeg 是控制台程序（2026-12-14 修）
                               creationflags=_NO_WINDOW)
            if r.returncode == 0 and dest.exists() and dest.stat().st_size > 1024:
                return True, ""
            err = r.stderr.decode("utf-8", errors="replace").strip().splitlines()
            return False, ("这个音频转不了：" + (err[-1] if err else "ffmpeg 失败"))[:160]
        # 退回 soundfile（.venv-rvc 里有）
        try:
            import soundfile as sf
            import numpy as np
            data, sr = sf.read(src, always_2d=True)
            mono = data.mean(axis=1)
            if sr != 44100:
                # 线性重采样（够用：参考音频只要 44.1k）
                n = int(len(mono) * 44100 / sr)
                mono = np.interp(np.linspace(0, len(mono) - 1, n),
                                 np.arange(len(mono)), mono).astype(np.float32)
            sf.write(str(dest), mono, 44100, subtype="PCM_16")
            return True, ""
        except Exception as exc:  # noqa: BLE001
            return False, f"没有 ffmpeg，且 soundfile 转换失败：{exc}"[:160]
    finally:
        try:
            os.unlink(src)
        except OSError:
            pass


def voicemeeter_running(max_age: float = 3.0) -> bool:
    """Voicemeeter 混音程序是不是在跑。

    没有它就没有 B1 母线，变声开了也没人听得见。
    tasklist 的输出按 **GBK** 解（中文 Windows 的表头是系统代码页，
    按 UTF-8 解会抛 UnicodeDecodeError，看起来就像「进程没在跑」）。
    结果缓存 3 秒 —— 页面每秒刷一次状态，不该每秒都起一个 tasklist。
    """
    now = time.time()
    if now - _vm_cache["at"] < max_age:
        return bool(_vm_cache["value"])
    ok = False
    try:
        out = subprocess.run(
            ["tasklist", "/fi", "imagename eq voicemeeter_x64.exe"],
            capture_output=True, timeout=10,
            # 无窗口标志：tasklist 是控制台程序，不加会弹终端窗口（2026-12-14 修）
            creationflags=_NO_WINDOW)
        try:
            text = out.stdout.decode("gbk", errors="replace")
        except Exception:  # noqa: BLE001
            text = out.stdout.decode("latin-1", errors="replace")
        ok = "voicemeeter_x64.exe" in text
    except Exception:  # noqa: BLE001
        ok = False
    _vm_cache["at"] = now
    _vm_cache["value"] = ok
    return ok


def start_voicemeeter() -> tuple[bool, str]:
    """启动 Voicemeeter（没有 B1 母线就没法变声）。"""
    if voicemeeter_running(max_age=0.0):
        return True, "Voicemeeter 已经在跑了"
    exe = Path(VOICEMEETER_EXE)
    if not exe.exists():
        return False, (f"找不到 Voicemeeter：{exe}\n"
                       "        装一个 Voicemeeter（VB-Audio）才有 B1 母线。")
    try:
        subprocess.Popen([str(exe)], creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    except Exception as e:  # noqa: BLE001
        return False, f"启动 Voicemeeter 失败：{e}"
    # 给它两秒把设备端点注册上
    for _ in range(20):
        time.sleep(0.1)
        if voicemeeter_running(max_age=0.0):
            return True, "Voicemeeter 起来了"
    return True, "已经在启动 Voicemeeter，等几秒再看状态"


if __name__ == "__main__":
    # 自检：直接跑这个文件就能看变声项目在不在、音色对不对
    p = VoiceProject()
    ok, msg = p.available()
    print(msg)
    print("Voicemeeter:", "在跑" if voicemeeter_running(max_age=0.0) else "没跑")
    print("默认音色:", p.default_voice())
    for v in p.list_voices():
        mark = "OK " if v["exists"] else "缺 "
        print(f"  [{mark}] {v['name']:<14} {v['backend']:<7} {v['label']}")
    if ok:
        for v in p.list_voices():
            cmd, err = p.build_cmd(v["name"])
            print(f"  {v['name']}: {err or ' '.join(cmd[:4]) + ' ...'}")

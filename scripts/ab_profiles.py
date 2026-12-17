# -*- coding: utf-8 -*-
"""变声**档位**的固定种子 A/B（决定 clear / fast 两档该用什么参数）。

为什么重做
----------
之前 8 组 A/B（outputs/voice_ab/analysis_unseeded_8groups.json）**没固定随机种子**，
SeedVC 的 diffusion 采样带随机性 → 同一组参数两次跑出来的高频占比能差十几个点，
结论不可信。2026-12-14 给 seedvc_live.py 加了 --seed（默认 1234），
固定种子后同一组逐项完全一致（实测 R0 与 R0b 五项指标一模一样）。

这一轮只回答两个问题：
    Q1 清晰档：用 fp32+block0.18（旧）还是 fp16+block0.18（新）？
    Q2 低延迟档：用 steps4+block0.10（旧）还是 steps6+block0.10（新）？

用法：
    & "C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe" scripts\\ab_profiles.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from ab_voice_quality import env_of  # noqa: E402
from analyze_reference_ab import best_lag_ms, hf_ratio_full  # noqa: E402
from voice_speaker_similarity import embed  # noqa: E402

ROOT = Path(r"C:\AI\live-faceswap")
VOICE = Path(r"C:\AI\ai-avatar-live")
RPY = VOICE / ".venv-rvc" / "Scripts" / "python.exe"
SEEDVC = VOICE / "scripts" / "seedvc_live.py"
REG = VOICE / "voices" / "voices.json"
OUT = ROOT / "outputs" / "voice_ab"
SECONDS = 12.0
VOICE_NAME = "gongxiao"
SEED = "1234"

GROUPS = [
    ("P0_clear_fp32_b018", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.18"]),
    ("P1_clear_fp16_b018", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.18", "--fp16"]),
    ("P2_fast_fp16_s4_b010", ["--steps", "4", "--cfg", "0.3", "--block-time", "0.10", "--fp16"]),
    ("P3_fast_fp16_s6_b010", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.10", "--fp16"]),
    ("P4_balanced_fp16_s6_b012", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.12", "--fp16"]),
    ("P5_balanced_fp32_s6_b012", ["--steps", "6", "--cfg", "0.3", "--block-time", "0.12"]),
    ("P6_fast_fp32_s4_b010", ["--steps", "4", "--cfg", "0.3", "--block-time", "0.10"]),
]


def main() -> int:
    in_wav = OUT / "input.wav"
    if not in_wav.exists():
        print("缺测试输入")
        return 2
    xi, sri = sf.read(str(in_wav), dtype="float32", always_2d=True)
    xi = xi.mean(axis=1)
    ei = env_of(xi, sri)
    e_in = embed(str(in_wav))
    outjson = OUT / "result_profiles.json"
    rows = []
    if outjson.exists():
        try:
            rows = json.loads(outjson.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            rows = []
    done = {r.get("组") for r in rows}
    for tag, extra in GROUPS:
        if tag in done:
            print("[%s] 已有结果，跳过" % tag)
            continue
        out_wav = OUT / f"{tag}.wav"
        logf = OUT / f"{tag}.log"
        cmd = [str(RPY), "-u", str(SEEDVC),
               "--voice", VOICE_NAME, "--registry", str(REG),
               "--input-wav", str(in_wav),
               "--output", "Voicemeeter In 2",
               "--tap", str(out_wav),
               "--seconds", str(SECONDS),
               "--seed", SEED] + extra
        t0 = time.time()
        with open(logf, "wb") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                               cwd=str(VOICE), timeout=300)
        wall = time.time() - t0
        if not out_wav.exists():
            print("[%s] 失败 rc=%s" % (tag, p.returncode))
            continue
        xo, sro = sf.read(str(out_wav), dtype="float32", always_2d=True)
        xo = xo.mean(axis=1)
        eo = env_of(xo, sro)
        lag_ms, corr = best_lag_ms(ei, eo)
        e_out = embed(str(out_wav))
        # RTF（真实速度指标）：文件输入是按实时节拍放的，墙钟时间看不出快慢，
        # 只能看日志里的 RTF = 平均推理耗时 / 块时长。
        rtfs = []
        try:
            for line in logf.read_text(encoding="utf-8", errors="replace").splitlines():
                if "RTF" not in line:
                    continue
                # 日志里是 "RTF 0.70)" —— 带右括号，要抠出数字
                import re as _re
                m = _re.search(r"RTF\s+([\d.]+)", line)
                if m:
                    try:
                        rtfs.append(float(m.group(1)))
                    except ValueError:
                        pass
        except Exception:  # noqa: BLE001
            pass
        row = {
            "组": tag,
            "参数": " ".join(extra),
            "延迟ms": round(lag_ms, 1),
            "原话保持度": round(corr, 4),
            "说话人保持": round(float(np.dot(e_out, e_in)), 4),
            "峰值": round(float(np.max(np.abs(xo))), 4),
            "RMS": round(float(np.sqrt(np.mean(xo ** 2))), 5),
            "削波%": round(100 * float(np.mean(np.abs(xo) > 0.985)), 3),
            "高频占比%": round(100 * hf_ratio_full(xo, sro), 2),
            "RTF均值": round(sum(rtfs) / len(rtfs), 3) if rtfs else None,
            "RTF最大": round(max(rtfs), 3) if rtfs else None,
            "墙钟s": round(wall, 1),
        }
        rows.append(row)
        print("%-26s 对齐%5.0fms 保持度%.4f 高频%6.2f%% RTF %.3f 用时%.1fs" % (
            tag, row["延迟ms"], row["原话保持度"], row["高频占比%"],
            row["RTF均值"] or 0, row["墙钟s"]), flush=True)

    (OUT / "result_profiles.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("结果已写：", OUT / "result_profiles.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

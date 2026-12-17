# -*- coding: utf-8 -*-
"""用 SeedVC 自带的 CAMPPlus 说话人模型算音色相似度。

为什么需要它
------------
「变声像不像目标音色」本来只能靠耳朵。但 SeedVC 打包了 CAMPPlus
(``vendor/seed-vc/campplus_cn_common.bin``)，它本来就是拿来**验证说话人身份**的，
用它算嵌入余弦相似度，就能把「音色保真」变成一个数字：

    sim(输出语音, 参考音频)   → 越高说明输出越像目标音色
    sim(输出语音, 输入语音)   → 越高说明说话人身份没跑（变声应保留说话人身份）

用法（要用变声项目的 venv，torch 在那儿）：
    python voice_speaker_similarity.py a.wav b.wav [c.wav ...]
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import torchaudio

SEEDVC_DIR = r"C:\AI\ai-avatar-live\vendor\seed-vc"
CAMPPLUS_CKPT = os.path.join(SEEDVC_DIR, "campplus_cn_common.bin")
sys.path.insert(0, SEEDVC_DIR)

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from modules.campplus.DTDNN import CAMPPlus  # noqa: E402
        m = CAMPPlus(feat_dim=80, embedding_size=192)
        m.load_state_dict(torch.load(CAMPPLUS_CKPT, map_location="cpu"))
        m.eval()
        _MODEL = m
    return _MODEL


def embed(path: str, device: str = "cpu") -> np.ndarray:
    """算一段音频的说话人嵌入（L2 归一化）。"""
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    wav = torch.from_numpy(x).unsqueeze(0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    feat = torchaudio.compliance.kaldi.fbank(
        wav, num_mel_bins=80, dither=0, sample_frequency=16000)
    feat = feat - feat.mean(dim=0, keepdim=True)
    with torch.no_grad():
        emb = _model()(feat.unsqueeze(0).to(device))
    v = emb.squeeze().cpu().numpy().astype(np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def similarity(a: str, b: str) -> float:
    return float(np.dot(embed(a), embed(b)))


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if len(args) < 2:
        print(__doc__)
        return 2
    embs = {}
    for p in args:
        embs[p] = embed(p)
        print("已提取嵌入：%s" % p)
    print()
    print("%-46s %-46s %8s" % ("A", "B", "余弦相似度"))
    for i in range(len(args)):
        for j in range(i + 1, len(args)):
            s = float(np.dot(embs[args[i]], embs[args[j]]))
            print("%-46s %-46s %8.4f" % (os.path.basename(args[i]),
                                         os.path.basename(args[j]), s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

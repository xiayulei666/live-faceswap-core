#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SpectralDenoiser: parameter sweep + honest SNR measurement.

Why the previous SNR test was wrong: it measured the "noise level" on the
first second of the mix, but the mix starts with speech -> it measured
speech, not noise. Here the mix is built as:

    [3 s pure noise]  [10 s speech + noise]

so the noise level is measured on a segment that really is noise only.

Sweeps alpha (over-subtraction factor) and reports, for each:
    noise level, speech level, SNR, and how much speech was damaged.
Speech damage is measured as the correlation between the denoised speech and
the clean reference (a low correlation = the voice itself got mangled).

Run:  .venv-rvc\\Scripts\\python.exe scripts\\denoise_sweep.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import SpectralDenoiser  # noqa: E402

SR = 44100
OUT = Path(r"C:\AI\live-faceswap\outputs\diag\audio")
REF_DIR = r"C:\AI\ai-avatar-live\voices\references"
MIC_WAV = r"C:\AI\live-faceswap\outputs\diag\audio\now2_mic.wav"
BLOCK = int(0.18 * SR // (SR // 50) * (SR // 50))


def read_mono44(path: str) -> np.ndarray:
    import soundfile as sf
    import torch
    import torchaudio

    x, sr = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy()
    return x.astype(np.float32)


def rms_db(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return 20.0 * np.log10(float(np.sqrt(np.mean(x ** 2))) + 1e-20)


def denoise_stream(x: np.ndarray, alpha: float, gmin: float) -> np.ndarray:
    den = SpectralDenoiser(SR, alpha=alpha, gmin=gmin)
    chunks = [den.process(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)]
    return np.concatenate(chunks)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / d) if d > 0 else 0.0


def main() -> int:
    refs = glob.glob(str(Path(REF_DIR) / "*.wav"))
    refs.sort(key=lambda p: Path(p).stat().st_size, reverse=True)
    clean = read_mono44(refs[0])
    mic = read_mono44(MIC_WAV)

    # 底噪素材：麦克风录音里最安静的 3 秒
    win = SR * 3
    nwin = max(1, len(mic) // win)
    energies = [rms_db(mic[i * win:(i + 1) * win]) for i in range(nwin)]
    qidx = int(np.argmin(energies))
    quiet = mic[qidx * win:qidx * win + win]

    speech = clean[: SR * 10]
    noise = np.resize(quiet, len(speech))
    # 底噪电平：比语音低 8 dB
    noise = noise * (10.0 ** ((rms_db(speech) - 8.0 - rms_db(noise)) / 20.0))
    lead = np.resize(quiet, SR * 3)
    lead = lead * (10.0 ** ((rms_db(speech) - 8.0 - rms_db(lead)) / 20.0))

    mix = np.concatenate([lead, speech + noise]).astype(np.float32)
    ref = np.concatenate([np.zeros(SR * 3, dtype=np.float32),
                          speech]).astype(np.float32)
    print("mix: %.1fs  speech %.1f dB / noise %.1f dB / SNR %.1f dB"
          % (len(mix) / SR, rms_db(speech), rms_db(noise),
             rms_db(speech) - rms_db(noise)))
    print()
    print("%-6s %-6s | %-10s %-10s %-8s | %-8s"
          % ("alpha", "gmin", "noise dB", "speech dB", "SNR dB", "corr"))
    base_snr = rms_db(speech) - rms_db(noise)
    print("%-6s %-6s | %-10.1f %-10.1f %-8.1f | %-8s"
          % ("-", "-", rms_db(noise), rms_db(speech), base_snr, "1.000"))

    best = None
    for alpha in (1.6, 2.2, 2.8, 3.5):
        for gmin in (0.03, 0.01):
            out = denoise_stream(mix, alpha, gmin)
            nseg = out[: SR * 3]
            sseg = out[SR * 3:]
            snr = rms_db(sseg) - rms_db(nseg)
            c = corr(sseg, speech)
            print("%-6.1f %-6.2f | %-10.1f %-10.1f %-8.1f | %-8.3f"
                  % (alpha, gmin, rms_db(nseg), rms_db(sseg), snr, c))
            if c > 0.85 and (best is None or snr > best[0]):
                best = (snr, alpha, gmin, out, c)
    print()
    if best is None:
        print("NO PARAMETER PASSED the correlation guard (>0.85)")
        return 1
    snr, alpha, gmin, out, c = best
    print("BEST: alpha=%.1f gmin=%.2f  SNR %.1f dB (base %.1f, %+.1f)  corr %.3f"
          % (alpha, gmin, snr, base_snr, snr - base_snr, c))

    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    p1 = OUT / "snr_noisy.wav"
    p2 = OUT / "snr_denoised.wav"
    sf.write(str(p1), mix, SR)
    sf.write(str(p2), out, SR)
    print("listen: %s / %s" % (p1, p2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

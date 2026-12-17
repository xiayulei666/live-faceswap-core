#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SpectralDenoiser self-check + SNR test.

Checks (in order):
  1. length preserved      : output length == input length, every call
  2. time alignment        : cross-correlation peak of (noisy, denoised)
                             must sit at lag 0  -> no drift / no duplication
  3. SNR improvement       : on clean speech + real mic noise,
                             SNR(denoised) must be clearly above SNR(noisy)

Run with the torch/scipy interpreter:
  C:\\AI\\ai-avatar-live\\.venv-rvc\\Scripts\\python.exe scripts\\denoise_snr.py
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
BLOCK = int(0.18 * SR // (SR // 50) * (SR // 50))   # 链路的块长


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


def rms_db(x: np.ndarray) -> float:
    v = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))
    return 20.0 * np.log10(v + 1e-20)


def denoise_stream(x: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Feed the signal through the denoiser in chain-sized blocks."""
    den = SpectralDenoiser(SR)
    chunks = []
    for i in range(0, len(x), block):
        chunks.append(den.process(x[i:i + block]))
    return np.concatenate(chunks) if chunks else x


def best_lag(a: np.ndarray, b: np.ndarray, max_lag: int = 4000) -> int:
    """Cross-correlation lag of b relative to a (samples)."""
    n = 1 << int(np.ceil(np.log2(len(a))))
    A = np.fft.rfft(a, n)
    B = np.fft.rfft(b, n)
    cc = np.fft.irfft(A * np.conj(B), n)
    cc = np.concatenate([cc[-max_lag:], cc[:max_lag + 1]])
    return int(np.argmax(cc)) - max_lag


def main() -> int:
    ok = True

    # ---- 1) 长度 ---- #
    refs = glob.glob(str(Path(REF_DIR) / "*.wav"))
    refs.sort(key=lambda p: Path(p).stat().st_size, reverse=True)
    clean = read_mono44(refs[0])
    mic = read_mono44(MIC_WAV)
    print("clean voice: %s" % Path(refs[0]).name)

    speech = clean[: SR * 10]
    win = SR * 3
    nwin = max(1, len(mic) // win)
    energies = [rms_db(mic[i * win:(i + 1) * win]) for i in range(nwin)]
    qidx = int(np.argmin(energies))
    quiet = mic[qidx * win:qidx * win + win]
    noise = np.resize(quiet, len(speech))
    noise = noise * (10.0 ** ((rms_db(speech) - 8.0 - rms_db(noise)) / 20.0))
    noisy = (speech + noise).astype(np.float32)
    print("clean %.2fs (%.1f dB) / noise floor %.2fs (%.1f dB)"
          % (len(clean) / SR, rms_db(clean), len(quiet) / SR, rms_db(quiet)))
    print("mix: speech %.1f dB / noise %.1f dB / SNR %.1f dB"
          % (rms_db(speech), rms_db(noise), rms_db(speech) - rms_db(noise)))

    out = denoise_stream(noisy)
    if out.size != noisy.size:
        print("FAIL length: %d != %d" % (out.size, noisy.size))
        ok = False
    else:
        print("PASS length: %d samples" % out.size)

    # ---- 2) 对齐 ---- #
    lag = best_lag(noisy.astype(np.float64), out.astype(np.float64))
    # a perfect denoiser keeps the speech in place; the noise part changes,
    # so compare against the CLEAN speech instead: lag must be ~0.
    lag2 = best_lag(speech.astype(np.float64), out.astype(np.float64))
    print("lag vs noisy : %d samples (%.1f ms)" % (lag, lag / SR * 1000))
    print("lag vs clean : %d samples (%.1f ms)" % (lag2, lag2 / SR * 1000))
    if abs(lag2) > 64:      # >1.5 ms
        print("FAIL alignment vs clean speech")
        ok = False
    else:
        print("PASS alignment vs clean speech")

    # ---- 3) SNR ---- #
    quiet_part = out[: SR * 1]
    speech_part = out[SR * 3:]
    before = rms_db(speech) - rms_db(noise)
    after = rms_db(speech_part) - rms_db(quiet_part)
    print()
    print("                    before        after")
    print("speech level    %9.1f dB %9.1f dB" % (rms_db(speech), rms_db(speech_part)))
    print("noise level     %9.1f dB %9.1f dB" % (rms_db(noise), rms_db(quiet_part)))
    print("SNR             %9.1f dB %9.1f dB  (%+.1f dB)"
          % (before, after, after - before))
    if after <= before + 1.0:
        print("FAIL SNR did not improve")
        ok = False
    else:
        print("PASS SNR improved")

    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    p1 = OUT / "snr_noisy.wav"
    p2 = OUT / "snr_denoised.wav"
    sf.write(str(p1), noisy, SR)
    sf.write(str(p2), out, SR)
    print()
    print("listen: %s / %s" % (p1, p2))
    print("RESULT: %s" % ("ALL PASS" if ok else "HAS FAILURES"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

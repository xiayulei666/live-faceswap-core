#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnose why SpectralDenoiser is not actually attenuating noise.

Prints, for a white-noise-only input and for speech+noise:
  · est (noise-floor estimate) vs actual per-bin power  -> is est right?
  · gain actually applied (mean / median)                -> is the gate sane?
  · output vs input level                                 -> is it attenuating?

Run:  .venv-rvc\\Scripts\\python.exe scripts\\denoise_diag.py
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, r"C:\AI\ai-avatar-live\scripts")
from seedvc_live import SpectralDenoiser  # noqa: E402

SR = 44100
NFFT = 1024
HOP = 512


def rms_db(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return 20.0 * np.log10(float(np.sqrt(np.mean(x ** 2))) + 1e-20)


def analyse(tag: str, x: np.ndarray) -> None:
    den = SpectralDenoiser(SR)
    out = den.process(x)
    print("\n=== %s ===" % tag)
    print("in  %.1f dB -> out %.1f dB  (attenuation %.1f dB)"
          % (rms_db(x), rms_db(out), rms_db(x) - rms_db(out)))
    print("est (noise floor estimate): mean %.2f  max %.2f" %
          (float(den.est.mean()), float(den.est.max())))
    # 复算一遍增益，看看实际落在哪个区间
    win = np.hanning(NFFT)
    frames = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    gain = np.clip((power - den.alpha * den.est) / (power + 1e-20), den.gmin, 1.0)
    print("gain: median %.3f  mean %.3f  frac(=1) %.2f  frac(=floor) %.2f"
          % (float(np.median(gain)), float(gain.mean()),
             float((gain > 0.99).mean()), float((gain <= den.gmin + 1e-6).mean())))
    # 只看高频段（人声带外），那里的增益才决定"环境声有没有被压掉"
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)
    hf = freqs > 5000
    print("gain in >5kHz bins: median %.3f" % float(np.median(gain[:, hf])))


def main() -> int:
    rng = np.random.default_rng(7)
    white = (rng.standard_normal(SR * 3) * 0.02).astype(np.float32)
    analyse("pure white noise", white)

    # 低通一点的噪声（更像麦克风底噪）
    import scipy.signal as ss
    b, a = ss.butter(4, 4000 / (SR / 2), "low")
    lp = ss.lfilter(b, a, rng.standard_normal(SR * 3)).astype(np.float32)
    lp = lp * (0.02 / (float(np.sqrt(np.mean(lp ** 2))) + 1e-20))
    analyse("lowpassed noise", lp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

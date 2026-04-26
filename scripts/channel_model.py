"""
channel_model.py
----------------
Simulates a wireless channel impairment on a rendered page image.

The channel is modeled as a combination of:
1. JPEG lossy re-compression (simulates bandwidth/quantisation noise).
2. Additive Gaussian noise (pixel-level, simulates RF noise floor).
3. Optional Gaussian blur (simulates inter-symbol interference).

SNR (dB) → distortion mapping
-------------------------------
SNR ≥ 30 dB  :  JPEG quality 92  │ σ_noise  2  │ blur σ 0.0  → near-perfect
SNR = 25 dB  :  JPEG quality 80  │ σ_noise  5  │ blur σ 0.3
SNR = 20 dB  :  JPEG quality 65  │ σ_noise 10  │ blur σ 0.6
SNR = 15 dB  :  JPEG quality 48  │ σ_noise 18  │ blur σ 1.0
SNR = 10 dB  :  JPEG quality 30  │ σ_noise 28  │ blur σ 1.5
SNR =  5 dB  :  JPEG quality 15  │ σ_noise 42  │ blur σ 2.0
"""

import io
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


# ── SNR → distortion parameter mapping ────────────────────────────────────────

_SNR_BREAKPOINTS = [
    # (snr_db, jpeg_quality, noise_sigma, blur_sigma)
    (30, 92, 2,  0.0),
    (25, 80, 5,  0.3),
    (20, 65, 10, 0.6),
    (15, 48, 18, 1.0),
    (10, 30, 28, 1.5),
    (5,  15, 42, 2.0),
    (-9999, 5, 60, 3.0),  # sentinel: below 5 dB
]


def _interpolate_params(snr_db: float) -> tuple[int, float, float]:
    """Return (jpeg_quality, noise_sigma, blur_sigma) for a given SNR (dB)."""
    bp = _SNR_BREAKPOINTS
    if snr_db >= bp[0][0]:
        return bp[0][1], bp[0][2], bp[0][3]
    for i in range(len(bp) - 1):
        hi = bp[i]
        lo = bp[i + 1]
        if snr_db <= lo[0]:
            continue
        # Linear interpolation between hi and lo
        t = (snr_db - lo[0]) / (hi[0] - lo[0])
        quality    = int(round(lo[1] + t * (hi[1] - lo[1])))
        noise_s    = lo[2] + t * (hi[2] - lo[2])
        blur_s     = lo[3] + t * (hi[3] - lo[3])
        return quality, noise_s, blur_s
    return bp[-1][1], bp[-1][2], bp[-1][3]


# ── Individual distortion stages ───────────────────────────────────────────────

def _apply_jpeg(image: Image.Image, quality: int) -> Image.Image:
    """Re-encode and decode through JPEG to simulate bandwidth compression."""
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _apply_gaussian_noise(image: Image.Image, sigma: float, rng: np.random.Generator) -> Image.Image:
    """Add zero-mean Gaussian noise to pixel values."""
    if sigma <= 0:
        return image
    arr = np.array(image, dtype=np.float32)
    noise = rng.normal(0, sigma, arr.shape).astype(np.float32)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def _apply_blur(image: Image.Image, blur_sigma: float) -> Image.Image:
    """Apply Gaussian blur (simulates ISI / focus degradation)."""
    if blur_sigma <= 0.1:
        return image
    radius = max(1, int(blur_sigma * 2))
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


# ── Public API ─────────────────────────────────────────────────────────────────

def _is_clean(snr_db) -> bool:
    """Clean (noiseless) channel sentinel: None or non-finite SNR."""
    return snr_db is None or not math.isfinite(float(snr_db))


def apply_channel_noise(
    image: Image.Image,
    snr_db: float,
    seed: int | None = None,
) -> Image.Image:
    """
    Apply SNR-parameterised channel distortion to a PIL image.

    Parameters
    ----------
    image   : Input image (RGB).
    snr_db  : Channel SNR in decibels. Pass ``float("inf")`` (or ``None``) for
              a truly clean, noiseless channel — all distortion stages are
              bypassed and a pixel-identical copy of the input is returned.
    seed    : Random seed for reproducibility.

    Returns
    -------
    Distorted PIL image (RGB).
    """
    if _is_clean(snr_db):
        return image.copy()

    rng = np.random.default_rng(seed)
    quality, noise_sigma, blur_sigma = _interpolate_params(snr_db)

    # Step 1: blur (ISI)
    out = _apply_blur(image, blur_sigma)
    # Step 2: JPEG compression (quantisation)
    out = _apply_jpeg(out, quality)
    # Step 3: additive Gaussian noise
    out = _apply_gaussian_noise(out, noise_sigma, rng)
    return out


def save_channel_image(
    image: Image.Image,
    path: Path,
    snr_db: float,
    seed: int | None = None,
) -> Path:
    """Apply noise, save to path, return path."""
    noisy = apply_channel_noise(image, snr_db, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    noisy.save(path, format="PNG")
    return path


def snr_channel_params(snr_db: float) -> dict:
    """Return the distortion parameters for a given SNR (for logging/metadata)."""
    if _is_clean(snr_db):
        return {
            "snr_db": None,
            "clean": True,
            "jpeg_quality": 100,
            "noise_sigma": 0.0,
            "blur_sigma": 0.0,
        }
    quality, noise_sigma, blur_sigma = _interpolate_params(snr_db)
    return {
        "snr_db": snr_db,
        "jpeg_quality": quality,
        "noise_sigma": round(noise_sigma, 2),
        "blur_sigma": round(blur_sigma, 2),
    }

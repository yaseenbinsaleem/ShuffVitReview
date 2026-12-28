"""Deterministic test-time image quality degradations for Extension 4.

Applies controlled distortions strictly to uint8 RGB test images (224x224x3):
  - gaussian_blur:       sigma in [0.5, 1.0, 2.0, 3.0]
  - reduced_brightness:  scale factor in [0.75, 0.50, 0.30, 0.15]
  - gaussian_noise:      noise std in [0.02, 0.05, 0.10, 0.15] on [0, 1] scale
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class DegradationSpec:
    name: str
    display_name: str
    param_name: str
    levels: tuple[float, ...]
    severity_labels: tuple[str, ...]


DEGRADATION_SPECS: dict[str, DegradationSpec] = {
    "gaussian_blur": DegradationSpec(
        name="gaussian_blur",
        display_name="Gaussian Blur",
        param_name="sigma",
        levels=(0.5, 1.0, 2.0, 3.0),
        severity_labels=("Mild (σ=0.5)", "Moderate (σ=1.0)", "Strong (σ=2.0)", "Severe (σ=3.0)"),
    ),
    "reduced_brightness": DegradationSpec(
        name="reduced_brightness",
        display_name="Reduced Brightness",
        param_name="factor",
        levels=(0.75, 0.50, 0.30, 0.15),
        severity_labels=("Mild (0.75×)", "Moderate (0.50×)", "Strong (0.30×)", "Severe (0.15×)"),
    ),
    "gaussian_noise": DegradationSpec(
        name="gaussian_noise",
        display_name="Gaussian Noise",
        param_name="std",
        levels=(0.02, 0.05, 0.10, 0.15),
        severity_labels=("Mild (σ=0.02)", "Moderate (σ=0.05)", "Strong (σ=0.10)", "Severe (σ=0.15)"),
    ),
}


def apply_gaussian_blur(image_rgb: np.ndarray, sigma: float) -> np.ndarray:
    """Apply controlled Gaussian blur to a uint8 RGB image."""
    if sigma <= 0:
        return image_rgb.copy()
    ksize = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(image_rgb, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)


def apply_reduced_brightness(image_rgb: np.ndarray, factor: float) -> np.ndarray:
    """Scale pixel intensities in [0, 1] by `factor` (e.g., 0.75 down to 0.15)."""
    scaled = image_rgb.astype(np.float32) * float(factor)
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def apply_gaussian_noise(
    image_rgb: np.ndarray, std: float, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Add zero-mean Gaussian noise with standard deviation `std` on [0, 1] scale."""
    if std <= 0:
        return image_rgb.copy()
    generator = rng if rng is not None else np.random.default_rng(42)
    img_f = image_rgb.astype(np.float32) / 255.0
    noise = generator.normal(loc=0.0, scale=float(std), size=img_f.shape).astype(np.float32)
    noisy = np.clip(img_f + noise, 0.0, 1.0) * 255.0
    return np.round(noisy).astype(np.uint8)


def apply_degradation(
    image_rgb: np.ndarray,
    kind: str,
    level: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Dispatch a single degradation transform uniformly."""
    if kind == "clean":
        return image_rgb.copy()
    if kind == "gaussian_blur":
        return apply_gaussian_blur(image_rgb, level)
    if kind == "reduced_brightness":
        return apply_reduced_brightness(image_rgb, level)
    if kind == "gaussian_noise":
        return apply_gaussian_noise(image_rgb, level, rng=rng)
    raise ValueError(f"Unknown degradation kind: {kind}")

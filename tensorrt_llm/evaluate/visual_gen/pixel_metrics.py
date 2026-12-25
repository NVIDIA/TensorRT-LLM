# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-reference pixel metrics on decoded RGB uint8 frames."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

PixelMetric = Literal["psnr", "ssim"]


def score_frame(generated: np.ndarray, reference: np.ndarray, metric: PixelMetric) -> float:
    """Score matching HWC RGB uint8 frames in float64 on CPU.

    PSNR uses a normalized MSE floor of 1e-12 (120 dB ceiling).
    SSIM uses an 11x11 Gaussian window, sigma 1.5, population covariance,
    K1=0.01, K2=0.03, and averages valid windows over all RGB channels.
    """
    if metric not in ("psnr", "ssim"):
        raise ValueError(f"Unsupported pixel metric: {metric}")
    if (
        generated.shape != reference.shape
        or generated.ndim != 3
        or generated.shape[-1] != 3
        or not generated.size
    ):
        raise ValueError("Expected matching non-empty HWC RGB frames")
    if generated.dtype != np.uint8 or reference.dtype != np.uint8:
        raise ValueError("Pixel metrics require uint8 frames")
    actual = generated.astype(np.float64) / 255.0
    expected = reference.astype(np.float64) / 255.0
    if metric == "psnr":
        mse = float(np.mean((actual - expected) ** 2))
        return -10.0 * math.log10(max(mse, 1e-12))

    import cv2

    if min(actual.shape[:2]) < 11:
        raise ValueError("SSIM requires frames at least 11x11 pixels")

    def blur(value: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(value, (11, 11), 1.5)[5:-5, 5:-5]

    mean_actual, mean_expected = blur(actual), blur(expected)
    variance_actual = np.maximum(blur(actual * actual) - mean_actual**2, 0.0)
    variance_expected = np.maximum(blur(expected * expected) - mean_expected**2, 0.0)
    covariance = blur(actual * expected) - mean_actual * mean_expected
    c1, c2 = 0.01**2, 0.03**2
    ssim = (
        (2 * mean_actual * mean_expected + c1)
        * (2 * covariance + c2)
        / ((mean_actual**2 + mean_expected**2 + c1) * (variance_actual + variance_expected + c2))
    )
    return float(ssim.mean())

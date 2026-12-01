# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLUX 3 VAE execution modes: ``fp32`` (Diffusers, eager), ``exact`` and ``fp8``."""

from .api import (
    DEFAULT_VAE_MODE,
    FP8_CAPABILITIES,
    VAE_MODES,
    Flux3VAE,
    VaeMode,
    build_flux3_vae,
    check_vae_mode,
    validate_vae_mode,
)

__all__ = [
    "DEFAULT_VAE_MODE",
    "FP8_CAPABILITIES",
    "VAE_MODES",
    "VaeMode",
    "Flux3VAE",
    "build_flux3_vae",
    "check_vae_mode",
    "validate_vae_mode",
]

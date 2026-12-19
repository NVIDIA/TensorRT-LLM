# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vendored ``gdp_conv_replay_kernels`` fallback package and immutable upstream lock metadata."""

from . import gdp_conv_replay_kernels

# Vendor lock for reproducing this tree from upstream before replacing it with an installed wheel.
UPSTREAM_REPO = "https://github.com/flashinfer-ai/flashinfer"
UPSTREAM_PR = 10771
UPSTREAM_COMMIT = "d7077c9ef"
LOCAL_CHANGES = (
    "Add NVIDIA SPDX headers and ruff formatting across all vendored modules.",
    "Add pyrefly TYPE_CHECKING attribute annotations and targeted pyrefly ignore comments.",
    "Set class-name profiler prefixes via set_name_prefix on the six CuTe DSL kernel classes.",
)

__all__ = [
    "LOCAL_CHANGES",
    "UPSTREAM_COMMIT",
    "UPSTREAM_PR",
    "UPSTREAM_REPO",
    "gdp_conv_replay_kernels",
]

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
    "Pending upstream (FlashInfer #10771 follow-up): bound the row-inverse loop in gdp_stages.py "
    "by source_rows to avoid out-of-bounds tTR_rAcc reads when 3 * T <= 16.",
    "Pending upstream (FlashInfer #10771 follow-up): scale silu_gate in gated_norm.py by 0.25 "
    "before rcp_approx to avoid FTZ underflow at extreme z near -88.",
    "Pending upstream (FlashInfer #10771 follow-up): evaluate negative-tail softplus via log1p in "
    "_ptx.py and gdp_stages.py to prevent underflow at extreme negative gate inputs.",
    "Pending upstream (FlashInfer #10771 follow-up): pass a non-owning seed view into cached "
    "launchers in op.py so callers can free rand_seed storage on cache teardown.",
    "Pending upstream (FlashInfer #10771 follow-up): accept SM107 (GR100) devices alongside "
    "SM100 and SM103 in host.py and op.py.",
)

__all__ = [
    "LOCAL_CHANGES",
    "UPSTREAM_COMMIT",
    "UPSTREAM_PR",
    "UPSTREAM_REPO",
    "gdp_conv_replay_kernels",
]

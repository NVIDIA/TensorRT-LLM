# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton GDP replay decode for SM90, against the contract of ``gdp_conv_replay_kernels``.

It exports the six symbols ``gdp_replay_state.get_gdp_replay_kernels`` requires, with the same
signatures, ring geometry and workspace layout as the vendored CuTe package, restricted to banked
history buffers and an FP32 checkpoint (``op.py``). ``get_gdp_replay_kernels((9, 0))`` returns it;
``resolve_gdp_replay_spec`` turns replay on for an sm_90 GPU only with
``TRTLLM_NEMOTRON_SHORTCUT_GDP_REPLAY_SM90=1``.
"""

from .gdp import gdp_replay
from .op import (
    DEFAULT_HIST_LAYOUT,
    HIST_LAYOUTS,
    conv_state_rows,
    gdp_conv_replay,
    gdp_gated_rmsnorm,
    hist_slots,
    ring_start_modulus,
    workspace_bytes,
)

__all__ = [
    "DEFAULT_HIST_LAYOUT",
    "HIST_LAYOUTS",
    "conv_state_rows",
    "gdp_conv_replay",
    "gdp_gated_rmsnorm",
    "gdp_replay",
    "hist_slots",
    "ring_start_modulus",
    "workspace_bytes",
]

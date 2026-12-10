# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake implementations of the catalog C++ GEMM operators (``cpp/tensorrt_llm/thop/visualGen/catalogGemmOps.cpp``).

Imported by the entries that call them, so the fakes exist before any of those ops is
traced (the callers run under torch.compile).
"""

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — loads libth_common (the vg_* C++ ops)


@torch.library.register_fake("vg_catalog::qkv_epi_fp8")
def _qkv_epi_fp8_fake(
    act, weight, act_sf, weight_sf, qkv_alpha, q_norm, k_norm, rope_tab, rope_idx, sm_scale, keep_v
):
    # (qkv8 [3, M, W] e4m3, scales [8] fp32, gemm [M, 3W] bf16).
    rows, columns = act.shape[0], weight.shape[0]
    return (
        act.new_empty((3, rows, columns // 3), dtype=torch.float8_e4m3fn),
        act.new_empty((8,), dtype=torch.float32),
        act.new_empty((rows, columns), dtype=torch.bfloat16),
    )


@torch.library.register_fake("vg_catalog::gate_up_swiglu_nvfp4")
def _gate_up_swiglu_nvfp4_fake(act, weight, act_sf, weight_sf, alpha, out_scale, out, out_sf):
    # Writes the caller's out / out_sf in place.
    return None

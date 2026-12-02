# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Copyright (c) 2025 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from FlashInfer flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_mxfp8_mxfp4_fc2_finalize.py
# (cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4) at d84335d8 (https://github.com/flashinfer-ai/flashinfer,
# Apache-2.0): trimmed to the heuristic or an explicit tile, no autotuning, caller-owned out; the weight
# scales are read from TensorRT-LLM's 128x4-swizzled tensor (sf128x4_config.py). The kernel class is
# FlashInfer's, unmodified.
"""fc2 down GEMM + routing-weight scatter into the BF16 output (SM12x MXFP8 x MXFP4 MoE).

``fc2_finalize`` is FlashInfer's ``cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4(..., tune=False, out=out)`` on
TensorRT-LLM's stored ``w2_weight_scale`` (128x4-swizzled UE8M0, read in place): FlashInfer's kernel class
compiled with ``weight_sf_cfg`` of its config. ``fi_weight_sf=True`` (tests only) calls FlashInfer's op on
its own (E, K/128, 4 * rows) scale layout.
"""

import cutlass.cute as cute
import torch
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import (
    kernel_moe_mxfp8_mxfp4_fc2_finalize as _fi_k,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_mxfp4_fc2_finalize as _fi_op

from . import sf128x4
from .sf128x4_config import weight_sf_cfg

BK = _fi_op.BK
select_tile = _fi_op.select_tile

#: (n, k, tile, enable_pdl, grid_x, sm) -> (epi config, tile, compiled kernel)
_COMPILED: dict = {}


def fc2_finalize(
    a_q,
    a_scale,
    b_q,
    b_scale,
    m_indptr,
    src_token,
    pair_scales,
    num_tokens: int,
    *,
    out: torch.Tensor,
    tile=None,
    enable_pdl: bool = False,
    fi_weight_sf: bool = False,
):
    """out[src_token[row]] += pair_scales[row] * (a_q[row] @ W2[expert(row)]^T) for every routed row, into the
    caller's zeroed BF16 ``out`` [num_tokens, n]. ``b_scale``: TensorRT-LLM's ``w2_weight_scale``."""
    if fi_weight_sf:
        return _fi_op.cute_dsl_sm12x_fc2_finalize_mxfp8_mxfp4(
            a_q,
            a_scale,
            b_q,
            b_scale,
            m_indptr,
            src_token,
            pair_scales,
            num_tokens,
            tile=tile,
            tune=False,
            enable_pdl=enable_pdl,
            out=out,
        )
    num_experts, n, k = int(b_q.shape[0]), int(b_q.shape[1]), int(b_q.shape[2]) * 2
    _fi_op._check_a_scale_granularity(a_scale, k)
    b_scale = sf128x4.weight_sf_operand(b_scale, num_experts, n, k)
    props = torch.cuda.get_device_properties(a_q.device)
    grid_x, sm_version = props.multi_processor_count, f"sm_{props.major}{props.minor}"
    if tile is None:
        tile = select_tile(
            total_rows=int(a_q.shape[0]), n=n, num_experts=num_experts, num_sms=grid_x
        )
    if (
        out.shape != (num_tokens, n)
        or out.dtype is not torch.bfloat16
        or out.device != a_q.device
        or not out.is_contiguous()
    ):
        raise ValueError("out does not match the FC2 output contract")
    key = (n, k, tuple(tile), enable_pdl, grid_x, sm_version)
    hit = _COMPILED.get(key)
    op = None
    if hit is None:
        op = _fi_op.CuteDslSm120GroupedMxfp8Mxfp4Fc2FinalizeOp(
            n, k, tuple(tile), _fi_op.DEFAULT_EPI, enable_pdl
        )
        epi_cfg, tile_cfg = op.cfg.epi, op.cfg.TILE
    else:
        epi_cfg, tile_cfg, _ = hit
    args = _fi_k.make_args(
        a_q,
        a_scale,
        b_q,
        b_scale,
        out,
        src_token.to(torch.int32),
        pair_scales.to(torch.float32),
        m_indptr.to(torch.int32),
        epi_cfg,
        tile_cfg,
    )
    if hit is None:
        compiled = cute.compile(
            _fi_k.CuteDslSm120MoeMxfp8Mxfp4Fc2Finalize(weight_sf_cfg(op.cfg), grid_x), *args
        )
        hit = (epi_cfg, tile_cfg, compiled)
        _COMPILED[key] = hit
    hit[2](*args)
    return out

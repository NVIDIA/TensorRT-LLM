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
# Adapted from FlashInfer flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_mxfp8_q0_route_triton.py
# and _moe_utils/moe_route_meta.py (route_assign_decode_kernel) at d84335d8
# (https://github.com/flashinfer-ai/flashinfer, Apache-2.0): takes GLOBAL expert ids (rank-local remap
# in the route kernels) and zero-fills the caller's q1/sf1/out buffer inside the decode route-assign
# kernel; trimmed to the caller's own workspace and <= 1024 experts per rank. The workspace, the MXFP8
# q0 scatter kernel and the prefill route kernels are FlashInfer's, imported unmodified.
"""Triton MXFP8 q0 followed by route scatter, from global expert ids."""

import torch
import triton
import triton.language as tl
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_mxfp8_q0_route_triton as _fi_route
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_route_meta import (
    count_routes_kernel,
    prefix_cursor_kernel,
    route_assign_kernel,
)
from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_utils.sm12x_blockscaled_layout import (
    SF_M_ALIGN,
    UE8M0_PACK_NUM,
)
from flashinfer.utils import ceil_div

# FlashInfer's workspace (the layout dsv4_fused_router_route writes as well), unmodified.
Mxfp8Q0RouteWorkspace = _fi_route.Mxfp8Q0RouteWorkspace
make_mxfp8_q0_route_workspace = _fi_route.make_mxfp8_q0_route_workspace

TILE_K = _fi_route.TILE_K
BLOCK_K = _fi_route.BLOCK_K
DIRECT_BLOCK_K = _fi_route.DIRECT_BLOCK_K
DECODE_BLOCK_N = _fi_route.DECODE_BLOCK_N
DECODE_ZERO_BLOCK = 1024  # int64 words zero-filled per route-assign program (8 KiB)
MAX_EXPERTS = _fi_route.PREFILL_FUSED_PREFIX_MAX_EXPERTS


@triton.jit
def route_assign_decode_kernel(
    topk_ids,
    topk_weights,
    offsets,
    token_map,
    token_weights,
    dst_rows,
    scale_dst_rows,
    scale_out,
    total_pairs: tl.constexpr,
    top_k: tl.constexpr,
    num_experts: tl.constexpr,
    scale_align: tl.constexpr,
    block_n: tl.constexpr,
    total_scale: tl.constexpr,
    padded_rows: tl.constexpr,
    s_som: tl.constexpr,
    s_sok: tl.constexpr,
    expert_offset: tl.constexpr,
    zero_ptr,
    zero_numel: tl.constexpr,
    zero_block: tl.constexpr,
):
    """``topk_ids`` hold GLOBAL expert ids: an id in [expert_offset, expert_offset + num_experts) is
    local expert id - expert_offset, anything else is unrouted (-1). The grid also zero-fills
    ``zero_ptr[0:zero_numel]`` (caller-owned output buffers), ``zero_block`` per program."""
    pid = tl.program_id(0)
    offs = tl.arange(0, block_n)
    zoffs = pid * zero_block + tl.arange(0, zero_block)
    tl.store(
        zero_ptr + zoffs,
        tl.zeros((zero_block,), dtype=zero_ptr.dtype.element_ty),
        mask=zoffs < zero_numel,
    )
    # Unrouted pairs take no row (FlashInfer moe_route_meta's module docstring).
    experts = tl.load(topk_ids + offs, mask=offs < total_pairs, other=-1)
    experts = experts - expert_offset
    experts = tl.where((offs < total_pairs) & (experts >= 0) & (experts < num_experts), experts, -1)
    routed = experts >= 0
    flat = pid * block_n + offs
    k_block = flat // padded_rows
    scale_row = flat - k_block * padded_rows
    tl.store(scale_out + k_block * s_som + scale_row * s_sok, 0, mask=flat < total_scale)
    expert_prefix = tl.sum(tl.where(routed & (experts < pid), 1, 0), 0)
    tl.store(offsets + pid, expert_prefix, mask=pid < num_experts)
    tl.store(offsets + num_experts, tl.sum(tl.where(routed, 1, 0), 0), mask=pid == 0)
    is_pair = pid < total_pairs
    pair_expert = tl.load(topk_ids + pid, mask=is_pair, other=-1)
    pair_expert = pair_expert - expert_offset
    pair_expert = tl.where(
        is_pair & (pair_expert >= 0) & (pair_expert < num_experts), pair_expert, -1
    )
    pair_routed = pair_expert >= 0
    expert_begin = tl.sum(tl.where(routed & (experts < pair_expert), 1, 0), 0)
    rank = tl.sum(tl.where(routed & (experts == pair_expert) & (offs < pid), 1, 0), 0)
    routed_row = expert_begin + rank
    scale_begin = (expert_begin + pair_expert * (scale_align - 1)) & -scale_align
    token_idx = pid // top_k
    tl.store(token_map + routed_row, token_idx, mask=pair_routed)
    tl.store(
        token_weights + routed_row,
        tl.load(topk_weights + pid, mask=pair_routed, other=0.0),
        mask=pair_routed,
    )
    tl.store(dst_rows + pid, tl.where(pair_routed, routed_row, -1), mask=is_pair)
    tl.store(
        scale_dst_rows + pid,
        tl.where(pair_routed, scale_begin + rank, -1),
        mask=is_pair,
    )


def _q0_scatter(x, workspace, top_k, num_k_blocks, enable_pdl):
    num_tokens, hidden_size = x.shape
    _fi_route._mxfp8_q0_route_direct_kernel[(num_tokens, ceil_div(hidden_size, DIRECT_BLOCK_K))](
        x,
        workspace.dst_rows,
        workspace.scale_dst_rows,
        workspace.q_out,
        workspace.scale_out,
        hidden_size,
        top_k,
        TILE_K,
        DIRECT_BLOCK_K,
        UE8M0_PACK_NUM,
        num_k_blocks,
        x.stride(0),
        x.stride(1),
        workspace.q_out.stride(0),
        workspace.q_out.stride(1),
        workspace.scale_out.stride(0),
        workspace.scale_out.stride(1),
        use_gdc=enable_pdl,
        launch_pdl=False,
        num_warps=4,
    )


def mxfp8_q0_route_triton(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    *,
    workspace: Mxfp8Q0RouteWorkspace,
    expert_offset: int,
    zero_buf: torch.Tensor,
    enable_pdl: bool = False,
):
    """Route (token, slot) pairs to this rank's experts and scatter their MXFP8 q0 rows.

    ``topk_ids`` are GLOBAL expert ids; this rank owns [expert_offset, expert_offset + num_experts),
    other ids are unrouted. ``zero_buf`` (contiguous, 8-byte aligned and sized) is zero-filled before
    any later op of the chain runs (at <= DECODE_BLOCK_N pairs inside the route-assign kernel).
    Returns (offsets, token_map, token_weights, q_out, scale_out) of ``workspace``.
    """
    _fi_route._validate(x, topk_ids, topk_weights, num_experts)
    if num_experts > MAX_EXPERTS:
        raise ValueError(f"at most {MAX_EXPERTS} experts per rank, got {num_experts}")
    if not (
        zero_buf.is_contiguous()
        and (zero_buf.numel() * zero_buf.element_size()) % 8 == 0
        and zero_buf.data_ptr() % 8 == 0
    ):
        raise ValueError("zero_buf must be contiguous with an 8-byte aligned start and size")
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    top_k = topk_ids.shape[1]
    total_pairs = x.shape[0] * top_k
    num_k_blocks = ceil_div(x.shape[1], BLOCK_K)
    zero_view = zero_buf.view(-1).view(torch.uint8).view(torch.int64)
    if total_pairs <= DECODE_BLOCK_N:
        total_scale = num_k_blocks * workspace.scale_out.shape[1]
        zero_numel = zero_view.numel()
        decode_grid = max(
            num_experts,
            total_pairs,
            ceil_div(total_scale, DECODE_BLOCK_N),
            ceil_div(zero_numel, DECODE_ZERO_BLOCK),
        )
        route_assign_decode_kernel[(decode_grid,)](
            topk_ids,
            topk_weights,
            workspace.offsets,
            workspace.token_map,
            workspace.token_weights,
            workspace.dst_rows,
            workspace.scale_dst_rows,
            workspace.scale_out,
            total_pairs,
            top_k,
            num_experts,
            SF_M_ALIGN,
            DECODE_BLOCK_N,
            total_scale,
            workspace.scale_out.shape[1],
            workspace.scale_out.stride(0),
            workspace.scale_out.stride(1),
            int(expert_offset),
            zero_view,
            zero_numel,
            DECODE_ZERO_BLOCK,
        )
    else:
        zero_view.zero_()
        local = topk_ids - int(expert_offset)
        topk_ids = torch.where(
            (local >= 0) & (local < num_experts), local, torch.full_like(local, -1)
        ).contiguous()
        block_n = 256
        workspace.scale_out.zero_()
        workspace.counts.zero_()
        count_routes_kernel[(ceil_div(total_pairs, block_n),)](
            topk_ids, workspace.counts, total_pairs, block_n, num_warps=4
        )
        prefix_cursor_kernel[(1,)](
            workspace.counts,
            workspace.offsets,
            workspace.expert_cursor,
            num_experts,
            triton.next_power_of_2(num_experts),
            num_warps=8,
        )
        route_assign_kernel[(ceil_div(total_pairs, block_n),)](
            topk_ids,
            topk_weights,
            workspace.offsets,
            workspace.expert_cursor,
            workspace.token_map,
            workspace.token_weights,
            workspace.dst_rows,
            workspace.scale_dst_rows,
            total_pairs,
            top_k,
            SF_M_ALIGN,
            block_n,
        )
    _q0_scatter(x, workspace, top_k, num_k_blocks, enable_pdl)
    _fi_route._record_workspace_stream(workspace)
    return (
        workspace.offsets,
        workspace.token_map,
        workspace.token_weights,
        workspace.q_out,
        workspace.scale_out,
    )

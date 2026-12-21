# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Non-fused top-level infrastructure for GDN prefill, gating, and state reset.

Houses Triton utility kernels, shared per-iteration prefill scratch buffers,
and layout/index helpers for GDN layers.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.gdn_metadata import InforwardSnapshotSplit
from tensorrt_llm._torch.modules.fla.utils import tensor_cache
from tensorrt_llm._torch.modules.mamba.mamba2_mixer import _cached_arange

# TLLM_PWCG_NVTX_PROBE=1 brackets the eager GDN op body in an NVTX range.
_GDN_NVTX_PROBE = os.environ.get("TLLM_PWCG_NVTX_PROBE", "0") == "1"


def _prefill_cu_seqlens_cpu(seq_lens: torch.Tensor, num_prefills: int) -> torch.Tensor:
    """Return a host copy of the prefill offsets in ``Mamba2Metadata.query_start_loc``."""
    cu_seqlens = torch.zeros(num_prefills + 1, dtype=torch.int64)
    cu_seqlens[1:] = torch.cumsum(seq_lens[:num_prefills], dim=0)
    return cu_seqlens


@tensor_cache
def _prefill_query_start_loc(query_start_loc: torch.Tensor, num_prefill: int) -> torch.Tensor:
    """Return a cached prefix view of ``query_start_loc`` for FLA chunk metadata."""
    return query_start_loc[: num_prefill + 1]


def _mixed_scan_prefill_layout(
    num_prefill: int, scan_state_indices: torch.Tensor, scan_cu_seqlens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the prefill-only prefix of a mixed scan layout."""
    return scan_state_indices[:num_prefill], _prefill_query_start_loc(scan_cu_seqlens, num_prefill)


def _inforward_split_conv_states(
    conv_states: torch.Tensor,
    window: torch.Tensor,
    split: InforwardSnapshotSplit,
    stage_conv: torch.Tensor,
) -> None:
    """Swap convolution states for split requests after prefill convolution.

    Stages the prompt-end convolution window and writes the snapshot-point window
    into the live slots.
    """
    stage_conv.index_copy_(0, split.stage_rows, conv_states.index_select(0, split.tail_slots))
    conv_states.index_copy_(
        0,
        split.tail_slots,
        window.view(split.k, conv_states.shape[-1], -1)
        .transpose(1, 2)
        .contiguous()
        .to(conv_states.dtype),
    )


@triton.jit
def _reset_gdn_states_all_layers_kernel(
    ssm_states,
    conv_states,
    state_indices,
    has_initial_states,
    ssm_layer_stride,
    ssm_slot_stride,
    conv_layer_stride,
    conv_slot_stride,
    NUM_CACHE_LINES: tl.constexpr,
    SSM_STATE_SIZE: tl.constexpr,
    CONV_STATE_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Clear SSM and convolution slots for all local GDN layers in one launch."""
    request_idx = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    offsets = tl.program_id(2) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    state_idx = tl.load(state_indices + request_idx).to(tl.int64)
    needs_reset = ~tl.load(has_initial_states + request_idx).to(tl.int1)
    valid_state = (state_idx >= 0) & (state_idx < NUM_CACHE_LINES)
    ssm_base = layer * ssm_layer_stride.to(tl.int64) + state_idx * ssm_slot_stride.to(tl.int64)
    conv_base = layer * conv_layer_stride.to(tl.int64) + state_idx * conv_slot_stride.to(tl.int64)
    tl.store(
        ssm_states + ssm_base + offsets,
        0.0,
        mask=needs_reset & valid_state & (offsets < SSM_STATE_SIZE),
    )
    tl.store(
        conv_states + conv_base + offsets,
        0.0,
        mask=needs_reset & valid_state & (offsets < CONV_STATE_SIZE),
    )


def _reset_gdn_states_all_layers(
    ssm_states: torch.Tensor,
    conv_states: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial_states: torch.Tensor,
) -> None:
    """Zero slots in ``state_indices`` that lack an initial state across all layers.

    ``ssm_states`` has shape ``[layers, slots, heads, head_dim, d_state]`` and
    ``conv_states`` has shape ``[layers, slots, conv_dim, d_conv - 1]``. Both may
    be strided along the layer and slot dimensions while keeping each slot
    contiguous.
    """
    num_requests = state_indices.shape[0]
    if num_requests == 0:
        return
    num_layers = ssm_states.shape[0]
    assert conv_states.shape[0] == num_layers, (ssm_states.shape, conv_states.shape)
    assert ssm_states.shape[1] == conv_states.shape[1], (ssm_states.shape, conv_states.shape)
    assert ssm_states[0, 0].is_contiguous() and conv_states[0, 0].is_contiguous()
    ssm_state_size = ssm_states[0, 0].numel()
    conv_state_size = conv_states[0, 0].numel()
    block_size = 1024
    grid = (
        num_requests,
        num_layers,
        triton.cdiv(max(ssm_state_size, conv_state_size), block_size),
    )
    _reset_gdn_states_all_layers_kernel[grid](
        ssm_states,
        conv_states,
        state_indices,
        has_initial_states,
        ssm_states.stride(0),
        ssm_states.stride(1),
        conv_states.stride(0),
        conv_states.stride(1),
        ssm_states.shape[1],
        ssm_state_size,
        conv_state_size,
        block_size,
    )


class _PackedPostConv(tuple):
    """Packed ``(q3, k3, v3, g2, beta2)`` views over prefill post-conv scratch.

    Shares storage with the ``[1, T, ...]`` views written by ``fused_gdn_post_conv``
    for ``chunk_gated_delta_rule_indexed_direct``.
    """


class _GdnPrefillScratch:
    """Shared eager GDN prefill scratch buffers reused across layers of one step.

    Flat per-device buffers grow on demand and cache shape-keyed views so
    sequential GDN layers avoid repeated allocator round trips.
    """

    def __init__(self) -> None:
        self._bufs: dict = {}
        self._views: dict = {}

    def _flat(self, key, numel: int, dtype: torch.dtype, device) -> torch.Tensor:
        buf = self._bufs.get(key)
        if buf is None or buf.numel() < numel:
            buf = torch.empty(numel, dtype=dtype, device=device)
            self._bufs[key] = buf
            self._views.clear()
        return buf

    def conv_input(
        self, conv_dim: int, num_tokens: int, dtype: torch.dtype, device
    ) -> torch.Tensor:
        """Return a ``[conv_dim, num_tokens]`` scratch view for transposed conv input."""
        key = ("conv", conv_dim, num_tokens, dtype, device)
        view = self._views.get(key)
        if view is None:
            buf = self._flat(("conv", device, dtype), conv_dim * num_tokens, dtype, device)
            view = buf[: conv_dim * num_tokens].view(conv_dim, num_tokens)
            self._views[key] = view
        return view

    def conv_out(self, conv_dim: int, num_tokens: int, dtype: torch.dtype, device) -> torch.Tensor:
        """Return a ``[num_tokens, conv_dim]`` scratch view for token-major conv output."""
        key = ("convout", conv_dim, num_tokens, dtype, device)
        view = self._views.get(key)
        if view is None:
            buf = self._flat(("convout", device, dtype), conv_dim * num_tokens, dtype, device)
            view = buf[: conv_dim * num_tokens].view(num_tokens, conv_dim)
            self._views[key] = view
        return view

    def post_conv(
        self,
        num_tokens: int,
        num_k_heads: int,
        head_k_dim: int,
        num_v_heads: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device,
        beta_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(q, k, v, g, beta)`` scratch views matching ``fused_gdn_post_conv``."""
        key = (
            "post",
            num_tokens,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
            dtype,
            beta_dtype,
            device,
        )
        views = self._views.get(key)
        if views is None:
            nk = num_tokens * num_k_heads * head_k_dim
            nv = num_tokens * num_v_heads * head_v_dim
            ng = num_tokens * num_v_heads
            q = self._flat(("q", device, dtype), nk, dtype, device)[:nk].view(
                1, num_tokens, num_k_heads, head_k_dim
            )
            k = self._flat(("k", device, dtype), nk, dtype, device)[:nk].view(
                1, num_tokens, num_k_heads, head_k_dim
            )
            v = self._flat(("v", device, dtype), nv, dtype, device)[:nv].view(
                1, num_tokens, num_v_heads, head_v_dim
            )
            g = self._flat(("g", device), ng, torch.float32, device)[:ng].view(
                1, num_tokens, num_v_heads
            )
            beta = self._flat(("beta", device, beta_dtype), ng, beta_dtype, device)[:ng]
            beta = beta.view(1, num_tokens, num_v_heads)
            views = (q, k, v, g, beta)
            self._views[key] = views
            self._views[("packed",) + key[1:]] = _PackedPostConv(t.squeeze(0) for t in views)
        return views

    def log_gate(self, num_tokens: int, num_v_heads: int, device) -> torch.Tensor:
        """Return a ``[1, num_tokens, num_v_heads]`` FP32 buffer for unused log-space gates."""
        key = ("glog", num_tokens, num_v_heads, device)
        view = self._views.get(key)
        if view is None:
            n = num_tokens * num_v_heads
            buf = self._flat(("glog", device), n, torch.float32, device)
            view = buf[:n].view(1, num_tokens, num_v_heads)
            self._views[key] = view
        return view

    def post_conv_packed(
        self,
        num_tokens: int,
        num_k_heads: int,
        head_k_dim: int,
        num_v_heads: int,
        head_v_dim: int,
        dtype: torch.dtype,
        device,
        beta_dtype: torch.dtype = torch.float32,
    ) -> Optional[_PackedPostConv]:
        """Return the ``_PackedPostConv`` views for a prior ``post_conv`` call."""
        return self._views.get(
            (
                "packed",
                num_tokens,
                num_k_heads,
                head_k_dim,
                num_v_heads,
                head_v_dim,
                dtype,
                beta_dtype,
                device,
            )
        )


_gdn_prefill_scratch = _GdnPrefillScratch()


def _prefill_scratch() -> _GdnPrefillScratch:
    """Return shared prefill scratch, or a fresh capture-local instance under CUDA graph capture."""
    if torch.cuda.is_current_stream_capturing():
        return _GdnPrefillScratch()
    return _gdn_prefill_scratch


@triton.jit
def fused_gdn_gating_kernel(
    g,
    A_log,
    a,
    dt_bias,
    stride_a_row,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    """Compute ``g = -exp(A_log) * softplus(a + dt_bias)`` over row-strided ``a``."""
    i_b, i_d = tl.program_id(0).to(tl.int64), tl.program_id(1)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
    off_a = i_b * stride_a_row + head_off
    off_g = i_b * NUM_HEADS + head_off
    mask = head_off < NUM_HEADS
    blk_A_log = tl.load(A_log + head_off, mask=mask)
    blk_a = tl.load(a + off_a, mask=mask)
    blk_bias = tl.load(dt_bias + head_off, mask=mask)
    x = blk_a.to(tl.float32) + blk_bias.to(tl.float32)
    softplus_x = tl.where(beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x)
    blk_g = -tl.exp(blk_A_log.to(tl.float32)) * softplus_x
    tl.store(g + off_g, blk_g.to(g.dtype.element_ty), mask=mask)


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> torch.Tensor:
    """Launch ``fused_gdn_gating_kernel`` and return FP32 log-space gates."""
    batch, num_heads = a.shape
    grid = (batch, triton.cdiv(num_heads, 8))
    g = torch.empty(batch, num_heads, dtype=torch.float32, device=a.device)
    fused_gdn_gating_kernel[grid](
        g, A_log, a, dt_bias, a.stride(0), num_heads, beta, threshold, 8, num_warps=1
    )
    return g


def _verify_intermediate_state_indices(
    kv_cache_manager, num_decodes: int, device: torch.device
) -> torch.Tensor:
    """Return a view of ``arange(num_decodes)`` for verify intermediate state writes."""
    indices = kv_cache_manager.intermediate_state_indices
    if indices is None or indices.shape[0] < num_decodes:
        indices = _cached_arange(
            max(kv_cache_manager.get_max_resource_count(), num_decodes), device
        )
    return indices[:num_decodes]


def _verify_conv_launch(num_decodes: int, conv_dim: int) -> tuple[Optional[int], Optional[int]]:
    """Return ``(BLOCK_N, num_warps)`` for the verify conv1d update kernel."""
    programs = num_decodes * triton.cdiv(conv_dim, 128)
    if num_decodes >= 24 and programs <= 1024:
        return 64, 4
    if num_decodes >= 12 and programs <= 1024:
        return 64, 2
    return None, None

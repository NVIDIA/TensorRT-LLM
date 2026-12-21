# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#
# Adapted from: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/mamba/ops/mamba_ssm.py
# SPDX-FileCopyrightText: Copyright contributors to the sglang project
#
# Copyright (c) 2024, Tri Dao, Albert Gu.
# Adapted from https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/selective_state_update.py

from typing import Any, Callable, Optional

import torch
import triton
import triton.language as tl
from flashinfer.mamba import selective_state_update as selective_state_update_fi

from tensorrt_llm._torch.modules.mamba import PAD_SLOT_ID
from tensorrt_llm._utils import get_sm_version

from .replay_metadata import Mamba2VerifyMode
from .replay_selective_state_update import replay_selective_state_update
from .softplus import softplus


@triton.heuristics(
    {"HAS_DT_BIAS": lambda args: args["dt_bias_ptr"] is not None})
@triton.heuristics({"HAS_D": lambda args: args["D_ptr"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["z_ptr"] is not None})
@triton.heuristics({
    "HAS_STATE_BATCH_INDICES":
    lambda args: args["state_batch_indices_ptr"] is not None
})
@triton.heuristics(
    {"BLOCK_SIZE_DSTATE": lambda args: triton.next_power_of_2(args["dstate"])})
@triton.heuristics({
    "CACHE_INTERMEDIATE_STATES":
    lambda args: args["intermediate_states_buffer"] is not None
})
@triton.heuristics({
    "HAS_EAGLE_TREE_CUSTOM_ATTN_MASK":
    lambda args: args["retrieve_parent_token_ptr"] is not None
})
@triton.heuristics({
    "HAS_INTERMEDIATE_STATE_INDICES":
    lambda args: args["intermediate_state_indices_ptr"] is not None
})
@triton.jit()
def _selective_scan_update_kernel(
    # Pointers to matrices
    state_ptr,
    x_ptr,
    dt_ptr,
    dt_bias_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    z_ptr,
    out_ptr,
    state_batch_indices_ptr,
    pad_slot_id,
    intermediate_states_buffer,
    cache_steps,
    retrieve_parent_token_ptr,
    intermediate_state_indices_ptr,
    # Matrix dimensions
    batch,
    T,
    nheads,
    dim,
    dstate,
    nheads_ngroups_ratio,
    # Strides
    stride_state_batch,
    stride_state_head,
    stride_state_dim,
    stride_state_dstate,
    stride_x_batch,
    stride_x_T,
    stride_x_head,
    stride_x_dim,
    stride_dt_batch,
    stride_dt_T,
    stride_dt_head,
    stride_dt_dim,
    stride_dt_bias_head,
    stride_dt_bias_dim,
    stride_A_head,
    stride_A_dim,
    stride_A_dstate,
    stride_B_batch,
    stride_B_T,
    stride_B_group,
    stride_B_dstate,
    stride_C_batch,
    stride_C_T,
    stride_C_group,
    stride_C_dstate,
    stride_D_head,
    stride_D_dim,
    stride_z_batch,
    stride_z_T,
    stride_z_head,
    stride_z_dim,
    stride_out_batch,
    stride_out_T,
    stride_out_head,
    stride_out_dim,
    stride_retrieve_parent_token_batch,
    stride_retrieve_parent_token_T,
    # Meta-parameters
    DT_SOFTPLUS: tl.constexpr,
    TIE_HDIM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_STATE_BATCH_INDICES: tl.constexpr,
    DISABLE_STATE_UPDATE: tl.constexpr,
    CACHE_INTERMEDIATE_STATES: tl.constexpr,
    HAS_EAGLE_TREE_CUSTOM_ATTN_MASK: tl.constexpr,
    HAS_INTERMEDIATE_STATE_INDICES: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
):
    pid_m = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1)
    pid_h = tl.program_id(axis=2)

    # If HAS_STATE_BATCH_INDICES is true, then the ssm state's batch coordinate
    # is taken from the state_batch_indices_ptr Otherwise, the state coordinate
    # is the same as the batch id.
    if HAS_STATE_BATCH_INDICES:
        state_batch_indices_ptr += pid_b
        state_batch_idx = tl.load(state_batch_indices_ptr).to(tl.int64)
        state_ptr += state_batch_idx * stride_state_batch + pid_h * stride_state_head
    else:
        state_ptr += pid_b * stride_state_batch + pid_h * stride_state_head

    x_ptr += pid_b * stride_x_batch + pid_h * stride_x_head
    dt_ptr += pid_b * stride_dt_batch + pid_h * stride_dt_head
    if HAS_DT_BIAS:
        dt_bias_ptr += pid_h * stride_dt_bias_head
    A_ptr += pid_h * stride_A_head
    B_ptr += pid_b * stride_B_batch + (pid_h //
                                       nheads_ngroups_ratio) * stride_B_group
    C_ptr += pid_b * stride_C_batch + (pid_h //
                                       nheads_ngroups_ratio) * stride_C_group
    if HAS_Z:
        z_ptr += pid_b * stride_z_batch + pid_h * stride_z_head
    out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_DSTATE)
    state_ptrs = state_ptr + (offs_m[:, None] * stride_state_dim +
                              offs_n[None, :] * stride_state_dstate)

    mask = (offs_m[:, None] < dim) & (offs_n[None, :] < dstate)
    if HAS_STATE_BATCH_INDICES:
        mask &= state_batch_idx != pad_slot_id
    state = tl.load(state_ptrs, mask=mask, other=0.0).to(tl.float32)

    if HAS_DT_BIAS:
        dt_bias_ptrs = dt_bias_ptr + offs_m * stride_dt_bias_dim
    if HAS_D:
        D_ptr += pid_h * stride_D_head
        D_ptrs = D_ptr + offs_m * stride_D_dim
    A_ptrs = A_ptr + offs_m[:, None] * stride_A_dim + offs_n[
        None, :] * stride_A_dstate

    cache_idx = -1
    if CACHE_INTERMEDIATE_STATES:
        if HAS_INTERMEDIATE_STATE_INDICES:
            intermediate_state_idx = tl.load(intermediate_state_indices_ptr +
                                             pid_b).to(tl.int64)
            cache_idx = intermediate_state_idx
        elif HAS_STATE_BATCH_INDICES:
            cache_idx = state_batch_idx
        else:
            cache_idx = pid_b

    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_wait()

    current_step_idx = 0
    for _ in range(T):
        if HAS_EAGLE_TREE_CUSTOM_ATTN_MASK:
            if current_step_idx != 0 and cache_idx >= 0:
                parent_ptr = (retrieve_parent_token_ptr +
                              pid_b * stride_retrieve_parent_token_batch +
                              current_step_idx * stride_retrieve_parent_token_T)
                parent_step_idx = tl.load(parent_ptr).to(tl.int32)

                if parent_step_idx >= 0 and parent_step_idx < T:
                    step_offset = parent_step_idx * nheads * dim * dstate
                    cache_ptr = (
                        intermediate_states_buffer +
                        cache_idx * cache_steps * nheads * dim * dstate +
                        step_offset + pid_h * dim * dstate +
                        offs_m[:, None] * dstate + offs_n[None, :])
                    state = tl.load(cache_ptr, mask=mask,
                                    other=0.0).to(tl.float32)

        x_ptrs = x_ptr + offs_m * stride_x_dim
        dt_ptrs = dt_ptr + offs_m * stride_dt_dim
        B_ptrs = B_ptr + offs_n * stride_B_dstate
        C_ptrs = C_ptr + offs_n * stride_C_dstate
        if HAS_Z:
            z_ptrs = z_ptr + offs_m * stride_z_dim
        out_ptrs = out_ptr + offs_m * stride_out_dim

        x = tl.load(x_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        if not TIE_HDIM:
            dt = tl.load(dt_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
            if HAS_DT_BIAS:
                dt += tl.load(dt_bias_ptrs, mask=offs_m < dim,
                              other=0.0).to(tl.float32)
            if DT_SOFTPLUS:
                dt = softplus(dt)
            A = tl.load(
                A_ptrs,
                mask=(offs_m[:, None] < dim) & (offs_n[None, :] < dstate),
                other=0.0,
            ).to(tl.float32)
            dA = tl.exp(A * dt[:, None])
        else:
            dt = tl.load(dt_ptr).to(tl.float32)
            if HAS_DT_BIAS:
                dt += tl.load(dt_bias_ptr).to(tl.float32)
            if DT_SOFTPLUS:
                dt = softplus(dt)
            A = tl.load(A_ptr).to(tl.float32)
            dA = tl.exp(A * dt)  # scalar, not a matrix

        B = tl.load(B_ptrs, mask=offs_n < dstate, other=0.0).to(tl.float32)
        C = tl.load(C_ptrs, mask=offs_n < dstate, other=0.0).to(tl.float32)
        if HAS_D:
            D = tl.load(D_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)
        if HAS_Z:
            z = tl.load(z_ptrs, mask=offs_m < dim, other=0.0).to(tl.float32)

        dB = B[None, :] * dt[:, None] if not TIE_HDIM else B * dt
        state = state * dA + dB * x[:, None]

        if CACHE_INTERMEDIATE_STATES:
            if HAS_STATE_BATCH_INDICES:
                if state_batch_idx != pad_slot_id:
                    cache_ptr_base = (
                        intermediate_states_buffer +
                        cache_idx * cache_steps * nheads * dim * dstate +
                        current_step_idx * nheads * dim * dstate +
                        pid_h * dim * dstate)
                    cache_ptrs = cache_ptr_base + (offs_m[:, None] * dstate +
                                                   offs_n[None, :])
                    tl.store(cache_ptrs,
                             state.to(cache_ptrs.dtype.element_ty),
                             mask=mask)

        out = tl.sum(state * C[None, :], axis=1)
        if HAS_D:
            out += x * D
        if HAS_Z:
            out *= z * tl.sigmoid(z)
        tl.store(out_ptrs, out, mask=offs_m < dim)

        current_step_idx += 1

        x_ptr += stride_x_T
        dt_ptr += stride_dt_T
        B_ptr += stride_B_T
        C_ptr += stride_C_T
        out_ptr += stride_out_T
        if HAS_Z:
            z_ptr += stride_z_T

    if not DISABLE_STATE_UPDATE:
        tl.store(state_ptrs, state.to(state_ptrs.dtype.element_ty), mask=mask)


def selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=PAD_SLOT_ID,
    out=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    cache_steps=None,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
    launch_with_pdl=False,
):
    """
    Argument:
        state: (batch, dim, dstate) or (batch, nheads, dim, dstate)
        x: (batch, dim) or (batch, nheads, dim) for single-token or (batch, T, nheads, dim) for multi-token
        dt: (batch, dim) or (batch, nheads, dim)
        A: (dim, dstate) or (nheads, dim, dstate)
        B: (batch, dstate) or (batch, ngroups, dstate) for single-token or (batch, T, ngroups, dstate) for multi-token
        C: (batch, dstate) or (batch, ngroups, dstate)
        D: (dim,) or (nheads, dim)
        z: (batch, dim) or (batch, nheads, dim)
        dt_bias: (dim,) or (nheads, dim)
        pad_slot_id: int
            if cache_indices is passed, lets the kernel identify padded
            entries that will not be processed,
            for example: cache_indices = [pad_slot_id, 1, 20, pad_slot_id]
            in this case, the kernel will not process entries at
            indices 0 and 3
        out: Preallocated ssm output tensor. Assume same shape as x.
             In-place updated.
        disable_state_update: If True, don't write back to state (for speculative verify)
        intermediate_states_buffer: Buffer to cache intermediate states
        cache_steps: Total number of steps in the buffer
        retrieve_parent_token: (batch, T) tensor of parent token indices for EAGLE tree attention
        intermediate_state_indices: (batch,) tensor of indices for intermediate_states_buffer operations.
            If provided, uses these indices instead of state_batch_indices for the buffer.
        launch_with_pdl: If True, launch with Programmatic Dependent Launch.
            Requires all inputs other than x, B, and C to already be available.
            Allows addressing math and state loading to overlap with the prior kernel.
            Ignored on hardware that doesn't support PDL (sm < 90).
    """
    # PDL needs sm >= 90.
    if get_sm_version() < 90:
        launch_with_pdl = False

    if state.dim() == 3:
        state = state.unsqueeze(1)
    if x.dim() == 2:
        x = x.unsqueeze(1)
    if x.dim() == 3:
        x = x.unsqueeze(1)
    if dt.dim() == 2:
        dt = dt.unsqueeze(1)
    if dt.dim() == 3:
        dt = dt.unsqueeze(1)
    if A.dim() == 2:
        A = A.unsqueeze(0)
    if B.dim() == 2:
        B = B.unsqueeze(1)
    if B.dim() == 3:
        B = B.unsqueeze(1)
    if C.dim() == 2:
        C = C.unsqueeze(1)
    if C.dim() == 3:
        C = C.unsqueeze(1)
    if D is not None and D.dim() == 1:
        D = D.unsqueeze(0)
    if z is not None:
        if z.dim() == 2:
            z = z.unsqueeze(1)
        if z.dim() == 3:
            z = z.unsqueeze(1)
    if dt_bias is not None and dt_bias.dim() == 1:
        dt_bias = dt_bias.unsqueeze(0)
    if out.dim() == 2:
        out = out.unsqueeze(1)
    if out.dim() == 3:
        out = out.unsqueeze(1)

    _, nheads, dim, dstate = state.shape
    batch, T, _, _ = x.shape

    assert x.shape == (batch, T, nheads, dim)
    assert dt.shape == x.shape
    assert A.shape == (nheads, dim, dstate)
    ngroups = B.shape[2]
    assert nheads % ngroups == 0, "nheads must be divisible by ngroups"
    assert B.shape == (batch, T, ngroups, dstate)
    assert C.shape == B.shape
    if D is not None:
        assert D.shape == (nheads, dim)
    if z is not None:
        assert z.shape == x.shape
    if dt_bias is not None:
        assert dt_bias.shape == (nheads, dim)
    if state_batch_indices is not None:
        assert state_batch_indices.shape == (batch, )
    assert out.shape == x.shape

    grid = lambda META: (triton.cdiv(dim, META["BLOCK_SIZE_M"]), batch, nheads)
    z_strides = ((z.stride(0), z.stride(1), z.stride(2),
                  z.stride(3)) if z is not None else (0, 0, 0, 0))
    # We don't want autotune since it will overwrite the state
    # We instead tune by hand.
    BLOCK_SIZE_M, num_warps = ((32, 4) if dstate <= 16 else
                               ((16, 4) if dstate <= 32 else
                                ((8, 4) if dstate <= 64 else
                                 ((4, 4) if dstate <= 128 else ((4, 8))))))
    tie_hdim = (A.stride(-1) == 0 and A.stride(-2) == 0 and dt.stride(-1) == 0
                and dt_bias.stride(-1) == 0)

    retrieve_parent_token_strides = ((retrieve_parent_token.stride(0),
                                      retrieve_parent_token.stride(1))
                                     if retrieve_parent_token is not None else
                                     (0, 0))

    with torch.cuda.device(x.device.index):
        _selective_scan_update_kernel[grid](
            state,
            x,
            dt,
            dt_bias,
            A,
            B,
            C,
            D,
            z,
            out,
            state_batch_indices,
            pad_slot_id,
            intermediate_states_buffer,
            cache_steps if cache_steps is not None else 0,
            retrieve_parent_token,
            intermediate_state_indices,
            batch,
            T,
            nheads,
            dim,
            dstate,
            nheads // ngroups,
            state.stride(0),
            state.stride(1),
            state.stride(2),
            state.stride(3),
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            dt.stride(0),
            dt.stride(1),
            dt.stride(2),
            dt.stride(3),
            *(dt_bias.stride(0),
              dt_bias.stride(1)) if dt_bias is not None else 0,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            B.stride(3),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            C.stride(3),
            *(D.stride(0), D.stride(1)) if D is not None else 0,
            z_strides[0],
            z_strides[1],
            z_strides[2],
            z_strides[3],
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            retrieve_parent_token_strides[0],
            retrieve_parent_token_strides[1],
            dt_softplus,
            tie_hdim,
            BLOCK_SIZE_M,
            DISABLE_STATE_UPDATE=disable_state_update,
            LAUNCH_WITH_PDL=launch_with_pdl,
            num_warps=num_warps,
            launch_pdl=launch_with_pdl,
        )


def selective_state_update_mtp_ssm_cache_trtllm(
    state,
    x,
    dt,
    A,
    B,
    C,
    out,
    intermediate_states_buffer,
    cache_steps,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    pad_slot_id=PAD_SLOT_ID,
    disable_state_update=True,
    retrieve_parent_token=None,
    intermediate_state_indices=None,
):
    """
    Selective State Update with MTP SSM State Cache (TRT-LLM integrated CUDA kernel).

    Processes multi-token SSM updates and caches intermediate SSM states at each
    time step. Supports tree-based speculative decoding (e.g. EAGLE) via the
    retrieve_parent_token argument: at each step t > 0, the kernel restores the
    SSM state from the intermediate cache entry indicated by the parent token
    index, enabling non-linear (tree-structured) draft token verification.

    Calls torch.ops.trtllm.mamba2_mtp_ssm_cache_update which is compiled as
    part of TensorRT-LLM's th_common shared library.

    Argument:
        state: (cache_size, nheads, head_dim, ssm_dim), with contiguous
            inner dimensions and optionally padded, vector-aligned slots.
        x: (batch, cache_steps, nheads, head_dim)
        dt: (batch, cache_steps, nheads, head_dim) strided
        A: (nheads, head_dim, ssm_dim) strided
        B: (batch, cache_steps, ngroups, ssm_dim)
        C: (batch, cache_steps, ngroups, ssm_dim)
        out: (batch, cache_steps, nheads, head_dim)
        intermediate_states_buffer: (batch, cache_steps, nheads, head_dim, ssm_dim)
        cache_steps: int, number of time steps to process
        D: (nheads, head_dim) optional
        z: (batch, cache_steps, nheads, head_dim) optional
        dt_bias: (nheads, head_dim) optional
        dt_softplus: bool
        state_batch_indices: (batch,) int32 optional
        pad_slot_id: int
        disable_state_update: bool, if True don't write updated state back
        retrieve_parent_token: (batch, cache_steps) int32 optional
        intermediate_state_indices: (batch,) int32 optional
    """
    torch.ops.trtllm.mamba2_mtp_ssm_cache_update(
        state,
        x,
        dt,
        A,
        B,
        C,
        out,
        intermediate_states_buffer,
        D,
        z,
        dt_bias,
        dt_softplus,
        state_batch_indices,
        intermediate_state_indices,
        retrieve_parent_token,
        cache_steps,
        pad_slot_id,
        disable_state_update,
    )
    return out, intermediate_states_buffer


@torch.library.custom_op("trtllm::flashinfer_selective_state_update",
                         mutates_args=("state", "out"),
                         device_types="cuda")
def _flashinfer_selective_state_update_op(
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        out: torch.Tensor,
        dt_bias: Optional[torch.Tensor] = None,
        dt_softplus: bool = False,
        state_batch_indices: Optional[torch.Tensor] = None,
        rand_seed: Optional[torch.Tensor] = None,
        philox_rounds: int = 10) -> None:
    # Opaque wrapper for the torch.compile path: flashinfer resolves its JIT
    # module inside the Python call (torch.cuda.device_count() and friends),
    # which dynamo cannot trace; the resulting graph break sits inside the
    # decoder-layer loop, so dynamo skips the whole forward frame and the
    # piecewise backend then fails on child frames that carry no
    # input_ids/inputs_embeds placeholder.
    # Contract notes: the op is void (remove_copy_for_mutates_args indexes
    # every getitem user into the inplace_info map, so a real return value
    # would KeyError at index 0), and `out` must be a plain intermediate,
    # not a view of the caller's preallocated buffer (mutable view args are
    # not handled by the rewrite).
    if rand_seed is not None:
        selective_state_update_fi(state,
                                  x,
                                  dt,
                                  A,
                                  B,
                                  C,
                                  D,
                                  z=None,
                                  dt_bias=dt_bias,
                                  dt_softplus=dt_softplus,
                                  state_batch_indices=state_batch_indices,
                                  out=out,
                                  rand_seed=rand_seed,
                                  philox_rounds=philox_rounds)
    else:
        selective_state_update_fi(state,
                                  x,
                                  dt,
                                  A,
                                  B,
                                  C,
                                  D,
                                  z=None,
                                  dt_bias=dt_bias,
                                  dt_softplus=dt_softplus,
                                  state_batch_indices=state_batch_indices,
                                  out=out)


@_flashinfer_selective_state_update_op.register_fake
def _(state,
      x,
      dt,
      A,
      B,
      C,
      D,
      out,
      dt_bias=None,
      dt_softplus=False,
      state_batch_indices=None,
      rand_seed=None,
      philox_rounds=10) -> None:
    return None


def _advance_philox_seed(rand_seed: Optional[torch.Tensor]) -> torch.Tensor:
    """Increment and return a (1,) view of the persistent Philox seed buffer."""
    if rand_seed is None:
        raise RuntimeError("Mamba SSM stochastic rounding is enabled but the "
                           "rand_seed buffer was not allocated; check that the "
                           "cache manager receives "
                           "mamba_ssm_stochastic_rounding=True.")
    rand_seed.add_(1)
    return rand_seed[:1]


def decode_selective_state_update(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    *,
    dt_bias: Optional[torch.Tensor],
    dt_softplus: bool,
    state_batch_indices: torch.Tensor,
    out: torch.Tensor,
    use_flashinfer: bool,
    selective_state_update_func: Callable[..., Any],
    use_stochastic_rounding: bool = False,
    rand_seed: Optional[torch.Tensor] = None,
    philox_rounds: int = 10,
    is_compiling: Optional[bool] = None,
) -> None:
    """Run single-token Mamba2 decode SSM state update.

    Routes compiled FlashInfer calls through ``trtllm::flashinfer_selective_state_update``
    and eager or Triton calls through ``selective_state_update_func``.

    Args:
        state: SSM state pool of shape ``(num_slots, nheads, dim, dstate)``, updated in place.
        x: Input activation of shape ``(batch, nheads, dim)``.
        dt: Time-step tensor of shape ``(batch, nheads, dim)``.
        A: Decay matrix of shape ``(nheads, dim, dstate)``.
        B: Input projection of shape ``(batch, ngroups, dstate)``.
        C: Output projection of shape ``(batch, ngroups, dstate)``.
        D: Skip-connection weight of shape ``(nheads, dim)``.
        dt_bias: Optional time-step bias of shape ``(nheads, dim)``.
        dt_softplus: Apply softplus to ``dt`` when ``True``.
        state_batch_indices: Slot index tensor of shape ``(batch,)`` with int32/int64 dtype.
        out: Output buffer of shape ``(batch, nheads, dim)``, written in place.
        use_flashinfer: Whether ``selective_state_update_func`` is the FlashInfer kernel.
        selective_state_update_func: Eager single-step SSU kernel callable.
        use_stochastic_rounding: Enable Philox stochastic rounding for low-precision state updates.
        rand_seed: Persistent int32/int64 Philox seed buffer required when stochastic rounding is on.
        philox_rounds: Number of Philox RNG rounds.
        is_compiling: Optional override for ``torch.compiler.is_compiling()``.
    """
    seed_view = (_advance_philox_seed(rand_seed)
                 if use_stochastic_rounding else None)
    compiling = (torch.compiler.is_compiling()
                 if is_compiling is None else is_compiling)
    if use_flashinfer and compiling:
        # Route through the opaque custom op; `out` is a fresh intermediate
        # copied into the preallocated view so the op has no mutable view args.
        ssu_out = torch.empty_like(x)
        torch.ops.trtllm.flashinfer_selective_state_update(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            ssu_out,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            rand_seed=seed_view,
            philox_rounds=philox_rounds,
        )
        out.copy_(ssu_out)
        return
    if seed_view is not None:
        selective_state_update_func(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            z=None,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            out=out,
            rand_seed=seed_view,
            philox_rounds=philox_rounds,
        )
    else:
        selective_state_update_func(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            z=None,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            out=out,
        )


def verify_selective_state_update(
    verify_mode: Mamba2VerifyMode,
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    *,
    dt_bias: Optional[torch.Tensor],
    dt_softplus: bool,
    state_batch_indices: torch.Tensor,
    out: torch.Tensor,
    selective_state_update_func: Callable[..., Any],
    use_mtp_custom_op: bool = False,
    use_stochastic_rounding: bool = False,
    rand_seed: Optional[torch.Tensor] = None,
    philox_rounds: int = 10,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    cache_steps: int = 1,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    is_dyn_tree: bool = False,
    retrieve_parent_token: Optional[torch.Tensor] = None,
    layer_cache: Any = None,
    replay_batch_indices: Optional[torch.Tensor] = None,
    replay_n_writes: Optional[torch.Tensor] = None,
    replay_work_items: Optional[torch.Tensor] = None,
) -> None:
    """Run multi-token Mamba2 speculative verify SSM state update.

    Selects the replay kernel, MTP CUDA custom op, dynamic-tree Triton kernel,
    or linear verify kernel according to ``verify_mode`` and runtime flags.

    Args:
        verify_mode: Speculative verification mode (``REPLAY`` or ``INTERMEDIATE``).
        state: SSM state pool of shape ``(num_slots, nheads, dim, dstate)``.
        x: Input activation of shape ``(batch, T, nheads, dim)``.
        dt: Time-step tensor of shape ``(batch, T, nheads, dim)``.
        A: Decay matrix of shape ``(nheads, dim, dstate)``.
        B: Input projection of shape ``(batch, T, ngroups, dstate)``.
        C: Output projection of shape ``(batch, T, ngroups, dstate)``.
        D: Skip-connection weight of shape ``(nheads, dim)``.
        dt_bias: Optional time-step bias of shape ``(nheads, dim)``.
        dt_softplus: Apply softplus to ``dt`` when ``True``.
        state_batch_indices: Slot index tensor of shape ``(batch,)`` with int32/int64 dtype.
        out: Output buffer of shape ``(batch, T, nheads, dim)``, written in place.
        selective_state_update_func: Default linear-verify SSU kernel callable.
        use_mtp_custom_op: Use the TRT-LLM CUDA MTP custom op when stochastic rounding is off.
        use_stochastic_rounding: Enable Philox stochastic rounding for low-precision state updates.
        rand_seed: Persistent int32/int64 Philox seed buffer required when stochastic rounding is on.
        philox_rounds: Number of Philox RNG rounds.
        intermediate_states_buffer: Per-step state cache required in ``INTERMEDIATE`` mode.
        cache_steps: Number of speculative steps cached per request in ``INTERMEDIATE`` mode.
        intermediate_state_indices: Slot mapping for ``intermediate_states_buffer``.
        is_dyn_tree: Use dynamic-tree parent restoration in ``INTERMEDIATE`` mode.
        retrieve_parent_token: Parent-token index tensor of shape ``(batch, T)`` for tree verify.
        layer_cache: Replay layer cache holding prior step history for ``REPLAY`` mode.
        replay_batch_indices: Replay slot indices required in ``REPLAY`` mode.
        replay_n_writes: Active write-item count tensor required in ``REPLAY`` mode.
        replay_work_items: Packed replay work-item table required in ``REPLAY`` mode.

    Raises:
        ValueError: If ``verify_mode`` is unsupported or required mode buffers are missing.
        NotImplementedError: If dynamic-tree verification is combined with replay or
            stochastic rounding.
    """
    if is_dyn_tree and use_stochastic_rounding:
        raise NotImplementedError(
            "Dynamic-tree Mamba verify does not support stochastic "
            "rounding because the native Triton kernel lacks Philox "
            "seed support.")

    if verify_mode is Mamba2VerifyMode.REPLAY:
        if is_dyn_tree or retrieve_parent_token is not None:
            raise NotImplementedError(
                "Dynamic-tree Mamba verify is not supported with "
                "the replay SSM-cache path.")
        if use_stochastic_rounding:
            seed_view = _advance_philox_seed(rand_seed)
            replay_selective_state_update(
                state,
                layer_cache.old_x,
                layer_cache.old_B,
                layer_cache.old_dt,
                layer_cache.old_dA_cumsum,
                layer_cache.cache_buf_idx,
                layer_cache.prev_num_accepted_tokens,
                x,
                dt,
                A,
                B,
                C,
                D=D,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
                state_batch_indices=state_batch_indices,
                replay_batch_indices=replay_batch_indices,
                out=out,
                n_writes=replay_n_writes,
                replay_work_items=replay_work_items,
                launch_with_pdl=True,
                rand_seed=seed_view,
                philox_rounds=philox_rounds,
            )
        else:
            replay_selective_state_update(
                state,
                layer_cache.old_x,
                layer_cache.old_B,
                layer_cache.old_dt,
                layer_cache.old_dA_cumsum,
                layer_cache.cache_buf_idx,
                layer_cache.prev_num_accepted_tokens,
                x,
                dt,
                A,
                B,
                C,
                D=D,
                dt_bias=dt_bias,
                dt_softplus=dt_softplus,
                state_batch_indices=state_batch_indices,
                replay_batch_indices=replay_batch_indices,
                out=out,
                n_writes=replay_n_writes,
                replay_work_items=replay_work_items,
                launch_with_pdl=True,
            )
        return

    if verify_mode is not Mamba2VerifyMode.INTERMEDIATE:
        raise ValueError(f"Unsupported Mamba2VerifyMode: {verify_mode!r}")

    if intermediate_states_buffer is None:
        raise ValueError(
            "Mamba2VerifyMode.INTERMEDIATE requires intermediate_states_buffer")
    if is_dyn_tree and retrieve_parent_token is None:
        raise ValueError(
            "Dynamic-tree Mamba verify requires retrieve_parent_token")

    # CUDA custom op, Triton kernel, and flashinfer need contiguous inputs.
    x = x.contiguous()
    B = B.contiguous()
    C = C.contiguous()

    if use_mtp_custom_op and not use_stochastic_rounding:
        selective_state_update_mtp_ssm_cache_trtllm(
            state,
            x,
            dt,
            A,
            B,
            C,
            out,
            intermediate_states_buffer,
            cache_steps,
            D=D,
            z=None,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            disable_state_update=True,
            intermediate_state_indices=intermediate_state_indices,
            retrieve_parent_token=retrieve_parent_token,
        )
        return

    if is_dyn_tree:
        # FlashInfer SSU cannot restore tree-parent states; route to native Triton.
        selective_state_update(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            z=None,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            out=out,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            cache_steps=cache_steps,
            intermediate_state_indices=intermediate_state_indices,
            retrieve_parent_token=retrieve_parent_token,
        )
        return

    if use_stochastic_rounding:
        seed_view = _advance_philox_seed(rand_seed)
        selective_state_update_func(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            z=None,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            out=out,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            cache_steps=cache_steps,
            intermediate_state_indices=intermediate_state_indices,
            rand_seed=seed_view,
            philox_rounds=philox_rounds,
        )
    else:
        selective_state_update_func(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            z=None,
            dt_bias=dt_bias,
            dt_softplus=dt_softplus,
            state_batch_indices=state_batch_indices,
            out=out,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            cache_steps=cache_steps,
            intermediate_state_indices=intermediate_state_indices,
        )

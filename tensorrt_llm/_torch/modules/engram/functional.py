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
"""Fused DeepSeek-V4.1 Engram gating, after the separate WKV GEMM, and decode history scatter."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ...flashinfer_utils import get_env_enable_pdl

_SM103_SUPPORTED_CACHE: dict[int, bool] = {}


@torch._dynamo.assume_constant_result
def _probe_engram_sm103_supported(device_index: int) -> bool:
    cached = _SM103_SUPPORTED_CACHE.get(device_index)
    if cached is not None:
        return cached
    op = getattr(torch.ops.trtllm, "engram_sm103_supported", None)
    if op is None:
        supported = False
    else:
        with torch.cuda.device(device_index):
            supported = bool(op())
    _SM103_SUPPORTED_CACHE[device_index] = supported
    return supported


def engram_sm103_supported(device: torch.device | int | None = None) -> bool:
    """Cached probe for whether SM103 Engram CUDA kernels are available on ``device``."""
    if not torch.cuda.is_available():
        return False
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    else:
        dev_idx = int(device)
    return _probe_engram_sm103_supported(dev_idx)


@triton.jit
def _engram_gate_kernel(
    hidden_ptr,
    kv_ptr,
    query_weight_ptr,
    key_weight_ptr,
    output_ptr,
    hidden_stride_t,
    hidden_stride_h,
    hidden_stride_d,
    kv_stride_t,
    kv_stride_d,
    query_stride_h,
    query_stride_d,
    key_stride_h,
    key_stride_d,
    EPS: tl.constexpr,
    HC: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    PRECOMPUTED_WEIGHT: tl.constexpr = False,
):
    if PRECOMPUTED_WEIGHT:
        row = tl.program_id(0).to(tl.int64)
        token, head = row // HC, row % HC
    else:
        token = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
    dim = tl.arange(0, BLOCK)
    valid = dim < DIM
    hidden = tl.load(
        hidden_ptr + token * hidden_stride_t + head * hidden_stride_h + dim * hidden_stride_d,
        valid,
        other=0.0,
    ).to(tl.float32)
    key = tl.load(
        kv_ptr + token * kv_stride_t + (head * DIM + dim) * kv_stride_d,
        valid,
        other=0.0,
    ).to(tl.float32)
    query_weight = tl.load(
        query_weight_ptr + head * query_stride_h + dim * query_stride_d, valid, other=0.0
    ).to(tl.float32)
    if PRECOMPUTED_WEIGHT:
        weight = query_weight
    else:
        key_weight = tl.load(
            key_weight_ptr + head * key_stride_h + dim * key_stride_d, valid, other=0.0
        ).to(tl.float32)
        weight = query_weight * key_weight
    hidden_rstd = tl.rsqrt(tl.sum(hidden * hidden, 0) / DIM + EPS)
    key_rstd = tl.rsqrt(tl.sum(key * key, 0) / DIM + EPS)
    dot = tl.sum(hidden * weight * key, 0) * (hidden_rstd * key_rstd) * DIM**-0.5
    # copysign retains the clamp floor at zero, including negative zero.
    signed_root = libdevice.copysign(tl.sqrt(tl.maximum(tl.abs(dot), 1.0e-6)), dot)
    gate = tl.sigmoid(signed_root)
    value = tl.load(
        kv_ptr + token * kv_stride_t + (HC * DIM + dim) * kv_stride_d,
        valid,
        other=0.0,
    ).to(tl.float32)
    output = gate * value
    if ADD_RESIDUAL:
        output = hidden + output
    tl.store(output_ptr + (token * HC + head) * DIM + dim, output, valid)


def _launch_triton_engram_gate(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    output: torch.Tensor,
    eps: float,
    add_residual: bool,
    norm_weight_product: torch.Tensor | None,
) -> None:
    tokens, hc, dim = hidden_states.shape
    use_precomputed = (
        norm_weight_product is not None
        and add_residual
        and (hc, dim) == (4, 5120)
        and hidden_states.dtype == kv.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and kv.is_contiguous()
        and norm_weight_product.is_contiguous()
        and torch.cuda.get_device_capability(hidden_states.device) in ((10, 3), (10, 7))
    )
    # Keep SM107's original reduction layout when using the cached product.
    use_four_warps = use_precomputed and torch.cuda.get_device_capability(hidden_states.device) == (
        10,
        3,
    )
    gate_weight = norm_weight_product if use_precomputed else query_weight
    launch_options = {"maxnreg": 96} if use_four_warps else {}
    _engram_gate_kernel[(tokens * hc,) if use_precomputed else (tokens, hc)](
        hidden_states,
        kv,
        gate_weight,
        key_weight,
        output,
        *hidden_states.stride(),
        *kv.stride(),
        *gate_weight.stride(),
        *key_weight.stride(),
        EPS=eps,
        HC=hc,
        DIM=dim,
        BLOCK=triton.next_power_of_2(dim),
        ADD_RESIDUAL=add_residual,
        PRECOMPUTED_WEIGHT=use_precomputed,
        num_warps=4 if use_four_warps or dim < 4096 else 8,
        enable_fp_fusion=False,
        **launch_options,
    )


_engram_gate_dispatch_lib = torch.library.Library("trtllm", "FRAGMENT")
_engram_gate_dispatch_lib.define(
    "engram_gate_sm103_dispatch("
    "Tensor(a) hidden, Tensor kv, Tensor weight_prod, Tensor query_weight, Tensor key_weight, "
    "Tensor(a!) output, float eps, bool add_residual, bool use_pdl) -> ()"
)


def _engram_gate_sm103_dispatch_cuda(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    weight_prod: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    output: torch.Tensor,
    eps: float,
    add_residual: bool,
    use_pdl: bool,
) -> None:
    h_ptr = hidden.data_ptr()
    k_ptr = kv.data_ptr()
    w_ptr = weight_prod.data_ptr()
    o_ptr = output.data_ptr()
    nbytes = hidden.nbytes
    exact_inplace = o_ptr == h_ptr
    partial_overlap = (not exact_inplace) and (o_ptr < h_ptr + nbytes and h_ptr < o_ptr + nbytes)
    aligned = ((h_ptr | k_ptr | o_ptr) & 31) == 0 and (w_ptr & 15) == 0
    if aligned and not partial_overlap:
        torch.ops.trtllm.engram_gate_sm103(
            hidden,
            kv,
            weight_prod,
            output,
            eps,
            add_residual,
            use_pdl,
        )
        return
    if partial_overlap:
        tmp = torch.empty_like(output)
        _launch_triton_engram_gate(
            hidden, kv, query_weight, key_weight, tmp, eps, add_residual, weight_prod
        )
        output.copy_(tmp)
        return
    _launch_triton_engram_gate(
        hidden, kv, query_weight, key_weight, output, eps, add_residual, weight_prod
    )


@torch.library.register_fake("trtllm::engram_gate_sm103_dispatch")
def _engram_gate_sm103_dispatch_meta(
    hidden: torch.Tensor,
    kv: torch.Tensor,
    weight_prod: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    output: torch.Tensor,
    eps: float,
    add_residual: bool,
    use_pdl: bool,
) -> None:
    return None


_engram_gate_dispatch_lib.impl(
    "engram_gate_sm103_dispatch", _engram_gate_sm103_dispatch_cuda, "CUDA"
)


def engram_gate(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    *,
    add_residual: bool = False,
    norm_weight_product: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the keys-first Engram gate in one GPU kernel.

    Args:
        hidden_states: BF16, FP16 or FP32 residual streams, shape ``[T, HC, D]``.
        kv: WKV output, shape ``[T, (HC + 1) * D]``; keys precede the shared value.
        query_weight: Per-stream query RMSNorm weights, shape ``[HC, D]``.
        key_weight: Per-stream key RMSNorm weights, shape ``[HC, D]``.
        eps: The checkpoint's RMSNorm epsilon.
        add_residual: Add the residual in FP32 before casting; otherwise return the delta.
        norm_weight_product: Optional cached FP32 query/key product, shape ``[HC, D]``.
            Refresh after weight changes. Used only for contiguous BF16 SM103/SM107 residuals.
        out: Optional contiguous ``[T, HC, D]`` CUDA destination in the residual dtype, which
            may be ``hidden_states``: each program loads its whole row before it stores it.

    Returns:
        Contiguous ``[T, HC, D]`` in the residual dtype, with a PyTorch CPU fallback.
    """
    if hidden_states.ndim != 3:
        raise ValueError("Engram hidden states must have shape [T, HC, D]")
    tokens, hc, dim = hidden_states.shape
    if hc <= 0 or dim <= 0 or dim > 65536:
        raise ValueError("Engram requires positive HC and D, with D <= 65536")
    if kv.shape != (tokens, (hc + 1) * dim):
        raise ValueError("Engram WKV output must have shape [T, (HC + 1) * D]")
    if query_weight.shape != (hc, dim) or key_weight.shape != (hc, dim):
        raise ValueError("Engram norm weights must have shape [HC, D]")
    tensors = (hidden_states, kv, query_weight, key_weight)
    if any(tensor.device != hidden_states.device for tensor in tensors):
        raise ValueError("Engram gate tensors must be on the same device")
    if any(
        tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32) for tensor in tensors
    ):
        raise ValueError("Engram gate tensors must be BF16, FP16 or FP32")
    if eps <= 0:
        raise ValueError("Engram RMSNorm epsilon must be positive")
    if norm_weight_product is not None and (
        norm_weight_product.shape != (hc, dim)
        or norm_weight_product.dtype != torch.float32
        or norm_weight_product.device != hidden_states.device
    ):
        raise ValueError("Engram norm weight product must be FP32 [HC, D] on the input device")

    if not hidden_states.is_cuda:
        hidden = hidden_states.float()
        keys = kv[:, : hc * dim].float().unflatten(-1, (hc, dim))
        weight = query_weight.float() * key_weight.float()
        rstd = torch.rsqrt(hidden.square().mean(-1) + eps) * torch.rsqrt(
            keys.square().mean(-1) + eps
        )
        dot = (hidden * weight * keys).sum(-1) * rstd * dim**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        output = gate.unsqueeze(-1) * kv[:, hc * dim :].float().unsqueeze(-2)
        if add_residual:
            output = hidden + output
        return output.to(hidden_states.dtype)

    if (
        out is not None
        and out.shape == (tokens, hc, dim)
        and out.dtype == hidden_states.dtype
        and out.device == hidden_states.device
        and out.is_contiguous()
    ):
        output = out
    else:
        output = torch.empty(
            (tokens, hc, dim), dtype=hidden_states.dtype, device=hidden_states.device
        )
    if tokens == 0:
        return output
    if (
        engram_sm103_supported()
        and norm_weight_product is not None
        and add_residual
        and hc == 4
        and dim == 5120
        and hidden_states.dtype == kv.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
        and kv.is_contiguous()
        and norm_weight_product.is_contiguous()
    ):
        torch.ops.trtllm.engram_gate_sm103_dispatch(
            hidden_states,
            kv,
            norm_weight_product,
            query_weight,
            key_weight,
            output,
            eps,
            add_residual,
            get_env_enable_pdl(),
        )
        return output
    _launch_triton_engram_gate(
        hidden_states,
        kv,
        query_weight,
        key_weight,
        output,
        eps,
        add_residual,
        norm_weight_product,
    )
    return output


@triton.jit(do_not_specialize=["num_tokens"])
def _history_scatter_kernel(
    ids_ptr,
    positions_ptr,
    rows_ptr,
    mask_ptr,
    lookup_ptr,
    history_ptr,
    history_stride,
    history_columns,
    num_tokens,
    lookup_size,
    DEAD: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tokens = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = tokens < num_tokens
    ids = tl.load(ids_ptr + tokens, live, 0).to(tl.int64)
    if lookup_ptr is None:
        compressed = ids
    else:
        ids = tl.minimum(tl.maximum(ids, 0), lookup_size - 1)
        compressed = tl.load(lookup_ptr + ids, live, 0)
    if HAS_MASK:
        keep = tl.load(mask_ptr + tokens, live, 0) != 0
        compressed = tl.where(keep, compressed, DEAD)
    rows = tl.load(rows_ptr + tokens, live, 0).to(tl.int64)
    positions = tl.load(positions_ptr + tokens, live, 0).to(tl.int64)
    if history_ptr.dtype.element_ty == tl.int64:
        cell = (positions << 32) | (compressed.to(tl.int64) & 0xFFFFFFFF)
        tl.store(
            history_ptr + rows * history_stride + (positions & (history_columns - 1)),
            cell,
            live & (positions >= 0),
        )
    else:
        # Negative positions index from the end, as the Torch scatter does.
        positions = tl.where(positions < 0, positions + history_columns, positions)
        live = live & (positions >= 0) & (positions < history_columns)
        tl.store(history_ptr + rows * history_stride + positions, compressed.to(tl.int32), live)


def engram_history_scatter(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    rows: torch.Tensor,
    token_mask: torch.Tensor | None,
    lookup_table: torch.Tensor | None,
    history: torch.Tensor,
    dead: int,
) -> None:
    """Scatter IDs using the cell layout of EngramHashProvider._history.

    Args:
        input_ids: Raw token IDs, or compressed IDs when lookup_table is absent.
        position_ids: Absolute positions. Dense rows wrap negative indices from the end.
            Ring rows ignore negative positions.
        rows: History row for each token.
        token_mask: Optional mask that marks non-text tokens as dead.
        lookup_table: Optional contiguous mapping from raw to compressed IDs.
        history: Dense int32 rows or power-of-two int64 rows with absolute position tags.
        dead: ID for masked tokens.
    """
    num_tokens = input_ids.numel()
    if num_tokens == 0:
        return
    vectors = [input_ids, position_ids, rows] + ([token_mask] if token_mask is not None else [])
    if (
        history.dtype not in (torch.int32, torch.int64)
        or (history.dtype == torch.int64 and history.shape[1].bit_count() != 1)
        or history.stride(1) != 1
        or (lookup_table is not None and not lookup_table.is_contiguous())
        or any(v.numel() != num_tokens or not v.is_contiguous() for v in vectors)
    ):
        raise ValueError(
            "Engram history scatter requires contiguous vectors and dense int32 or power-of-two int64 rows"
        )
    block = 128
    _history_scatter_kernel[(triton.cdiv(num_tokens, block),)](
        input_ids,
        position_ids,
        rows,
        token_mask.view(torch.uint8) if token_mask is not None else input_ids,
        lookup_table,
        history,
        history.stride(0),
        history.shape[1],
        num_tokens,
        lookup_table.shape[0] if lookup_table is not None else 0,
        DEAD=dead,
        HAS_MASK=token_mask is not None,
        BLOCK=block,
        num_warps=4,
    )

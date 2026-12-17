# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' generation attention: the MSA v1 Q8KV4 sparse decode (`msa_v1_q8kv4`, from MiniMax-AI/MSA).

The kernel reads the NVFP4 KV pool in place (packed E2M1 K/V pages of 128 tokens and their E4M3 block scales, V's in
the 4x4 token-quad order of the cache writer) through the page table, the sequence lengths and the top-k pages the
select wrote (its token-major table, to which the plan is bound by address, so no copy runs), and writes the BF16
output directly, or its MXFP8 form for the o_proj (`try_decode_mxfp8`). It is built for two resident CTAs per SM
with a static wave-balanced schedule (item i of the batch-major order on CTA i % CTAs, the items past one wave spread
one per SM), the lean K / V dequantization and the lean MXFP8 epilogue; every option keeps the outputs bit for bit.
At 32 ranks the plan folds the low-row KV split into the kernel. `decode_options` holds these choices and
`configure` fixes them for the process.

A call outside the kernel's contract (anything but FP8 q, GQA 8 or 16, top-k 16, unit K/V dequantization scales,
contiguous operands, a plan built before capture) returns no result, and the caller runs the stock decode. Plans are
cached in the attention metadata's `fmha_plan_caches`, one per (batch, query length, metadata buffers, output
mode), so each captured batch size reuses the plan its eager warmup built.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from . import select as _select

PLAN_CACHE_KEY = "minimax_m31_dep_q8kv4_decode"
_PAGE = 128
_HEAD_DIM = 128
_TOPK = 16
_GQA_RATIOS = (8, 16)
_SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
# The ranks whose decode plan folds the low-row KV split into the kernel: each segment of a split item runs on a CTA
# of its own and the last one to arrive merges it. The cuts are those of the separate split and reduction, with the
# same bits and no reduction launch.
LOW_ROW_FOLD_WORLD_SIZES = (32,)

_logged: set = set()


def _log_once(key: str, message: str) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(f"[M3.1 DEP] Q8KV4 decode: {message}")


def decode_options(world_size: int):
    """The Q8KV4 decode build and schedule options of a deployment of `world_size` ranks."""
    from msa_v1_q8kv4.attention.decode.q8kv4 import DecodeBuildOptions

    return DecodeBuildOptions(
        ctas_per_sm=2,
        balance_static=True,
        low_row_fold_legacy=int(world_size) in LOW_ROW_FOLD_WORLD_SIZES,
        v_scale_layout="quad4",
        v_scale_direct=True,
        v_qmul_padded=True,
        k_token_rows=True,
        mxfp8_early_dependent_launch=True,
        mxfp8_lean_quant=True,
        early_o_release=True,
    )


# The process's options, fixed by configure() before the first plan.
_configured: list = []


def configure(world_size: int) -> None:
    """Fix this process's decode options for a deployment of `world_size` ranks; call before the first plan."""
    _configured[:] = [decode_options(world_size)]


def _new_wrapper():
    from msa_v1_q8kv4.attention.decode.q8kv4 import BatchDecodeWithPagedKVCacheWrapper

    if not _configured:
        raise RuntimeError(
            "the Q8KV4 decode options are not configured (attention.prepare runs configure)"
        )
    return BatchDecodeWithPagedKVCacheWrapper(options=_configured[0])


@dataclass
class _Plan:
    """One planned decode wrapper and the token-major top-k table it is bound to."""

    wrapper: object
    topk: torch.Tensor  # [batch * q_len, num_kv_heads, 16] int32


def _unit_scale(scale: torch.Tensor, cache: dict) -> Optional[bool]:
    """Whether a single-element dequantization scale is 1.0; None if unknown inside a capture. Read once per tensor on
    the host, outside capture, and remembered by address."""
    key = ("unit_scale", scale.data_ptr())
    if key not in cache:
        if torch.cuda.is_current_stream_capturing():
            return None
        cache[key] = scale.numel() == 1 and float(scale.reshape(-1)[0].item()) == 1.0
    return cache[key]


def _get_or_plan(
    cache: dict,
    *,
    topk_shape: Tuple[int, int, int],
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    decode_query_len: int,
    num_q_heads: int,
    num_kv_heads: int,
    sm_scale: float,
    output_mode: str,
    bound_topk: Optional[torch.Tensor],
) -> Optional[_Plan]:
    key = (
        "plan" if bound_topk is None else ("plan_bound", bound_topk.data_ptr()),
        int(block_table.shape[0]),
        int(block_table.shape[1]),
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        int(decode_query_len),
        num_q_heads,
        num_kv_heads,
        float(sm_scale),
        output_mode,
    )
    plan = cache.get(key)
    if plan is not None:
        return plan
    if torch.cuda.is_current_stream_capturing():
        _log_once(
            f"capture{key[1:3]}{key[5:]}",
            f"no plan for batch {key[1]} x {decode_query_len} queries before capture; this graph keeps the stock "
            "sparse decode.",
        )
        return None
    topk = (
        torch.full(topk_shape, -1, dtype=torch.int32, device=block_table.device)
        if bound_topk is None
        else bound_topk
    )
    wrapper = _new_wrapper()
    wrapper.plan(
        topk,
        block_table,
        seq_lens,
        q_len_per_req=int(decode_query_len),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        sm_scale=float(sm_scale),
        output_mode=output_mode,
    )
    plan = _Plan(wrapper=wrapper, topk=topk)
    cache[key] = plan
    _log_once(
        f"planned_{output_mode}",
        f"{output_mode} output, GQA {num_q_heads // num_kv_heads} (first plan batch {key[1]} x {decode_query_len} "
        "queries).",
    )
    return plan


@functools.lru_cache(maxsize=None)
def _device_supported(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) in _SUPPORTED_CAPABILITIES


# The wrapper's address and stride contract: Q and the BF16 output 16-byte aligned, K/V pages channel-contiguous with
# 32-byte aligned addresses and byte strides, scale pages packed below the page dimension with 16-byte aligned
# addresses and page strides, and K and V laid out alike.
_DATA_ALIGNMENT = 16
_CACHE_ALIGNMENT = 32


def _cache_layout_supported(t: torch.Tensor) -> bool:
    if t.stride(-1) != 1 or t.data_ptr() % _CACHE_ALIGNMENT:
        return False
    return all(
        size == 1 or (stride > 0 and stride * t.element_size() % _CACHE_ALIGNMENT == 0)
        for size, stride in zip(t.shape[:-1], t.stride()[:-1])
    )


def _scale_layout_supported(t: torch.Tensor) -> bool:
    if t.dim() < 2 or t.data_ptr() % _DATA_ALIGNMENT:
        return False
    packed = 1
    for size, stride in zip(reversed(t.shape[1:]), reversed(t.stride()[1:])):
        if size != 1 and stride != packed:
            return False
        packed *= size
    return t.stride(0) >= packed and t.stride(0) * t.element_size() % _DATA_ALIGNMENT == 0


def _layout_supported(
    q: torch.Tensor,
    output: torch.Tensor,
    k_paged: torch.Tensor,
    v_paged: torch.Tensor,
    k_block_scale: torch.Tensor,
    v_block_scale: torch.Tensor,
    output_mode: str,
) -> bool:
    """Whether the operands meet the wrapper's address and stride contract, so it runs rather than raises."""
    if q.data_ptr() % _DATA_ALIGNMENT:
        return False
    if output_mode == "bf16" and output.data_ptr() % _DATA_ALIGNMENT:
        return False
    if tuple(v_paged.shape) != tuple(k_paged.shape) or v_paged.stride() != k_paged.stride():
        return False
    if v_block_scale.stride() != k_block_scale.stride():
        return False
    if any(t.device != q.device for t in (output, k_paged, v_paged, k_block_scale, v_block_scale)):
        return False
    return (
        _cache_layout_supported(k_paged)
        and _cache_layout_supported(v_paged)
        and _scale_layout_supported(k_block_scale)
        and _scale_layout_supported(v_block_scale)
    )


def try_decode(
    q: torch.Tensor,
    k_paged: torch.Tensor,
    v_paged: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: float,
    output: torch.Tensor,
    decode_query_len: int,
    k_block_scale: Optional[torch.Tensor],
    v_block_scale: Optional[torch.Tensor],
    k_global_scale: Optional[torch.Tensor],
    v_global_scale: Optional[torch.Tensor],
    plan_cache: dict,
) -> bool:
    """Run the Q8KV4 decode when the call is inside its contract, writing `output`; True when it ran.

    Arguments follow the stock sparse decode:
      q: [total_q, num_heads, 128] float8_e4m3fn, contiguous.
      k_paged / v_paged: [num_pages, num_kv_heads, 128, 64] packed E2M1 (1-byte dtype).
      topk_idx: [num_kv_heads, total_q, 16] int32 logical pages (any strides), -1 padded, the request-local page last
        among the valid entries.
      block_table: [batch, max_pages] int32; seq_lens: [batch] int32 including this step's queries.
      output: [total_q, num_heads, 128] bfloat16, contiguous.
      k_block_scale / v_block_scale: [num_pages, num_kv_heads, 128, 8] E4M3 bytes, K token-major and V in 4x4
        token-quad order.
      k_global_scale / v_global_scale: single-element FP32 dequantization scales.
      plan_cache: the attention metadata's dict for this module's plans.
    """
    return (
        _decode(
            q,
            k_paged,
            v_paged,
            topk_idx,
            block_table,
            seq_lens,
            sm_scale=sm_scale,
            output=output,
            decode_query_len=decode_query_len,
            k_block_scale=k_block_scale,
            v_block_scale=v_block_scale,
            k_global_scale=k_global_scale,
            v_global_scale=v_global_scale,
            plan_cache=plan_cache,
            output_mode="bf16",
        )
        is not None
    )


def try_decode_mxfp8(
    q: torch.Tensor,
    k_paged: torch.Tensor,
    v_paged: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: float,
    output: torch.Tensor,
    decode_query_len: int,
    k_block_scale: Optional[torch.Tensor],
    v_block_scale: Optional[torch.Tensor],
    k_global_scale: Optional[torch.Tensor],
    v_global_scale: Optional[torch.Tensor],
    plan_cache: dict,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """try_decode with the output quantized to MXFP8: (data, scales), or None.

    `output` only describes the BF16 output the call replaces and is not written. `data` is
    [total_q, num_heads * 128] float8_e4m3fn and `scales` the 128x4-swizzled UE8M0 scales as a flat uint8 tensor:
    bitwise what `trtllm::mxfp8_quantize(output, True)` returns for the BF16 output, zero scale padding included.
    Both are the plan's own buffers, so they hold this call's result until the next call on the same plan (the next
    layer's decode).
    """
    plan = _decode(
        q,
        k_paged,
        v_paged,
        topk_idx,
        block_table,
        seq_lens,
        sm_scale=sm_scale,
        output=output,
        decode_query_len=decode_query_len,
        k_block_scale=k_block_scale,
        v_block_scale=v_block_scale,
        k_global_scale=k_global_scale,
        v_global_scale=v_global_scale,
        plan_cache=plan_cache,
        output_mode="mxfp8",
    )
    if plan is None:
        return None
    state = plan.wrapper._plan_state
    return state.out, state.out_scale


def _decode(
    q: torch.Tensor,
    k_paged: torch.Tensor,
    v_paged: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: float,
    output: torch.Tensor,
    decode_query_len: int,
    k_block_scale: Optional[torch.Tensor],
    v_block_scale: Optional[torch.Tensor],
    k_global_scale: Optional[torch.Tensor],
    v_global_scale: Optional[torch.Tensor],
    plan_cache: dict,
    output_mode: str,
) -> Optional[_Plan]:
    """Launch the decode in `output_mode` and return its plan, or None where it cannot run."""
    if any(t is None for t in (k_block_scale, v_block_scale, k_global_scale, v_global_scale)):
        return None
    if not _device_supported(q.device):
        return None
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = int(k_paged.shape[1])
    if (
        q.dtype != torch.float8_e4m3fn
        or head_dim != _HEAD_DIM
        or num_q_heads % num_kv_heads
        or num_q_heads // num_kv_heads not in _GQA_RATIOS
        or k_paged.dim() != 4
        or int(k_paged.shape[2]) != _PAGE
        or int(k_paged.shape[3]) != _HEAD_DIM // 2
        or k_paged.element_size() != 1
        or k_block_scale.element_size() != 1
        or tuple(topk_idx.shape) != (num_kv_heads, total_q, _TOPK)
        or topk_idx.dtype != torch.int32
        or output.dtype != torch.bfloat16
        or tuple(output.shape) != (total_q, num_q_heads, _HEAD_DIM)
        or not (q.is_contiguous() and output.is_contiguous())
        or not (block_table.is_contiguous() and seq_lens.is_contiguous())
        or block_table.dtype != torch.int32
        or seq_lens.dtype != torch.int32
        or total_q != int(block_table.shape[0]) * int(decode_query_len)
        or not _layout_supported(
            q, output, k_paged, v_paged, k_block_scale, v_block_scale, output_mode
        )
    ):
        return None
    unit_k = _unit_scale(k_global_scale, plan_cache)
    unit_v = _unit_scale(v_global_scale, plan_cache)
    if not (unit_k and unit_v):
        if unit_k is not None and unit_v is not None:
            _log_once("scales", "non-unit K/V dequantization scales; the stock sparse decode runs.")
        return None
    # The plan is bound to the select's persistent token-major table.
    bound = _select.registered_table(topk_idx.permute(1, 0, 2))
    plan = _get_or_plan(
        plan_cache,
        topk_shape=(total_q, num_kv_heads, _TOPK),
        block_table=block_table,
        seq_lens=seq_lens,
        decode_query_len=decode_query_len,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        sm_scale=sm_scale,
        output_mode=output_mode,
        bound_topk=bound,
    )
    if plan is None:
        return None
    if bound is None:
        plan.topk.copy_(topk_idx.permute(1, 0, 2))
    plan.wrapper.run(
        q,
        (k_paged.view(torch.uint8), v_paged.view(torch.uint8)),
        kv_cache_sf=(
            k_block_scale.view(torch.float8_e4m3fn),
            v_block_scale.view(torch.float8_e4m3fn),
        ),
        # The MXFP8 plan writes its own buffers (try_decode_mxfp8).
        **(dict(out=output) if output_mode == "bf16" else {}),
    )
    return plan


__all__ = [
    "LOW_ROW_FOLD_WORLD_SIZES",
    "PLAN_CACHE_KEY",
    "configure",
    "decode_options",
    "try_decode",
    "try_decode_mxfp8",
]

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' QKV projection with the decode producer in its GEMM epilogue, at 32 to 128 rows.

A decode step otherwise runs the pinned weight-first MXFP8 QKV GEMM (`layers/kernels/solopt_mxfp8_pins.py`), which
writes the packed BF16 QKV rows, and then the decode producer (`producer`), which reads them back and writes q and
index-q (FP8) and the step's K, V and index-K cache bytes. Here the GEMM's epilogue (`qkv_producer_fold_gemm`) does
the producer's work on the accumulator, so the indexer score is the GEMM's direct dependent. q, index-q and every cache
byte are bitwise the producer's; the packed BF16 rows are not written.

Where: decode-graph calls (their warmup forwards and captures, where the pins run) of 32 to 128 rows on which the pins
launch the weight-first kernel for the QKV projection without a CTA cap, at `FOLD_TACTIC` (the pins' own QKV entry
at 65 to 128 rows; at 32 to 64 rows the fold's tile in place of the pinned one: the same products and K order, so the
GEMM output is bitwise the pinned tactic's), with the weight K blocks the pinned call prefetches before its wait.
Elsewhere, and where the producer's plan or the epilogue's store alignment does not hold, GEMM + producer run.

Hook: the attention arms an offer with the producer's inputs (`offer`) right before its projection; the pins hand
their weight-first launch to `take`, which runs the fold when the offer applies and returns the GEMM's (unwritten)
output tensor; the producer hook then collects q and index-q (`collect`) instead of running the producer. The kernel
is compiled outside CUDA graph capture (the decode graphs' warmup forwards), once per process, device and weight K
blocks (dynamic rows); a capture whose kernel was not built keeps GEMM + producer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

HEAD_DIM = 128
MIN_ROWS = 32
MAX_ROWS = 128
# (mma_tiler_mn, cluster_shape_mn, swap_ab, use_prefetch, split_k): the pins' QKV entry at 65 to 128 rows.
FOLD_TACTIC = ((HEAD_DIM, HEAD_DIM), (1, 4), False, True, 1)


@dataclass
class _Offer:
    """One attention call's producer inputs, armed for the next QKV GEMM of its width."""

    width: int
    kv_data: torch.Tensor
    kv_scale: torch.Tensor
    index_k: torch.Tensor
    out_cache_loc: torch.Tensor
    positions: torch.Tensor
    plan: object


_OFFER: list = []
_TAKEN: list = []
_KERNELS: dict = {}


def _aligned(kv_data, kv_scale, index_k) -> bool:
    """The epilogue's 16-byte data stores and 8-byte scale stores."""
    return not (
        kv_data.data_ptr() % 16
        or any(kv_data.stride(i) % 16 for i in range(3))
        or kv_scale.data_ptr() % 8
        or any(kv_scale.stride(i) % 8 for i in range(3))
        or index_k.data_ptr() % 16
        or index_k.stride(0) % 16
    )


def offer(attn, position_ids, attn_metadata) -> None:
    """Arm the next QKV GEMM the pins launch on the weight-first kernel with this layer's producer inputs, where the
    fold may apply to this call (`disarm` clears it)."""
    from tensorrt_llm._torch.modules.linear import flashinfer_mxfp8_decode_graph_capture_active

    from . import producer as _producer

    disarm()
    proj = attn.qkv_proj
    if (
        position_ids is None
        or not flashinfer_mxfp8_decode_graph_capture_active()
        or torch.compiler.is_compiling()
        or not MIN_ROWS <= position_ids.numel() <= MAX_ROWS
        or getattr(proj, "bias", None) is not None
        or getattr(proj, "gather_output", False)
        or getattr(proj, "_locality_domain_weight_shards", None) is not None
    ):
        return
    kv_data, kv_scale, index_k, out_cache_loc = _producer._caches(attn, attn_metadata, None)
    plan = _producer._plan(attn, kv_data, kv_scale, index_k)
    rows = position_ids.numel()
    if (
        plan is None
        or out_cache_loc is None
        or out_cache_loc.dtype != torch.int32
        or not out_cache_loc.is_contiguous()
        or out_cache_loc.numel() < rows
        or not _aligned(kv_data, kv_scale, index_k)
    ):
        return
    width = (plan.num_heads_q + 2 * plan.num_heads_kv + plan.num_heads_index + 1) * HEAD_DIM
    _OFFER.append(
        _Offer(
            width=width,
            kv_data=kv_data,
            kv_scale=kv_scale,
            index_k=index_k,
            out_cache_loc=out_cache_loc[:rows],
            positions=position_ids.reshape(-1).contiguous().to(torch.int32),
            plan=plan,
        )
    )


def disarm() -> None:
    """Clear the armed offer and an uncollected fold."""
    _OFFER.clear()
    _TAKEN.clear()


def _kernel(k_blocks: int, heads: Tuple[int, int, int], device: torch.device):
    """The compiled fold kernel (per process, device, weight K blocks and head counts), or None inside a capture that
    did not build it."""
    key = (device.index, k_blocks, heads)
    hit = _KERNELS.get(key)
    if hit is not None or torch.cuda.is_current_stream_capturing():
        return hit
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from flashinfer.cute_dsl.utils import get_max_active_clusters

    from .qkv_producer_fold_gemm import Sm100QkvProducerFoldGemmKernel, fake_fold_args

    mma_tiler_mn, cluster_shape_mn, _swap_ab, use_prefetch, _split_k = FOLD_TACTIC
    gemm = Sm100QkvProducerFoldGemmKernel(
        32,
        mma_tiler_mn,
        cluster_shape_mn,
        use_prefetch,
        True,
        weight_prefetch_k_blocks=k_blocks,
        num_heads_q=heads[0],
        num_heads_kv=heads[1],
        num_heads_index=heads[2],
    )
    max_active_clusters = get_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1])
    # As FlashInfer's _make_blockscaled_gemm_compile_fn (MXFP8, no swap), plus the producer's arguments.
    sym_m, sym_k, sym_n = cute.sym_int(), cute.sym_int(), cute.sym_int()
    a_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_m, sym_k), stride_order=(1, 0), assumed_align=16
    )
    b_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.Float8E4M3FN, (sym_n, sym_k), stride_order=(1, 0), assumed_align=16
    )
    c_fake = cute.runtime.make_fake_compact_tensor(
        cutlass.BFloat16, (sym_m, sym_n), stride_order=(1, 0), assumed_align=16
    )
    a_sf_ptr = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    b_sf_ptr = make_ptr(cutlass.Float8E8M0FNU, 16, cute.AddressSpace.gmem, 16)
    alpha_fake = cute.runtime.make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(
        gemm.wrapper_fold,
        a_fake,
        b_fake,
        c_fake,
        1,
        1,
        1,
        1,
        a_sf_ptr,
        b_sf_ptr,
        alpha_fake,
        max_active_clusters,
        stream_fake,
        *fake_fold_args(),
        options="--opt-level 2 --enable-tvm-ffi",
    )
    _KERNELS[key] = compiled
    return compiled


def launch(
    act, act_scale, weight, weight_scale, packed, k_blocks: int, inputs: _Offer
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(q [m, Hq, 128], index_q [m, Hidx, 128]) FP8 from the fold, writing the step's K, V and index-K cache bytes; None
    inside a capture whose kernel was not built (nothing launched). `packed` is the GEMM's [m, n] BF16 output tensor,
    left unwritten."""
    from flashinfer.gemm import gemm_base as _gb

    plan = inputs.plan
    heads = (plan.num_heads_q, plan.num_heads_kv, plan.num_heads_index)
    compiled = _kernel(k_blocks, heads, act.device)
    if compiled is None:
        return None
    m, k = act.shape
    n = weight.shape[0]
    q = torch.empty((m, plan.num_heads_q, HEAD_DIM), dtype=torch.float8_e4m3fn, device=act.device)
    index_q = torch.empty(
        (m, plan.num_heads_index, HEAD_DIM), dtype=torch.float8_e4m3fn, device=act.device
    )
    kv_data, kv_scale, index_k = inputs.kv_data, inputs.kv_scale, inputs.index_k
    qw, kw, iqw, ikw = plan.weights
    compiled(
        act,
        weight,
        packed,
        (m + 127) // 128,
        (n + 127) // 128,
        (k // 32 + 3) // 4,
        act_scale.data_ptr(),
        weight_scale.data_ptr(),
        _gb._prepare_alpha_for_launch(None, act.device),
        q.data_ptr(),
        index_q.data_ptr(),
        kv_data.data_ptr(),
        kv_scale.data_ptr(),
        index_k.data_ptr(),
        inputs.out_cache_loc.data_ptr(),
        inputs.positions.data_ptr(),
        plan.rotary_cos_sin.data_ptr(),
        qw.data_ptr(),
        kw.data_ptr(),
        iqw.data_ptr(),
        ikw.data_ptr(),
        plan.kv_quant_scale.data_ptr(),
        float(plan.eps),
        kv_data.shape[0],
        kv_data.stride(0),
        kv_data.stride(1),
        kv_data.stride(2),
        kv_scale.stride(0),
        kv_scale.stride(1),
        kv_scale.stride(2),
        index_k.stride(0),
    )
    return q, index_q


def take(act, act_scale, weight, weight_scale, out_dtype, k_blocks) -> Optional[torch.Tensor]:
    """The pins' weight-first launch hook: the GEMM's output tensor (left unwritten; q, index-q and the cache bytes
    written instead) when the armed offer folds into this call, else None (the pins launch their GEMM). An offer is
    taken by the first call of its projection's width only."""
    if not _OFFER or weight.dim() != 2 or int(weight.shape[0]) != _OFFER[0].width:
        return None
    inputs = _OFFER.pop()
    m = int(act.shape[0])
    if (
        out_dtype != torch.bfloat16
        or act.dim() != 2
        or not MIN_ROWS <= m <= MAX_ROWS
        or inputs.positions.numel() != m
    ):
        return None
    packed = torch.empty((m, int(weight.shape[0])), dtype=torch.bfloat16, device=act.device)
    folded = launch(act, act_scale, weight, weight_scale, packed, k_blocks, inputs)
    if folded is None:
        return None
    _TAKEN.append((packed, *folded))
    return packed


def collect(packed: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The flattened (q, index_q) the projection's GEMM wrote for `packed`, or None (the producer runs on it)."""
    if not _TAKEN:
        return None
    out, q, index_q = _TAKEN.pop()
    if packed.data_ptr() != out.data_ptr() or tuple(packed.shape) != tuple(out.shape):
        raise RuntimeError(
            "the QKV GEMM ran the producer in its epilogue, but the projection returned another tensor: its rows were "
            "never written"
        )
    return q.flatten(1), index_q.flatten(1)


__all__ = ["FOLD_TACTIC", "MAX_ROWS", "MIN_ROWS", "collect", "disarm", "launch", "offer", "take"]

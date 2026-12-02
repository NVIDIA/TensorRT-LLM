# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sparse layers' NVFP4 QKV + indexer RMSNorm / RoPE / KV-insert producer, with its constant loads staged
before the PDL grid-dependency wait and an early dependents trigger (``kernels/minimaxM3/producerPw.cu``)."""

from __future__ import annotations

import sys
from typing import cast

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.native import family_ops
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.attention import (
    producer_reference as _producer_shared,
)

__all__ = ["m3_producer"]

HEAD_DIM = 128
ROTARY_DIM = 64
PAGE = 128
#: Query heads per rank at TP4 and TP8 (MiniMax-M3: 64 query heads; 1 KV head and 1 index head per rank).
HEADS_Q_TP4, HEADS_Q_TP8 = 16, 8
#: The prewait specialization of each per-rank query-head count; its head count is compiled in.
_PREWAIT_OPS = {
    HEADS_Q_TP4: "minimax_m3_sm107_tp4_producer_pw",
    HEADS_Q_TP8: "minimax_m3_sm107_tp8_producer_pw",
}
#: NVFP4 block: 16 values share one E4M3 scale.
FP4_BLOCK = 16
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _norm_rope(
    x: torch.Tensor, weight: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
):
    """Gemma RMSNorm (``x * rsqrt(mean(x^2) + eps) * (1 + w)``) then NeoX RoPE on the first 64 dims, in fp32.
    x [T, 128] fp32; cos / sin [T, 32]."""
    return _producer_shared._norm_rope(_REFERENCE_TARGET, x, weight, cos, sin, eps)


def decode_nvfp4_token(
    data: torch.Tensor, scales: torch.Tensor, quant_scale: float
) -> torch.Tensor:
    """fp32 [128] of one token's packed E2M1 row (64 bytes, low nibble first) and its 8 E4M3 block scales."""
    return _producer_shared.decode_nvfp4_token(_REFERENCE_TARGET, data, scales, quant_scale)


def scale_index(within_page: int, plane: int) -> torch.Tensor:
    """Positions of a token's 8 block scales in its page's [128 * 8] scale plane: row-major for K, the 4-token
    swizzle for V."""
    return _producer_shared.scale_index(_REFERENCE_TARGET, within_page, plane)


class M3Producer(OpWrapper):
    """The NVFP4 QKV + indexer producer of a sparse layer: ``minimax_m3_nvfp4_qkv_indexer_norm_rope_kv_insert`` for one
    KV head, one index head, head dim 128 and rotary dim 64, with the same arguments and outputs bit for bit.

    ``packed`` [T, (heads_q + 4) * 128] BF16 holds each token's q heads, k, v, index-q and index-k. Every head but v
    gets the Gemma RMSNorm with its weight and NeoX RoPE on its first 64 dims (``rotary_cos_sin[position]``). Returns
    (q FP8 [T, heads_q, 128], index-q FP8 [T, 1, 128]); writes the token's slot ``out_cache_loc[t]`` (skipped when
    negative or past the pool): k and v as NVFP4 (16-value blocks, E4M3 scales against ``kv_quant_scale[1]`` /
    ``[2]``, the V scales in the 4-token swizzle) and index-k as FP8. ``early`` triggers the dependent kernel on
    entry (its outputs are read only after the dependent's own grid wait).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one decode token (c1 without speculation)", spec=dict(tokens=1, scale=1.0)),
        Cell(why="a c1 verify: 4 tokens", spec=dict(tokens=4, scale=3.0)),
        Cell(why="a c4 verify: 16 tokens, small activations", spec=dict(tokens=16, scale=1e-3)),
        Cell(
            why="a c8 verify: 32 tokens, large activations, a skipped and an out-of-pool slot",
            spec=dict(tokens=32, scale=40.0, bad_slots=True),
        ),
        Cell(why="the widest decode step: 48 tokens", spec=dict(tokens=48, scale=1.0)),
        Cell(
            why="a prefill chunk of 1000 tokens, early trigger off",
            spec=dict(tokens=1000, scale=1.0, early=False),
        ),
    )

    note = """
    The kernel is the native producer's arithmetic, compiled with the library's --use_fast_math, so it is held to that
    kernel bit for bit on every output and cache byte. The torch reference states the math in fp32: the FP8 outputs are
    held to it within one E4M3 step, and the NVFP4 K/V, decoded, within one E2M1 step of their block scale.
    """

    def __call__(
        self,
        packed: torch.Tensor,
        kv_data: torch.Tensor,
        kv_scale: torch.Tensor,
        index_k: torch.Tensor,
        out_cache_loc: torch.Tensor,
        kv_quant_scale: torch.Tensor,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        index_q_weight: torch.Tensor,
        index_k_weight: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        position_ids: torch.Tensor,
        heads_q: int,
        pdl: bool = True,
        early: bool = True,
        prewait_step_inputs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prewait_step_inputs:
            # The TP4 / TP8 producer specialization (by heads_q): same outputs bit for bit, with position ids, slots and
            # RoPE rows read before its grid wait (none of them may be written by a PDL predecessor).
            return tuple(
                getattr(family_ops(), _PREWAIT_OPS[heads_q])(
                    packed,
                    kv_data,
                    kv_scale,
                    index_k,
                    out_cache_loc,
                    kv_quant_scale,
                    eps,
                    q_weight,
                    k_weight,
                    index_q_weight,
                    index_k_weight,
                    rotary_cos_sin,
                    position_ids,
                    pdl,
                    early,
                    True,
                )
            )
        q, index_q = family_ops().minimax_m3_producer_pw(
            packed,
            kv_data,
            kv_scale,
            index_k,
            out_cache_loc,
            kv_quant_scale,
            eps,
            q_weight,
            k_weight,
            index_q_weight,
            index_k_weight,
            rotary_cos_sin,
            position_ids,
            heads_q,
            pdl,
            early,
        )
        return q, index_q

    def reference(
        self,
        packed: torch.Tensor,
        kv_data: torch.Tensor,
        kv_scale: torch.Tensor,
        index_k: torch.Tensor,
        out_cache_loc: torch.Tensor,
        kv_quant_scale: torch.Tensor,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        index_q_weight: torch.Tensor,
        index_k_weight: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        position_ids: torch.Tensor,
        heads_q: int,
        pdl: bool = True,
        early: bool = True,
        prewait_step_inputs: bool = False,
    ) -> dict[str, torch.Tensor]:
        """fp32 values before their quantization: "q" [T, heads_q, 128], "index_q" [T, 128], and per token "k", "v",
        "index_k" [T, 128] (the values written to the token's slot). The caches, ``pdl`` and ``early`` do not change
        them."""
        return _producer_shared.producer_reference_single_kv(
            self,
            _REFERENCE_TARGET,
            packed,
            kv_data,
            kv_scale,
            index_k,
            out_cache_loc,
            kv_quant_scale,
            eps,
            q_weight,
            k_weight,
            index_q_weight,
            index_k_weight,
            rotary_cos_sin,
            position_ids,
            heads_q,
            pdl,
            early,
            prewait_step_inputs,
        )

    def is_valid(
        self,
        packed: torch.Tensor,
        kv_data: torch.Tensor,
        kv_scale: torch.Tensor,
        index_k: torch.Tensor,
        out_cache_loc: torch.Tensor,
        kv_quant_scale: torch.Tensor,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        index_q_weight: torch.Tensor,
        index_k_weight: torch.Tensor,
        rotary_cos_sin: torch.Tensor,
        position_ids: torch.Tensor,
        heads_q: int,
        pdl: bool = True,
        early: bool = True,
        prewait_step_inputs: bool = False,
    ) -> None:
        return _producer_shared.validate_producer(
            self,
            _REFERENCE_TARGET,
            packed,
            kv_data,
            kv_scale,
            index_k,
            out_cache_loc,
            kv_quant_scale,
            eps,
            q_weight,
            k_weight,
            index_q_weight,
            index_k_weight,
            rotary_cos_sin,
            position_ids,
            heads_q,
            pdl,
            early,
            prewait_step_inputs,
        )


m3_producer = M3Producer()

_REFERENCE_TARGET = cast(_producer_shared.ProducerTarget, sys.modules[__name__])

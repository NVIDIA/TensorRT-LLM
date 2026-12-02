# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A sparse layer's QKV + index projection on the MoE boundary's MXFP8 hand-off and its NVFP4 producer, at up to 8
rows (#117, the QKV producer fold): the tcgen05 GEMV with the producer in its owner epilogue, one launch
(``mx_gemv.m3_mx_gemv_producer``); when that kernel declines, the GEMV (``m3_mx_gemv``) and then the producer
(``m3_producer``, this target's pre-wait copy)."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

from ....ops.attention.m3_producer_sm107 import HEAD_DIM, HEADS_Q_TP8, m3_producer
from ..gemm.m3_mx_gemv import QKV_SPARSE, m3_mx_gemv
from ..mx_gemv import op as _gemv

#: The most rows the fused kernel takes (the decode kernels' step bound).
MAX_ROWS = 8  # capacity: fixed: the producer GEMV's built rows


class QkvProducerFoldDeclined(RuntimeError):
    """The fused GEMV + producer declined a step it covers under ``require``."""


_LOGGED: set = set()


class M3QkvProducerFold(OpWrapper):
    """``m3_producer(m3_mx_gemv(xq, xsf, weight, weight_scale), ...)``: Q (FP8 [T, 8, 128]) and index-Q (FP8 [T, 1,
    128]) out, the token's K / V (NVFP4 data and scales) and index-K (FP8) into its cache slot, from the activation's
    MXFP8 form ``xq`` / ``xsf`` and the sparse layer's packed 12-head QKV + index weight.

    Main path: the GEMV whose owner epilogue hands each token's packed head to the producer phase, one launch, bit for
    bit the two-launch chain (q, index-q and every cache byte). A decline (it launches nothing) raises under
    ``require``; otherwise it is logged once and the chain runs: the GEMV storing the packed BF16 row, then the producer
    (``prewait_step_inputs``: the TP8 copy that reads the step inputs before its grid wait). Returns
    ``(q [T, 8 * 128], index_q [T, 128])``.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="one decode token (c1 without speculation)", spec=dict(tokens=1, scale=1.0)),
        Cell(why="one request verifying 1 + 3 rows", spec=dict(tokens=4, scale=1.0)),
        Cell(why="one verify with large activations", spec=dict(tokens=4, scale=40.0)),
        Cell(
            why="two requests verifying 1 + 3 rows (the fused kernel's last row count), two pad slots",
            spec=dict(tokens=8, scale=1.0, bad_slots=True),
        ),
    )

    note = """
    The fused kernel is the chain's arithmetic (the GEMV's fp32 split-K sum rounded to the BF16 packed row, then the
    producer's norm / RoPE / quantization of that row), held to the chain bit for bit; `reference` is the producer's
    fp32 reference on the dequantized product rounded to BF16, held as the producer's test holds it.
    """

    def __call__(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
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
        use_pdl: bool,
        require: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = int(xq.shape[0])
        q = torch.empty(rows, HEADS_Q_TP8, HEAD_DIM, dtype=torch.float8_e4m3fn, device=xq.device)
        index_q = torch.empty(rows, 1, HEAD_DIM, dtype=torch.float8_e4m3fn, device=xq.device)
        if _gemv.m3_mx_gemv_producer(
            xq,
            xsf,
            weight,
            weight_scale,
            q,
            index_q,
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
            use_pdl=use_pdl,
        ):
            return q.flatten(1), index_q.flatten(1)
        key = _gemv.last_uncompiled
        note = "" if key is None else f" (its kernel {key} was not compiled before warmup)"
        msg = f"the producer GEMV declined the sparse QKV at {rows} rows{note}"
        if require:
            raise QkvProducerFoldDeclined(f"modeling_v2='require': {msg}")
        if rows not in _LOGGED:
            _LOGGED.add(rows)
            logger.warning(f"[M3 dispatch] {msg}; running the GEMV and the producer (logged once)")
        packed = m3_mx_gemv(xq, xsf, weight, weight_scale, True, None, use_pdl, None)
        if packed is None:
            raise RuntimeError(f"the sparse QKV GEMV declined {rows} rows" + note)
        q, index_q = m3_producer(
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
            HEADS_Q_TP8,
            use_pdl,
            early=True,
            prewait_step_inputs=True,
        )
        return q.flatten(1), index_q.flatten(1)

    def reference(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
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
        use_pdl: bool,
        require: bool,
    ) -> dict[str, torch.Tensor]:
        """``m3_producer.reference`` on ``m3_mx_gemv.reference`` (the dequantized product) rounded to the BF16 packed
        row the GEMV stores: the fp32 "q" [T, 8, 128], "index_q" [T, 128] and per token "k", "v", "index_k" [T, 128]
        before their quantization. ``use_pdl`` and ``require`` do not change them."""
        packed = m3_mx_gemv.reference(xq, xsf, weight, weight_scale).to(torch.bfloat16)
        return m3_producer.reference(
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
            HEADS_Q_TP8,
        )

    def is_valid(
        self,
        xq: torch.Tensor,
        xsf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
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
        use_pdl: bool,
        require: bool,
    ) -> None:
        rows = int(xq.shape[0])
        assert 1 <= rows <= MAX_ROWS, f"the fused kernel takes 1..{MAX_ROWS} rows"
        assert tuple(weight.shape) == QKV_SPARSE, (
            "the sparse layer's packed 12-head QKV + index weight"
        )
        m3_mx_gemv.is_valid(xq, xsf, weight, weight_scale)
        # The producer phase writes the pools at the producer's layout: [pages, 2, 1, 128, 64] NVFP4 data and
        # [pages, 2, 1, 128, 8] scales, as bytes; another layout is written wrong without an error.
        assert kv_data.dtype == torch.uint8 and tuple(kv_data.shape[1:]) == (2, 1, 128, 64), (
            "kv_data: the producer's NVFP4 pool [pages, 2, 1, 128, 64] u8"
        )
        assert kv_data.stride()[2:] == (128 * 64, 64, 1), "kv_data: dense rows within a page"
        assert kv_scale.dtype == torch.uint8 and tuple(kv_scale.shape[1:]) == (2, 1, 128, 8), (
            "kv_scale: the producer's scale pool [pages, 2, 1, 128, 8] u8"
        )
        assert kv_scale.stride()[2:] == (128 * 8, 8, 1), "kv_scale: dense rows within a page"
        m3_producer.is_valid(
            torch.empty(rows, QKV_SPARSE[0], dtype=torch.bfloat16, device=xq.device),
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
            HEADS_Q_TP8,
        )


m3_qkv_producer_fold = M3QkvProducerFold()

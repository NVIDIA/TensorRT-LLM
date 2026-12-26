# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused 4-stream Hyper-Connections RMS + Sinkhorn + collapse + norm (`trtllm::mhc_big_fuse`)."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

_MULT = 4
_MIX = (2 + _MULT) * _MULT


def _sinkhorn(logits: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
    comb = logits.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return comb


class MhcBigFuse(OpWrapper):
    """Compute mHC ``(post, comb, layer_input)`` from raw mixer output ``mixes`` and ``sqrsum``.

    Wraps ``torch.ops.trtllm.mhc_big_fuse``: computes RMS scaling, ``pre / post`` sigmoids,
    Sinkhorn-normalized ``comb [M, 4, 4]``, stream collapse ``sum(pre * residual)``, and
    optional fused sublayer input RMSNorm.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode token with fused input RMSNorm, block_size=128",
            spec=dict(rows=1, hidden=4096, norm=True, block_size=128),
        ),
        Cell(
            why="M=64 decode batch without fused RMSNorm, block_size=256",
            spec=dict(rows=64, hidden=4096, norm=False, block_size=256),
        ),
        Cell(
            why="M=512 prefill tile with fused input RMSNorm, block_size=256",
            spec=dict(rows=512, hidden=5120, norm=True, block_size=256),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.mhc_big_fuse``. Fixed to 4 residual streams (``mixes [M, 24]``).
    Requires ``hidden % 8 == 0``, ``block_size in (128, 256, 512)``, and contiguous operands.
    """

    def __call__(
        self,
        mixes: torch.Tensor,
        sqrsum: torch.Tensor,
        residual: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm_weight: Optional[torch.Tensor],
        sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
        layer_input_eps: float,
        block_size: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows, hidden = residual.shape[0], residual.shape[-1]
        device = residual.device
        post = torch.empty((rows, _MULT), dtype=torch.float32, device=device)
        comb = torch.empty((rows, _MULT, _MULT), dtype=torch.float32, device=device)
        layer_input = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        torch.ops.trtllm.mhc_big_fuse(
            mixes,
            sqrsum,
            residual,
            scale,
            base,
            post,
            comb,
            layer_input,
            rows,
            _MULT * hidden,
            hidden,
            norm_eps,
            hc_eps,
            sinkhorn_eps,
            post_mult,
            sinkhorn_iters,
            1,
            block_size,
            norm_weight,
            layer_input_eps,
            None,
            None,
        )
        return post, comb, layer_input

    def reference(
        self,
        mixes: torch.Tensor,
        sqrsum: torch.Tensor,
        residual: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm_weight: Optional[torch.Tensor],
        sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
        layer_input_eps: float,
        block_size: int = 128,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del block_size
        rows, hidden = residual.shape[0], residual.shape[-1]
        rstd = torch.rsqrt(sqrsum.float().reshape(rows, 1) / (_MULT * hidden) + norm_eps)
        scaled = mixes.float().reshape(rows, _MIX) * rstd
        s, b = scale.float().reshape(-1), base.float().reshape(-1)
        pre = torch.sigmoid(scaled[:, :_MULT] * s[0] + b[:_MULT]) + hc_eps
        post = torch.sigmoid(scaled[:, _MULT : 2 * _MULT] * s[1] + b[_MULT : 2 * _MULT]) * post_mult
        logits = (scaled[:, 2 * _MULT :] * s[2] + b[2 * _MULT : _MIX]).reshape(rows, _MULT, _MULT)
        comb = _sinkhorn(logits, sinkhorn_iters, sinkhorn_eps)
        streams = residual.float().reshape(rows, _MULT, hidden)
        collapsed = (pre[:, :, None] * streams).sum(dim=1)
        layer_input = collapsed.to(torch.bfloat16)
        if norm_weight is not None:
            li = layer_input.float()
            li = li * torch.rsqrt(li.square().mean(-1, keepdim=True) + layer_input_eps)
            layer_input = (li * norm_weight.float()).to(torch.bfloat16)
        return post, comb, layer_input

    def is_valid(
        self,
        mixes: torch.Tensor,
        sqrsum: torch.Tensor,
        residual: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm_weight: Optional[torch.Tensor],
        sinkhorn_iters: int,
        norm_eps: float,
        hc_eps: float,
        sinkhorn_eps: float,
        post_mult: float,
        layer_input_eps: float,
        block_size: int = 128,
    ) -> None:
        del norm_eps, hc_eps, sinkhorn_eps, post_mult, layer_input_eps
        assert residual.dim() == 3 and residual.shape[1] == _MULT, (
            f"residual must be [M, {_MULT}, hidden], got {tuple(residual.shape)}"
        )
        rows, hidden = residual.shape[0], residual.shape[2]
        assert rows > 0 and hidden % 8 == 0, "requires rows > 0 and hidden % 8 == 0"
        assert mixes.shape == (rows, _MIX) and sqrsum.shape == (rows,)
        assert scale.numel() >= 3 and base.numel() >= _MIX
        assert block_size in (128, 256, 512), f"block_size must be 128/256/512, got {block_size}"
        assert sinkhorn_iters >= 1
        if norm_weight is not None:
            assert norm_weight.shape == (hidden,) and norm_weight.dtype == torch.bfloat16
            assert norm_weight.is_cuda and norm_weight.is_contiguous()
        assert all(
            t.is_cuda and t.is_contiguous() for t in (mixes, sqrsum, residual, scale, base)
        ), "all operands must be contiguous CUDA tensors"


mhc_big_fuse = MhcBigFuse()

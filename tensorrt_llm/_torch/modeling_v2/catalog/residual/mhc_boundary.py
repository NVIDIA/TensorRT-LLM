# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL single-pass 4-stream Hyper-Connections boundary (`mhc_boundary`)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_boundary as _mhc_boundary

from .._op import Arch, Cell, OpWrapper

_HC = 4
_MIX = (2 + _HC) * _HC
MAX_ROWS_WITH_POST = _mhc_boundary.POST_UPDATE_MAX_TOKENS
MAX_ROWS_NO_POST = _mhc_boundary.COLLAPSE_MAX_TOKENS


def _sinkhorn_f64(logits: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
    comb = torch.softmax(logits, dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return comb


class MhcBoundary(OpWrapper):
    """Fused lagged mHC boundary: optional previous ``post`` update + mixer + Sinkhorn + collapse + RMSNorm.

    Returns ``(residual_cur [n, 4, d], pre [n, 4], post [n, 4], comb [n, 4, 4], h [n, d])``
    (or appends ``(h_e4m3, h_sf)`` when ``mxfp8=True``). ``boundary_weight`` must be built once at
    load via :meth:`prepare_weight`.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="M=6 decode with absorbed post update", spec=dict(n=6, d=2560, post=True)),
        Cell(why="M=6 first boundary without post update", spec=dict(n=6, d=2560, post=False)),
        Cell(
            why="M=256 multi-wave streaming with post update", spec=dict(n=256, d=5120, post=True)
        ),
        Cell(
            why="M=1024 collapse-only streaming prefill tile", spec=dict(n=1024, d=5120, post=False)
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.kernels.blackwell.mhc.mhc_boundary``. Requires ``hc == 4``,
    ``d % 512 == 0``, 16-byte-aligned contiguous operands, and ``0 < n <= 1023`` with ``x_prev``
    (``0 < n <= 4096`` without ``x_prev``). Mixer weights are TF32-split at load via
    ``prepare_weight(hc_fn)``.
    """

    @staticmethod
    def prepare_weight(hc_fn: torch.Tensor) -> torch.Tensor:
        """Rearrange ``hc_fn [24, 4 * d]`` FP32 into the kernel's TF32-split fragment layout."""
        return _mhc_boundary.prepare_boundary_weight(hc_fn)

    def __call__(
        self,
        x_prev: Optional[torch.Tensor],
        residual: torch.Tensor,
        post_prev: Optional[torch.Tensor],
        comb_prev: Optional[torch.Tensor],
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        boundary_weight: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        mxfp8: bool = False,
    ) -> tuple:
        del hc_fn
        n = residual.shape[0]
        res, pre, post, comb, h, h_mx = _mhc_boundary.mhc_boundary(
            x_prev,
            residual,
            post_prev,
            None if comb_prev is None else comb_prev.view(n, hc_mult * hc_mult),
            pre_mix,
            boundary_weight,
            hc_scale,
            hc_base,
            norm_weight,
            rms_eps,
            hc_eps,
            hc_eps,
            post_mult,
            norm_eps,
            sinkhorn_iters,
            mxfp8,
        )
        out = (res, pre, post, comb.view(n, hc_mult, hc_mult), h)
        return out + (h_mx,) if mxfp8 else out

    def reference(
        self,
        x_prev: Optional[torch.Tensor],
        residual: torch.Tensor,
        post_prev: Optional[torch.Tensor],
        comb_prev: Optional[torch.Tensor],
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        boundary_weight: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        mxfp8: bool = False,
    ) -> tuple:
        del boundary_weight
        n, _, d = residual.shape
        if x_prev is not None:
            mix = torch.einsum("mji,mjd->mid", comb_prev.double(), residual.double())
            cur = (post_prev.double().unsqueeze(-1) * x_prev.double().unsqueeze(1) + mix).to(
                torch.bfloat16
            )
        else:
            cur = residual

        cur_f = cur.double().reshape(n, hc_mult * d)
        mixes = cur_f @ hc_fn.double().t()
        rstd = torch.rsqrt(cur_f.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
        scaled = mixes * rstd
        s = hc_scale.double().reshape(-1)
        b = hc_base.double().reshape(-1)
        pre = (torch.sigmoid(scaled[:, :hc_mult] * s[0] + b[:hc_mult]) + hc_eps).float()
        post = (
            torch.sigmoid(scaled[:, hc_mult : 2 * hc_mult] * s[1] + b[hc_mult : 2 * hc_mult])
            * post_mult
        ).float()
        logits = (scaled[:, 2 * hc_mult :] * s[2] + b[2 * hc_mult :]).reshape(n, hc_mult, hc_mult)
        comb = _sinkhorn_f64(logits, sinkhorn_iters, hc_eps).float()

        collapsed = (pre_mix.double().unsqueeze(-1) * cur.double()).sum(dim=1).to(torch.bfloat16)
        cf = collapsed.double()
        h = (
            cf * torch.rsqrt(cf.pow(2).mean(dim=-1, keepdim=True) + norm_eps) * norm_weight.double()
        ).to(torch.bfloat16)
        if mxfp8:
            return cur, pre, post, comb, h, torch.ops.trtllm.mxfp8_quantize(h.contiguous(), True)
        return cur, pre, post, comb, h

    def is_valid(
        self,
        x_prev: Optional[torch.Tensor],
        residual: torch.Tensor,
        post_prev: Optional[torch.Tensor],
        comb_prev: Optional[torch.Tensor],
        pre_mix: torch.Tensor,
        hc_fn: torch.Tensor,
        boundary_weight: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        hc_mult: int,
        sinkhorn_iters: int,
        rms_eps: float,
        norm_eps: float,
        hc_eps: float,
        post_mult: float,
        mxfp8: bool = False,
    ) -> None:
        del rms_eps, norm_eps, hc_eps
        assert residual.dim() == 3 and residual.shape[1] == hc_mult == _HC
        n, _, d = residual.shape
        assert residual.dtype == torch.bfloat16 and residual.is_contiguous() and residual.is_cuda
        assert d > 0 and d % 512 == 0, f"hidden dim must be positive multiple of 512, got {d}"
        assert _mhc_boundary.MhcBoundaryKernel.supports(d), (
            f"MhcBoundaryKernel does not support hidden={d}"
        )
        with_post = x_prev is not None
        assert (post_prev is None) == (comb_prev is None) == (not with_post), (
            "x_prev, post_prev, and comb_prev must go together"
        )
        assert not (mxfp8 and n > _mhc_boundary.MAX_TOKENS), (
            f"mxfp8=True requires n <= {_mhc_boundary.MAX_TOKENS}; streaming path returns None for MXFP8"
        )
        assert 0 < n <= (MAX_ROWS_WITH_POST if with_post else MAX_ROWS_NO_POST), (
            f"row count {n} outside single-pass/streaming range"
        )
        tensors = [residual, pre_mix, norm_weight]
        if with_post:
            assert x_prev.shape == (n, d) and x_prev.dtype == torch.bfloat16
            assert post_prev.shape == (n, hc_mult) and post_prev.dtype == torch.float32
            assert comb_prev.shape == (n, hc_mult, hc_mult) and comb_prev.dtype == torch.float32
            tensors += [x_prev, post_prev, comb_prev]
        assert all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors)
        assert pre_mix.shape == (n, hc_mult) and pre_mix.dtype == torch.float32
        assert norm_weight.shape == (d,) and norm_weight.dtype == torch.bfloat16
        assert hc_fn.shape == (_MIX, hc_mult * d) and hc_fn.dtype == torch.float32
        assert hc_scale.shape == (3,) and hc_scale.dtype == torch.float32
        assert hc_base.shape == (_MIX,) and hc_base.dtype == torch.float32
        assert boundary_weight.dtype == torch.int32
        assert sinkhorn_iters >= 1 and post_mult == 2.0


mhc_boundary = MhcBoundary()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operations for the three Step-5 draft layers and their untied vocabulary projections."""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.step5_lowm_mm import step5_bf16_mm
from ...kernels.step5_mtp_draft_cute import (
    DEFAULT_EPS,
    HIDDEN,
    cute_mtp_add_res_norm_fp8,
    cute_mtp_bf16_gemv,
    cute_mtp_embed_dual_norm_concat,
    cute_mtp_fp8_w8a16_gemv,
    cute_mtp_init_res_norm,
)


def _norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * (1 + weight)


def _check(
    x: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    *,
    copied: bool = False,
) -> None:
    """The CuTe kernels use raw vector pointers. Only selected inputs are materialized."""
    if x.dtype != dtype or x.device != device or x.shape != shape:
        raise ValueError(
            f"Expected {dtype} {shape} on {device}, got {x.dtype} {x.shape} on {x.device}"
        )
    if x.is_contiguous():
        if x.data_ptr() % 16:
            raise ValueError("Draft operands require aligned 16-byte vector accesses")
    elif not copied:
        raise ValueError("Draft weights and output buffers must be contiguous")


class MtpEmbedDualNormConcat(OpWrapper):
    """Normalize BF16 token embeddings and FP32 or BF16 hidden states into [rows, 8192]."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("First draft with target residual", dict(ids=torch.int32, hidden=torch.float32)),
        Cell(
            "Following draft with rounded activations", dict(ids=torch.int64, hidden=torch.bfloat16)
        ),
    )

    def __call__(
        self,
        ids: torch.Tensor,
        embedding: torch.Tensor,
        hidden: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        *,
        eps: float,
    ) -> torch.Tensor:
        return cute_mtp_embed_dual_norm_concat(ids, embedding, hidden, enorm, hnorm, eps=eps)

    def is_valid(
        self,
        ids: torch.Tensor,
        embedding: torch.Tensor,
        hidden: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        *,
        eps: float,
    ) -> None:
        if ids.dtype not in (torch.int32, torch.int64) or ids.device != hidden.device:
            raise ValueError("Token IDs must be int32 or int64 on the hidden-state device")
        if hidden.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Draft hidden states must be BF16 or FP32")
        if not bool(((ids >= 0) & (ids < embedding.shape[0])).all()):
            raise ValueError("Token IDs must index the embedding table")
        _check(hidden, hidden.device, hidden.dtype, (ids.numel(), HIDDEN), copied=True)
        _check(embedding, hidden.device, torch.bfloat16, (embedding.shape[0], HIDDEN))
        for weight in (enorm, hnorm):
            _check(weight, hidden.device, torch.float32, (HIDDEN,))

    def reference(
        self,
        ids: torch.Tensor,
        embedding: torch.Tensor,
        hidden: torch.Tensor,
        enorm: torch.Tensor,
        hnorm: torch.Tensor,
        *,
        eps: float,
    ) -> torch.Tensor:
        embedded = embedding[ids.flatten()]
        return torch.cat(
            (_norm(embedded, enorm, eps), _norm(hidden, hnorm, eps)), dim=-1
        ).bfloat16()


class MtpInitResNorm(OpWrapper):
    """Initialize the FP32 residual and normalize [rows, 4096] into the requested head format."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("Draft block entry also initializes the residual", dict(residual=True, fp8=False)),
        Cell("Small head projects normalized BF16 directly", dict(residual=False, fp8=False)),
        Cell(
            "Batched head takes E4M3 rows with independent scales", dict(residual=False, fp8=True)
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        res_fp32: torch.Tensor | None = None,
        out_bf16: torch.Tensor | None = None,
        out_fp8: torch.Tensor | None = None,
        out_scale: torch.Tensor | None = None,
        eps: float,
    ) -> None:
        cute_mtp_init_res_norm(
            x,
            weight,
            res_fp32=res_fp32,
            out_bf16=out_bf16,
            out_fp8=out_fp8,
            out_scale=out_scale,
            eps=eps,
        )

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        res_fp32: torch.Tensor | None = None,
        out_bf16: torch.Tensor | None = None,
        out_fp8: torch.Tensor | None = None,
        out_scale: torch.Tensor | None = None,
        eps: float,
    ) -> None:
        _check(x, x.device, torch.bfloat16, (x.shape[0], HIDDEN), copied=True)
        _check(weight, x.device, torch.float32, (HIDDEN,))
        if res_fp32 is not None:
            _check(res_fp32, x.device, torch.float32, x.shape)
        if out_bf16 is not None:
            _check(out_bf16, x.device, torch.bfloat16, x.shape)
        if (out_fp8 is None) != (out_scale is None):
            raise ValueError("E4M3 activations and their per-row scale must be provided together")
        if out_fp8 is not None and out_scale is not None:
            _check(out_fp8, x.device, torch.float8_e4m3fn, x.shape)
            _check(out_scale, x.device, torch.float32, (x.shape[0], 1))

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        res_fp32: torch.Tensor | None = None,
        out_bf16: torch.Tensor | None = None,
        out_fp8: torch.Tensor | None = None,
        out_scale: torch.Tensor | None = None,
        eps: float,
    ) -> None:
        if res_fp32 is not None:
            res_fp32.copy_(x)
        y = _norm(x, weight, eps)
        if out_bf16 is not None:
            out_bf16.copy_(y)
        if out_fp8 is not None and out_scale is not None:
            scale = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448.0
            out_scale.copy_(scale)
            out_fp8.copy_((y / scale).clamp(-448.0, 448.0))


class MtpAddResidual(OpWrapper):
    """Accumulate a BF16 draft delta in FP32 and emit [rows, 4096] BF16, optionally normalized."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("Post-attention normalization", dict(normalize=True)),
        Cell("Final draft residual cast", dict(normalize=False)),
    )

    def __call__(
        self,
        delta: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None = None,
        *,
        out_bf16: torch.Tensor,
        eps: float = DEFAULT_EPS,
    ) -> None:
        cute_mtp_add_res_norm_fp8(delta, residual, weight, out_bf16=out_bf16, eps=eps)

    def is_valid(
        self,
        delta: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None = None,
        *,
        out_bf16: torch.Tensor,
        eps: float = DEFAULT_EPS,
    ) -> None:
        _check(delta, delta.device, torch.bfloat16, (delta.shape[0], HIDDEN), copied=True)
        _check(residual, delta.device, torch.float32, delta.shape)
        _check(out_bf16, delta.device, torch.bfloat16, delta.shape)
        if weight is not None:
            _check(weight, delta.device, torch.float32, (HIDDEN,))

    def reference(
        self,
        delta: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None = None,
        *,
        out_bf16: torch.Tensor,
        eps: float = DEFAULT_EPS,
    ) -> None:
        residual.add_(delta.float())
        out_bf16.copy_(residual if weight is None else _norm(residual, weight, eps))


class MtpBf16Projection(OpWrapper):
    """Project normalized BF16 rows with [shard, 4096] weights and their cached transpose."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("One-row GEMV", dict(rows=1)),
        Cell("Two-row GEMV shares each weight load", dict(rows=2)),
        Cell("First batch beyond the GEMV boundary", dict(rows=3)),
    )

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, weight_t: torch.Tensor | None
    ) -> torch.Tensor:
        if x.shape[0] in (1, 2):
            return cute_mtp_bf16_gemv(x, weight)
        return step5_bf16_mm(x, weight_t if weight_t is not None else weight.t())

    def is_valid(
        self, x: torch.Tensor, weight: torch.Tensor, weight_t: torch.Tensor | None
    ) -> None:
        _check(x, x.device, torch.bfloat16, (x.shape[0], HIDDEN), copied=True)
        _check(weight, x.device, torch.bfloat16, (weight.shape[0], HIDDEN))
        if weight_t is not None and not weight_t.is_set_to(weight.t()):
            raise ValueError("The cached transpose must view this draft head's weight")

    def reference(
        self, x: torch.Tensor, weight: torch.Tensor, weight_t: torch.Tensor | None
    ) -> torch.Tensor:
        """Project directly from the original weight, independently of the cached view."""
        with true_fp32_matmul():
            return (x.float() @ weight.float().t()).bfloat16()


class MtpFp8Gemv(OpWrapper):
    """Project one or two BF16 rows with E4M3 [shard, 4096] weights and FP32 per-row scales."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell("One BF16 row with per-vocabulary scales", dict(rows=1)),
        Cell("Second row uses the same quantized weights", dict(rows=2)),
    )

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return cute_mtp_fp8_w8a16_gemv(x, weight, scale)

    def is_valid(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> None:
        if x.shape[0] not in (1, 2):
            raise ValueError("The W8A16 GEMV writes at most two rows")
        _check(x, x.device, torch.bfloat16, (x.shape[0], HIDDEN), copied=True)
        _check(weight, x.device, torch.float8_e4m3fn, (weight.shape[0], HIDDEN))
        _check(scale, x.device, torch.float32, (weight.shape[0],))

    def reference(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        with true_fp32_matmul():
            return ((x.float() @ weight.float().t()) * scale).bfloat16()


mtp_embed_dual_norm_concat = MtpEmbedDualNormConcat()
mtp_init_res_norm = MtpInitResNorm()
mtp_add_residual = MtpAddResidual()
mtp_bf16_projection = MtpBf16Projection()
mtp_fp8_gemv = MtpFp8Gemv()

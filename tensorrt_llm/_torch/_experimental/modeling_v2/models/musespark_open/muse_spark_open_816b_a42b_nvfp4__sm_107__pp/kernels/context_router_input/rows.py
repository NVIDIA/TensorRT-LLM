# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both residual joins of a stage context layer on the vectorized CUDA join (``cuda_join``).

Above the built-in ``_JOIN_MIN_ROWS`` rows, while the stage's context step runs:

- the attention-side join that also writes the router's FP32 input (``context_router_input``)
  runs ``cuda_join`` in place of the TEP target's one-token kernel;
- the FFN-side join (with the next layer's pre-QKV norm) runs ``cuda_join`` in place of
  ``_gated_residual_after_rmsnorm_kernel``.

A call ``cuda_join`` does not take (another hidden size, fewer rows than its floor) runs the
caller's usual path.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.models import modeling_musespark_open as _builtin

from . import cuda_join as _cuda_join


def _fits(join, residual, branch, next_norm, gain) -> bool:
    """Whether the built-in join would launch its one-token Triton kernel (not its unfused or
    cluster-boundary arm) with these operands, above ``_JOIN_MIN_ROWS`` rows."""
    return (
        join._fused_enabled
        and residual.is_cuda
        and residual.dtype == torch.float32
        and branch.dtype == torch.bfloat16
        and residual.ndim == 2
        and residual.shape == branch.shape
        and residual.shape[0] > _builtin._JOIN_MIN_ROWS
        and residual.is_contiguous()
        and branch.is_contiguous()
        and next_norm.use_gemma
        and next_norm.weight.dtype == branch.dtype
        and next_norm.weight.is_contiguous()
        and (gain is None or (gain.dtype == branch.dtype and gain.is_contiguous()))
        and not torch.compiler.is_compiling()
    )


def join_router_rows(
    join, residual, branch, eps, next_norm, gain=None
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``(updated, next_input, next_input.float())`` from ``cuda_join``, or None where the
    one-token kernel would not run or ``cuda_join`` declines (the caller then takes its usual
    path)."""
    if not _fits(join, residual, branch, next_norm, gain):
        return None
    alpha, beta = join.coefficients()
    return _cuda_join.launch_join(
        residual,
        branch,
        gain,
        alpha,
        beta,
        eps,
        next_norm.weight,
        next_norm.variance_epsilon,
        join._preqkv_norm_fp32,
        write_router=True,
    )


def join_rows(join, residual, branch, eps, next_norm, gain=None):
    """``(updated, next_input)`` from ``cuda_join``, or None where the one-token kernel would
    not run or ``cuda_join`` declines."""
    if not _fits(join, residual, branch, next_norm, gain):
        return None
    alpha, beta = join.coefficients()
    return _cuda_join.launch_join(
        residual,
        branch,
        gain,
        alpha,
        beta,
        eps,
        next_norm.weight,
        next_norm.variance_epsilon,
        join._preqkv_norm_fp32,
        write_router=False,
    )


class StageFfnJoin:
    """``MuseSparkOpenGatedResidual`` mixin for a stage layer's ``add_ffn``: while the stage's
    context step is active, the join with the next pre-QKV norm runs ``join_rows``; every
    other call, and a call ``join_rows`` declines, is the built-in join."""

    _stage_step = None

    def _add_after_rmsnorm_and_norm(
        self, residual, branch, eps, next_norm, gain=None, capture_out=None
    ):
        step = self._stage_step
        if capture_out is None and step is not None and step.active:
            joined = join_rows(self, residual, branch, eps, next_norm, gain)
            if joined is not None:
                return joined
        if capture_out is None:
            return super()._add_after_rmsnorm_and_norm(residual, branch, eps, next_norm, gain)
        return super()._add_after_rmsnorm_and_norm(
            residual, branch, eps, next_norm, gain, capture_out=capture_out
        )

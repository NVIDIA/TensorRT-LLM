# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The low-M MXFP8 GEMM (``kernels/lowm_mx_gemm.py``: swap-AB block-scaled MMA, cluster split-K with a fixed-order
FP32 reduction, programmatic weight head start, tensor-memory weight staging) as a provider shared by the
MiniMax-M3.1 targets. Each target keeps its own shape table and switch.

Each (N, K, tactic) compiles on its first eager call (a warmup, before capture). An [N, K] whose first call fails is
declined for the process, with a warning, and ``run`` returns None for it from then on, so the caller keeps its own
path; operands the kernel does not take (``decline_reason``) return None without declining the shape. The GEMM itself
is the verified op :class:`M31LowmMxGemm`; ``run`` is the targets' adapter (decline, one taken line per shape).
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm.logger import logger

_DECLINED: set = set()
_LOGGED: set = set()


def _kernel():
    from ..kernels import lowm_mx_gemm

    return lowm_mx_gemm


class M31LowmMxGemm(OpWrapper):
    """``act @ weight^T`` in BF16 for MXFP8 operands (E4M3 values, 128x4-swizzled UE8M0 scales per 32 elements of K)
    on the low-M kernel: [m, k] x [n, k]^T -> [m, n]. ``split_k`` is the cluster split (0 = the single-wave
    heuristic), ``staged`` stages the weight K tiles in tensor memory, ``deep_ring`` takes split-K 1 with the deepest
    unstaged ring (``split_k`` / ``staged`` then ignored), ``l2_prefetch`` adds an L2 hint before the PDL wait (same
    bits). Raises on operands the kernel does not take (``kernels.lowm_mx_gemm.decline_reason``)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="DEP qkv [9856, 6144] at 8 rows, single-wave split-K, staged weight",
            spec=dict(m=8, n=9856, k=6144),
        ),
        Cell(
            why="DEP o_proj [6144, 8192] at 64 rows: the top of its low-M band",
            spec=dict(m=64, n=6144, k=8192),
        ),
        Cell(
            why="split-K 1 with the deepest unstaged ring (the drafter's form): bit for bit the CuTe DSL GEMM",
            spec=dict(m=16, n=6144, k=8192, deep_ring=True),
        ),
        Cell(
            why="explicit 2-way split, unstaged, L2 prefetch hint",
            spec=dict(m=24, n=9856, k=6144, split_k=2, staged=False, l2_prefetch=True),
        ),
    )
    note = """
    One BF16 rounding of an FP32 sum: the band is the served FlashInfer CuTe DSL GEMM's error vs the fp64 reference
    (the test compares against both).
    """

    def __call__(
        self,
        act_e4m3,
        act_sf,
        weight,
        weight_scale,
        split_k=0,
        staged=True,
        deep_ring=False,
        l2_prefetch=False,
    ):
        kernel = _kernel()
        m, (n, k) = int(act_e4m3.shape[0]), (int(weight.shape[0]), int(weight.shape[1]))
        if deep_ring:
            tactic = kernel.deep_ring_tactic(m, n, k)
        else:
            tactic = (kernel.staged_tactic if staged else kernel.default_tactic)(m, n, k, split_k)
        if l2_prefetch:
            tactic = dataclasses.replace(tactic, l2_prefetch=True)
        return kernel.run(
            act_e4m3,
            act_sf.view(torch.uint8),
            weight,
            weight_scale.view(torch.uint8),
            tactic=tactic,
            use_pdl=get_env_enable_pdl(),
        )

    def reference(
        self,
        act_e4m3,
        act_sf,
        weight,
        weight_scale,
        split_k=0,
        staged=True,
        deep_ring=False,
        l2_prefetch=False,
    ):
        """The fp64 product of the dequantized operands (rounded once to BF16 by the caller's comparison); the tactic
        arguments are ignored."""
        from ...router_fold import mxfp8_weight_fp64

        m = int(act_e4m3.shape[0])
        return mxfp8_weight_fp64(act_e4m3, act_sf)[:m] @ mxfp8_weight_fp64(weight, weight_scale).t()


m31_lowm_mx_gemm = M31LowmMxGemm()


def declined(n: int, k: int) -> bool:
    """Whether an [N, K] failed its first call in this process."""
    return (n, k) in _DECLINED


def run(
    act_e4m3: torch.Tensor,
    act_sf: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    tag: str,
    split_k: int = 0,
    staged: bool = True,
    deep_ring: bool = False,
    l2_prefetch: bool = False,
) -> Optional[torch.Tensor]:
    """[m, k] x [n, k]^T in bf16 on the low-M kernel, or None (operands it does not take, or the shape declined).
    ``split_k``: the cluster split (0 = the kernel's single-wave heuristic); ``staged``: weight K tiles staged in tensor
    memory (the same bits as unstaged at one split); ``deep_ring``: split-K 1 with the deepest unstaged weight ring
    (``deep_ring_tactic``: bit for bit FlashInfer's CuTe DSL GEMM; ``split_k`` and ``staged`` are then ignored).
    ``l2_prefetch``: with PDL, the epilogue warps hint each CTA's weight K tiles past the pre-wait ones into L2 before
    ``griddepcontrol.wait`` (an L2 hint only: the same bits).

    ``tag`` prefixes the one taken line per (m, n, k, tactic) and the decline warning, e.g.
    ``[M3.1 DEP] DEP_GEMM_LOWM``."""
    m, (n, k) = int(act_e4m3.shape[0]), (int(weight.shape[0]), int(weight.shape[1]))
    if (n, k) in _DECLINED:
        return None
    capturing = torch.cuda.is_current_stream_capturing()
    try:
        kernel = _kernel()
        reason = kernel.decline_reason(act_e4m3, act_sf, weight, weight_scale)
        if reason is not None:
            if ("skip", m, n, k) not in _LOGGED:
                _LOGGED.add(("skip", m, n, k))
                logger.info(f"{tag} not taken at {m} rows on [{n}, {k}]: {reason}")
            return None
        output = m31_lowm_mx_gemm(
            act_e4m3, act_sf, weight, weight_scale, split_k, staged, deep_ring, l2_prefetch
        )
        tactic = (
            kernel.deep_ring_tactic(m, n, k)
            if deep_ring
            else (kernel.staged_tactic if staged else kernel.default_tactic)(m, n, k, split_k)
        )
        if l2_prefetch:
            tactic = dataclasses.replace(tactic, l2_prefetch=True)
    except Exception as err:  # noqa: BLE001 - a shape the kernel cannot run keeps the caller's path
        if capturing:
            raise
        _DECLINED.add((n, k))
        logger.warning(f"{tag} declined [{n}, {k}]: {type(err).__name__}: {err}")
        return None
    if (tag, m, n, k, str(tactic)) not in _LOGGED:
        _LOGGED.add((tag, m, n, k, str(tactic)))
        logger.info(f"{tag} taken at {m} rows on [{n}, {k}]: {tactic}")
    return output

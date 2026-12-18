# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The a2a_stack round's FC1 (gather + NVFP4 grouped GEMM + SwiGLU + NVFP4 requant) on the SM100-family CuTe DSL kernel,
on the routing metadata the stack's dispatch wrote; FC2 stays TRTLLM-Gen's (``prerouted_experts.prerouted_gemm2``).

Gen lever ``cute_fc1``. The served stack runs TRTLLM-Gen FC1 + FC2 (``prerouted_experts``, tactic [128, 5]
for the DEP16 verify step). On one B300 (16 local experts, 3,456 dispatched rows) the CuTe gather FC1 at
MMA tile (128, 256), cluster (1, 1) is as fast as TRTLLM-Gen's FC1 on a cold rank and 7-20 us faster on a hot one
(12 -> 41 tiles of 128 rows: 49 vs 54, 64 vs 63, 63 vs 70, 68 vs 78, 75 vs 88, 81 vs 97, 95 vs 116 us), while the CuTe
FC2 is slower than TRTLLM-Gen's at tile 128. So this op is FC1 only, at the dispatch's tile 128:

* metadata: the dispatch's CTA tables (``cta_batch`` = local expert of each 128-row tile, ``cta_mnlim`` = its row
  limit, ``num_nonexit`` = tiles) are the kernel's ``tile_idx_to_group_idx`` / ``tile_idx_to_mn_limit`` /
  ``num_non_exiting_tiles`` (same convention: absolute permuted row < limit). The kernel gathers A row
  ``permuted_idx_to_expanded_idx[p] // top_k``; the dispatch's ``p2t[p]`` is already that row (the token row of the
  round's LX view), so the runner is built with ``top_k = 1`` and reads ``p2t`` as the index: the inverse
  permutation of ``e2p`` the kernel needs is the dispatch's own ``p2t`` (no extra kernel, nothing in the dispatch);
* weights: the leaf's TRTLLM-Gen tensors as served (``trtllm_gen_gated_layout``: shuffled gated FC1 rows, swizzled
  block scales, alpha ``[fc31_alpha | fc31_scale_c]``), as the ctx lever ``ctx_cute_experts`` reads them;
* output: written into the stack's persistent ``gemm1_output`` / ``gemm1_output_scale`` (TRTLLM-Gen's FC1 output
  layouts, rows ``[m, I / 2]`` e2m1x2 and the 128x4-swizzled e4m3 scales), which TRTLLM-Gen's FC2 then reads.

Numerics: the same K = 64 block-scaled MMA as the sm100f TRTLLM-Gen cubins, TRTLLM-Gen's SwiGLU and NVFP4
quantization arithmetic (gated-layout mode): the FC1 bytes TRTLLM-Gen's FC2 reads are TRTLLM-Gen's FC1 bytes, so
the FC2 rows are bitwise the served [128, 5] rows (test ``test_modeling_v2_dep8_cute_fc1``).

Graph capture: the kernel is persistent (grid from the device's max active clusters, fixed), reads the tile count
from device memory, and is compiled once outside any capture (``prepare``); ``m`` (the permuted buffer rows) is a
runtime argument. Nothing is allocated per call.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

#: The stack's tile at the DEP16 verify step (TRTLLM-Gen [128, 5]); the CuTe kernel's M tile.
TILE = 128
HIDDEN = 4096
INTERMEDIATE = 4096
NUM_EXPERTS = 256
#: The runner's top_k: 1, so the kernel's ``index // top_k`` is the dispatch's permuted-to-row index itself.
GATHER_TOP_K = 1
#: (mma_tiler_mn, cluster_shape_mn, raster_along_m): the fastest measured FC1 at 16 local experts (B300).
FC1_TACTIC = ((128, 256), (1, 1), False)

_RUNNERS: Dict[int, object] = {}


def runner(local_experts: int):
    """The FC1 runner of ``local_experts`` (one per process; the compiled kernel is the runner class's cache)."""
    r = _RUNNERS.get(int(local_experts))
    if r is None:
        from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

        r = _RUNNERS[int(local_experts)] = (
            ops.Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
                NUM_EXPERTS, GATHER_TOP_K, int(local_experts), 0, TILE, trtllm_gen_gated_layout=True
            )
        )
    return r


def permuted_rows(max_padded: int) -> int:
    """The kernel's ``m`` for a call whose permuted rows are at most ``max_padded`` (the runner's ``sizes[0]``)."""
    return -(-int(max_padded) // TILE) * TILE


def needs(max_padded: int) -> Dict[str, int]:
    """Elements of each stack buffer the call reads or writes at ``m = permuted_rows(max_padded)``."""
    m = permuted_rows(max_padded)
    return dict(
        p2t=m,
        cta_batch=m // TILE,
        cta_mnlim=m // TILE,
        gemm1_output=m * INTERMEDIATE // 2,
        gemm1_output_scale=m * INTERMEDIATE // 16,
    )


def fc1(
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    metadata: Tuple[torch.Tensor, ...],
    w1: torch.Tensor,
    s1: torch.Tensor,
    fc1_alpha: torch.Tensor,
    sf_operand: torch.Tensor,
    out: torch.Tensor,
    out_sf: torch.Tensor,
    max_padded: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """CuTe FC1 of the round's rows ``x_fp4 [rows, 2048]`` (packed e2m1, linear e4m3 scales ``x_sf``, ``rows * 256``
    bytes) on the stack's ``metadata`` = (e2p, p2t, cta_batch, cta_mnlim, num_nonexit, perm_size) at tile 128, the
    leaf's ``w1 [L, 8192, 2048]`` / ``s1`` and ``fc1_alpha`` (2L fp32), into ``out`` / ``out_sf`` (uint8 buffers).
    Returns the views written (``[m, 2048]`` e2m1x2, ``m * 256`` e4m3 bytes)."""
    rows = int(x_fp4.shape[0])
    e = int(w1.shape[0])
    m = permuted_rows(max_padded)
    _e2p, p2t, cta_batch, cta_mnlim, num_nonexit, _perm = metadata
    a = x_fp4.view(torch.uint8).view(torch.float4_e2m1fn_x2)
    a_sf = x_sf.view(torch.uint8).reshape(-1)[: rows * (HIDDEN // 16)].view(rows, HIDDEN // 16)
    b = w1.view(torch.uint8).view(torch.float4_e2m1fn_x2)
    b_sf = s1.view(torch.uint8).reshape(e, int(w1.shape[1]), -1)
    tiles = m // TILE
    return runner(e).forward(
        [
            a,
            b,
            a_sf,
            b_sf,
            fc1_alpha,
            cta_batch[:tiles],
            cta_mnlim[:tiles],
            p2t[:m],
            num_nonexit[:1],
            sf_operand,
        ],
        tactic=FC1_TACTIC,
        out=(out, out_sf),
    )


def check_buffers(meta: Dict[str, torch.Tensor], max_padded: int) -> None:
    """Raise when a stack buffer is smaller than the call at ``max_padded`` reads or writes (``refresh`` grows them)."""
    for key, n in needs(max_padded).items():
        have = meta[key].numel() * (meta[key].element_size() if key.startswith("gemm1") else 1)
        if have < n:
            raise RuntimeError(
                f"cute_fc1: stack buffer {key} holds {have}, the call at "
                f"{max_padded} padded rows needs {n}"
            )


def grow(meta: Dict[str, torch.Tensor], max_padded: int) -> list:
    """Grow the stack's buffers (never shrink) to the call at ``max_padded``; load stage only (graphs bake the
    addresses). Returns the ``key old -> new`` notes."""
    grown = []
    for key, n in needs(max_padded).items():
        have = meta[key]
        if have.numel() < n:
            meta[key] = torch.zeros(n, dtype=have.dtype, device=have.device)
            grown.append(f"{key} {have.numel()} -> {n}")
    return grown


def prepare(device: torch.device, local_experts: int) -> None:
    """Compile the kernel outside any capture: one launch on zero operands with zero tiles (the kernel exits)."""
    e = int(local_experts)
    rows, m = 128, TILE
    x = torch.zeros(rows, HIDDEN // 2, dtype=torch.uint8, device=device)
    xs = torch.zeros(rows * HIDDEN // 16, dtype=torch.uint8, device=device)
    w1 = torch.zeros(e, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8, device=device)
    s1 = torch.zeros(e, 2 * INTERMEDIATE, HIDDEN // 16, dtype=torch.uint8, device=device)
    i32 = lambda n: torch.zeros(n, dtype=torch.int32, device=device)  # noqa: E731
    meta = (i32(rows * 8), i32(m), i32(1), i32(1), i32(1), i32(1))
    alpha = torch.zeros(2 * e, dtype=torch.float32, device=device)
    sf = torch.ones(1, dtype=torch.float32, device=device)
    out = torch.zeros(m * INTERMEDIATE // 2, dtype=torch.uint8, device=device)
    out_sf = torch.zeros(m * INTERMEDIATE // 16, dtype=torch.uint8, device=device)
    fc1(x, xs, meta, w1, s1, alpha, sf, out, out_sf, m)
    torch.cuda.synchronize(device)

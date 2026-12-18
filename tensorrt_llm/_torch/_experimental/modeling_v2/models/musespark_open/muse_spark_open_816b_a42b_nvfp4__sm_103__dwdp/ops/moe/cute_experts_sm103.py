# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A prefill round's NVFP4 expert call on GB300 (sm103) on the SM100-family CuTe DSL grouped GEMMs, unfinalized.

The ctx lever ``ctx_cute_experts`` (``kernels/ctx_cute_experts``). The same ``(gemm2_output,
expanded_idx_to_permuted_idx)`` contract as the TRTLLM-Gen runner's unfinalized call (``fp4_block_scale_moe_runner``
with ``do_finalize=False``) on a round's dispatched rows, computed by

* ``torch.ops.trtllm.moe_sort`` (routing tile ``TILE`` = 256 rows, the TRTLLM-Gen runner's served ctx tile; ids
  outside this rank's window ``[local_expert_offset, + local experts)``, sanitized -1 included, are not local and get
  index -1),
* the SM100-family gather + grouped GEMM + SwiGLU + NVFP4 quantization kernel (FC1) in its ``trtllm_gen_gated_layout``
  mode: it reads the leaf's shuffled gated FC1 rows and swizzled block scales as they are, takes
  the alpha pair ``[fc31_alpha | fc31_scale_c]`` and applies TRTLLM-Gen's SwiGLU (from the FP32 accumulator) and NVFP4
  quantization arithmetic,
* the SM100-family grouped GEMM (FC2) in its ``trtllm_gen_n_shuffle`` mode: one BF16 row
  ``alpha * acc`` per permuted row, columns written back in logical order, no finalize.

Tactics are static (measured): FC1 tiler (256, 256) cluster (2, 1), FC2 tiler (256, 256)
cluster (2, 1) -- the fastest of the 24 (tile, FC1, FC2) chains the kernels' validity rules allow, every one bitwise
per (token, slot) row; 0.923x the TRTLLM-Gen [256, 0] chain at 58,979 local rows, 0.930x at 74,175. Both GEMMs use the
SM100-family K = 64 block-scaled MMA, the instruction of TRTLLM-Gen's sm100f cubins, so every product is added in the
served runner's grouping (bit for bit).

Local experts: the leaf's window (``w1.shape[0]``): 32 under EP8 (DEP8), 64 under EP4 (DEP4). Nothing is hard-coded to
32.

Graph capture: both kernels are compiled by ``prepare`` (outside any capture, at construction); the tactics are static,
so nothing is tuned in the served process. moe_sort's outputs, FC1's intermediate and FC2's output are allocated per
call on the current stream (the capture's pool under a CUDA graph).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Routing tile (``moe_sort``'s ``tile_tokens_dim``): the M tile of a 2-CTA cluster pair.
TILE = 256
HIDDEN = 4096
INTERMEDIATE = 4096
NUM_EXPERTS = 256
TOP_K = 8
#: The local expert counts the lever serves: EP8 (DEP8) and EP4 (DEP4).
LOCAL_EXPERT_COUNTS = (32, 64)
#: FC1's static tactic (``Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner``):
#: (mma_tiler_mn, cluster_shape_mn, raster_along_m).
FC1_TACTIC = ((256, 256), (2, 1), False)
#: FC2's static tactic (``Sm100BlockScaledContiguousGroupedGemmRunner``): (mma_tiler_mn, cluster_shape_mn).
FC2_TACTIC = ((256, 256), (2, 1))
#: The name of the chain (tile, FC1 N, FC2 N, FC2 cluster N).
ENTRY = "t256_fc1n256_fc2n256c1"


class _Runners:
    """The FC1 / FC2 runner objects of one (local experts, window); the compiled kernels are cached per runner class and
    tactic (the runners' class-level ``kernel_cache``), so every layer and rank shares one compile."""

    def __init__(self, local_experts: int, local_expert_offset: int):
        from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

        self.fc1 = ops.Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner(
            NUM_EXPERTS,
            TOP_K,
            local_experts,
            local_expert_offset,
            TILE,
            trtllm_gen_gated_layout=True,
        )
        self.fc2 = ops.Sm100BlockScaledContiguousGroupedGemmRunner(
            NUM_EXPERTS,
            TOP_K,
            local_experts,
            local_expert_offset,
            TILE,
            torch.bfloat16,
            trtllm_gen_n_shuffle=True,
        )


_RUNNERS: Dict[Tuple[int, int], _Runners] = {}


def runners(local_experts: int, local_expert_offset: int) -> _Runners:
    """The runner pair of one (local experts, window), built once per process."""
    key = (int(local_experts), int(local_expert_offset))
    r = _RUNNERS.get(key)
    if r is None:
        r = _RUNNERS[key] = _Runners(*key)
    return r


def global_sf(device: torch.device) -> torch.Tensor:
    """FC1's ``global_sf`` operand: required, not read in the gated-layout mode (the output scale is the alpha pair's
    second half). A fresh one-float tensor (callers that must not allocate per call pass their own)."""
    return torch.ones(1, dtype=torch.float32, device=device)


class CuteExpertsSm103(OpWrapper):
    """``(gemm2_output [permuted rows, 4096] bf16, expanded_idx_to_permuted_idx [rows * 8] int32)`` for the dispatched
    rows ``x_fp4 [rows, 2048]`` (packed e2m1) with linear e4m3 block scales ``x_sf`` (``rows * 256`` bytes), global
    top-8 ids ``topk_ids [rows, 8]`` (int32; -1 or an id outside ``[local_expert_offset, + L)`` is not local) and their
    routing weights (only sorted with the ids; no row carries a weight), over the TRTLLM-Gen NVFP4 leaf's expert tensors
    as served: ``w1 [L, 8192, 2048]`` / ``s1`` (shuffled gated rows, 128x4-swizzled e4m3 scales), ``w2 [L, 4096, 2048]``
    / ``s2``, ``fc1_alpha = [fc31_alpha | fc31_scale_c]`` (2L fp32) and ``fc2_alpha`` (L fp32); L = 32 (EP8) or 64
    (EP4). ``sf_operand`` is FC1's unread ``global_sf`` (one fp32; None: a fresh one).

    Fusion boundary: the dispatch producing the rows is before; the model's finalize reading ``gemm2_output`` through
    the index is after (a non-local slot's index is -1).
    """

    ARCHS = frozenset({Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the band's first round: 1,024 tokens per rank (8,192 dispatched rows)",
            spec=dict(tpr=1024),
        ),
        Cell(
            why="the prefill CUDA-graph bucket of a 1,600-token request: 1,792 tokens per rank",
            spec=dict(tpr=1792),
        ),
        Cell(
            why="the largest prefill CUDA-graph bucket: 3,072 tokens per rank", spec=dict(tpr=3072)
        ),
        Cell(
            why="the eager 8,000-token context step (64,000 dispatched rows)", spec=dict(tpr=8000)
        ),
        Cell(why="max_num_tokens 8,192 per rank (65,536 dispatched rows)", spec=dict(tpr=8192)),
        Cell(
            why="the served rank skew: this rank's experts 1.27x as popular",
            spec=dict(tpr=8000, hot=1.27),
        ),
        Cell(why="the context step with this rank 2x hot", spec=dict(tpr=8000, hot=2.0)),
        Cell(
            why="a zero-token rank's 8,000 zero rows padded in (one fixed top-8 set, two of it local)",
            spec=dict(tpr=8000, zero_rank=True),
        ),
        Cell(why="sanitized rows (every id -1) among real rows", spec=dict(tpr=8000, sanitize=0.9)),
        Cell(
            why="a window at offset 224 (the last EP8 rank)",
            spec=dict(tpr=1792, local_expert_offset=224),
        ),
        Cell(
            why="DEP4: EP4, 64 local experts at offset 64, 1,024 tokens per rank",
            spec=dict(tpr=1024, ep=4),
        ),
        Cell(
            why="DEP4: EP4, 64 local experts at offset 64, the 8,000-token step",
            spec=dict(tpr=8000, ep=4),
        ),
        Cell(
            why="DEP4: EP4, the last window (offset 192), 1.27x hot",
            spec=dict(tpr=8000, ep=4, hot=1.27, local_expert_offset=192),
        ),
    )
    note = """
    Bitwise target: the TRTLLM-Gen runner's unfinalized call on the same tensors with the served ctx tactic [256, 0],
    compared through each call's own index for every local (token, slot); the finalize reads only those rows. The rows
    of a non-local slot are never read; both calls give such a slot index -1 (the same local mask, so the same
    ``finalize_c14.unrouted_rows``). moe_sort pads each expert to whole 256-row tiles; padded rows are computed and
    never read. moe_sort's order of rows within an expert is not fixed from call to call; nothing reads a row by its
    permuted position except through the call's own index.
    Not covered: tile 128, FC1 N 128, other FC2 tilers / clusters (all 24 measured, every one bitwise; only the
    entry above is served), EP16 (16 local experts: not measured).
    """

    def __call__(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_alpha: torch.Tensor,
        local_expert_offset: int,
        sf_operand: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = int(x_fp4.shape[0])
        e = int(w1.shape[0])
        r = runners(e, local_expert_offset)
        (
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            expanded_idx_to_permuted_idx,
            permuted_idx_to_expanded_idx,
            _total_num_padded_tokens,
            num_non_exiting_tiles,
        ) = torch.ops.trtllm.moe_sort(
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights.float(),
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            local_expert_offset=int(local_expert_offset),
            local_num_experts=e,
            tile_tokens_dim=TILE,
        )
        x = x_fp4.view(torch.uint8).view(torch.float4_e2m1fn_x2)
        xs = x_sf.view(torch.uint8).reshape(-1)[: rows * (HIDDEN // 16)].view(rows, -1)
        h, h_sf = r.fc1.forward(
            [
                x,
                w1.view(torch.uint8).view(torch.float4_e2m1fn_x2),
                xs,
                s1.view(torch.uint8).reshape(e, int(w1.shape[1]), -1),
                fc1_alpha,
                tile_idx_to_expert_idx,
                tile_idx_to_mn_limit,
                permuted_idx_to_expanded_idx,
                num_non_exiting_tiles,
                sf_operand if sf_operand is not None else global_sf(x_fp4.device),
            ],
            tactic=FC1_TACTIC,
        )
        out = r.fc2.forward(
            [
                h,
                w2.view(torch.uint8).view(torch.float4_e2m1fn_x2),
                h_sf,
                s2.view(torch.uint8).reshape(e, HIDDEN, -1),
                fc2_alpha,
                tile_idx_to_expert_idx,
                num_non_exiting_tiles,
            ],
            tactic=FC2_TACTIC,
        )
        return out, expanded_idx_to_permuted_idx

    def prepare(
        self, device: torch.device, local_experts: int, local_expert_offset: int, rows: int = 2048
    ) -> None:
        """Compile both kernels (outside any graph capture) with an all-local routing of ``rows`` rows on zero operands;
        the compiled kernels serve every row count. The caller runs it with the torch dispatch modes off (the engine
        constructs the model under ``MetaInitMode``)."""
        e = int(local_experts)
        ids = (
            torch.arange(rows * TOP_K, device=device, dtype=torch.int32) % e
            + int(local_expert_offset)
        ).reshape(rows, TOP_K)
        x = torch.zeros(rows, HIDDEN // 2, dtype=torch.uint8, device=device)
        xs = torch.zeros(rows * HIDDEN // 16, dtype=torch.uint8, device=device)
        w = torch.full((rows, TOP_K), 1.0 / TOP_K, device=device)
        w1 = torch.zeros(e, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8, device=device)
        s1 = torch.zeros(e, 2 * INTERMEDIATE, HIDDEN // 16, dtype=torch.uint8, device=device)
        w2 = torch.zeros(e, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8, device=device)
        s2 = torch.zeros(e, HIDDEN, INTERMEDIATE // 16, dtype=torch.uint8, device=device)
        a1 = torch.zeros(2 * e, dtype=torch.float32, device=device)
        a2 = torch.zeros(e, dtype=torch.float32, device=device)
        self(x, xs, ids, w, w1, s1, w2, s2, a1, a2, local_expert_offset)

    def reference(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_alpha: torch.Tensor,
        local_expert_offset: int,
        sf_operand: torch.Tensor = None,
        tactic=(256, 0),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The TRTLLM-Gen runner's unfinalized call on the same tensors (the bitwise target) with ``tactic`` (the
        served ctx tactic [256, 0] by default; None asks the autotuner). Returns ``(gemm2_output,
        expanded_idx_to_permuted_idx)``."""
        from .cute_experts import cute_experts as sm107_op

        return sm107_op.reference(
            x_fp4,
            x_sf,
            topk_ids,
            topk_weights,
            w1,
            s1,
            w2,
            s2,
            fc1_alpha,
            fc2_alpha,
            local_expert_offset,
            tactic=None if tactic is None else list(tactic),
        )

    def is_valid(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        fc1_alpha: torch.Tensor,
        fc2_alpha: torch.Tensor,
        local_expert_offset: int,
        sf_operand: torch.Tensor = None,
    ) -> None:
        """The kernels' preconditions the op does not check on the way in."""
        rows = int(x_fp4.shape[0])
        e = int(w1.shape[0])
        if e not in LOCAL_EXPERT_COUNTS:
            raise ValueError(
                f"cute_experts_sm103 serves {LOCAL_EXPERT_COUNTS} local experts (EP8 / EP4), not {e}"
            )
        if tuple(x_fp4.shape) != (rows, HIDDEN // 2) or x_fp4.view(torch.uint8).stride() != (
            HIDDEN // 2,
            1,
        ):
            raise ValueError("cute_experts_sm103 reads dense [rows, 2048] packed e2m1 rows")
        if x_sf.numel() != rows * HIDDEN // 16:
            raise ValueError(
                "cute_experts_sm103 reads linear e4m3 block scales, one per 16 elements"
            )
        if (
            tuple(topk_ids.shape) != (rows, TOP_K)
            or topk_ids.dtype != torch.int32
            or not topk_ids.is_contiguous()
        ):
            raise ValueError("cute_experts_sm103 sorts dense int32 [rows, 8] ids")
        if tuple(w1.shape) != (e, 2 * INTERMEDIATE, HIDDEN // 2) or tuple(w2.shape) != (
            e,
            HIDDEN,
            INTERMEDIATE // 2,
        ):
            raise ValueError("cute_experts_sm103 takes the leaf's NVFP4 stacks")
        if fc1_alpha.numel() != 2 * e or fc2_alpha.numel() != e:
            raise ValueError(
                "cute_experts_sm103 takes [fc31_alpha | fc31_scale_c] (2L) and fc2_alpha (L)"
            )
        if fc1_alpha.dtype != torch.float32 or fc2_alpha.dtype != torch.float32:
            raise ValueError("cute_experts_sm103 takes fp32 alphas")
        if local_expert_offset % e or not 0 <= local_expert_offset < NUM_EXPERTS:
            raise ValueError(f"cute_experts_sm103: a {e}-expert window at a multiple of {e}")


cute_experts_sm103 = CuteExpertsSm103()

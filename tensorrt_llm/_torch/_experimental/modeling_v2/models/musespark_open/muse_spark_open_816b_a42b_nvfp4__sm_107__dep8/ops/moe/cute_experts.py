# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A prefill round's NVFP4 expert call on the Rubin CuTe DSL grouped GEMMs, unfinalized.

The flat MoE chain's expert step at large rounds: the same ``(gemm2_output,
expanded_idx_to_permuted_idx)`` contract as the TRTLLM-Gen runner's unfinalized call
(``fp4_block_scale_moe_runner`` with ``do_finalize=False``) on the dispatched rows of eight
ranks, computed by

* ``torch.ops.trtllm.moe_sort`` (routing tile ``TILE`` rows; ids outside this rank's 32-expert
  window, sanitized -1 included, are not local),
* the image's Rubin gather + grouped GEMM + SwiGLU + NVFP4 quantization kernel (FC1) in its
  ``trtllm_gen_gated_layout`` mode, which reads the leaf's shuffled FC1 rows and swizzled block
  scales as they are and applies TRTLLM-Gen's gate / output scales, SwiGLU and NVFP4 arithmetic,
* the image's Rubin grouped GEMM (FC2) in its ``store_permuted`` + ``trtllm_gen_n_shuffle``
  mode: one BF16 row ``alpha * acc`` per permuted row, no finalize.

The block-scaled MMA instruction's K grouping is a per-GEMM choice (``fc1_k``, ``fc2_k``):

* ``128``: the SM107 ``kind::mxf4nvf4`` instruction with K = 128;
* ``64``: the SM100-family K = 64 instruction. FC2
  takes it through its own ``mma_k64`` switch; FC1 through ``_fc1_k64_runner``: the image's FC1
  kernel module loaded a second time under its own name with ``make_blockscaled_trivial_tiled_mma``
  answered by the SM100-family helper at K = 64 (no source copy; the kernel's layouts derive from
  the tiled MMA, as FC2's ``mma_k64`` path relies on).

The two forms sum the same products in the same K order but round at different points, so they
are equal bit for bit only where no rounding differs: measured on wide-range block scales they
differ in ~25 % of FC2 rows and ~0.8 % of FC1 rows (and in none on realistic NVFP4 data), and at
the elements where they differ the K = 128 result is the correctly rounded BF16 of the FP64 product
6x more often than the K = 64 one (K = 128 rounds fewer partial sums). A form's results equal those
of every TRTLLM-Gen tactic issuing the same form; which form each named tactic issues is recorded
per tuning bucket by the caller (``kernels.cute_experts.BUCKET_K_FORMS``).

Graph capture: every kernel is compiled by ``prepare`` (outside any capture, at load); the
tactics are static, so nothing is tuned in the served process. All buffers are allocated per
call on the current stream (the capture's pool under a CUDA graph).
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: Routing tile (``moe_sort``'s ``tile_tokens_dim``; the kernels' M tile of a 2-CTA cluster pair).
TILE = 256
#: Muse Spark Open's routed geometry under dep8.
HIDDEN = 4096
INTERMEDIATE = 4096
NUM_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
#: The instruction K forms.
K_FORMS = (64, 128)


def fc1_tactic(k: int) -> tuple:
    """FC1's static tactic: (mma_tiler, mma_inst_shape, cluster, raster_along_m, a_path)."""
    return ((256, 256, 256), (256, 256, int(k)), (2, 1), False, "cpasync")


#: FC2's static tactic (the K form is the runner's ``mma_k64`` switch).
FC2_TACTIC = ((256, 256, 256), (256, 256, 128), (2, 1), False)


class _K64Utils:
    """``cutlass.utils.rubin_helpers`` as the FC1 kernel module sees it, except that a K = 64 tiled
    MMA is the SM100-family one (the same helper FC2's ``mma_k64`` path calls)."""

    def __init__(self, sm107, sm100):
        self._sm107 = sm107
        self._sm100 = sm100

    def __getattr__(self, name):
        return getattr(self._sm107, name)

    def make_blockscaled_trivial_tiled_mma(
        self,
        a_dtype,
        b_dtype,
        a_major,
        b_major,
        sf_dtype,
        sf_vec_size,
        cta_group,
        mma_inst_shape,
        **kwargs,
    ):
        if int(mma_inst_shape[2]) != 64:
            return self._sm107.make_blockscaled_trivial_tiled_mma(
                a_dtype,
                b_dtype,
                a_major,
                b_major,
                sf_dtype,
                sf_vec_size,
                cta_group,
                mma_inst_shape,
                **kwargs,
            )
        permutation = kwargs.get("permutation_mnk")
        if permutation is not None and tuple(permutation) != (1, 1, 1):
            raise ValueError(
                "cute_experts: the K = 64 FC1 form is built without the B-reuse permutation"
            )
        return self._sm100.make_blockscaled_trivial_tiled_mma(
            a_dtype,
            b_dtype,
            a_major,
            b_major,
            sf_dtype,
            sf_vec_size,
            cta_group,
            tuple(mma_inst_shape[:2]),
        )


_FC1_K64_RUNNER = None


def _fc1_k64_runner():
    """The image's FC1 runner class over a second load of its kernel module whose tiled MMA at
    K = 64 is the SM100-family instruction (own kernel cache)."""
    global _FC1_K64_RUNNER
    if _FC1_K64_RUNNER is None:
        from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops
        from tensorrt_llm._torch.cute_dsl_kernels.rubin.moe import (
            rubin_contiguous_gather_grouped_blockscaled_gemm_act_fusion as base,
        )

        name = base.__name__ + "_dep8_k64"
        module = sys.modules.get(name)
        if module is None:
            spec = importlib.util.spec_from_file_location(name, base.__file__)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            module.sm107_utils = _K64Utils(module.sm107_utils, module.sm100_utils)

        class Fc1K64Runner(ops.Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner):
            kernel_class = module.Sm107BlockScaledContiguousGatherGroupedGemmActFusionKernel
            kernel_cache = dict()
            tuning_config_cache = dict()

        _FC1_K64_RUNNER = Fc1K64Runner
    return _FC1_K64_RUNNER


class _Runners:
    """The FC1 / FC2 runner objects of one (window, K forms); the compiled kernels are cached per
    runner class and tactic, so every layer and rank shares one compile per form."""

    def __init__(self, local_expert_offset: int, fc1_k: int, fc2_k: int):
        from tensorrt_llm._torch.custom_ops import cute_dsl_custom_ops as ops

        fc1_cls = (
            ops.Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner
            if fc1_k == 128
            else _fc1_k64_runner()
        )
        self.fc1 = fc1_cls(
            NUM_EXPERTS,
            TOP_K,
            LOCAL_EXPERTS,
            local_expert_offset,
            TILE,
            trtllm_gen_gated_layout=True,
        )
        self.fc2 = ops.Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner(
            NUM_EXPERTS,
            TOP_K,
            LOCAL_EXPERTS,
            local_expert_offset,
            TILE,
            torch.bfloat16,
            store_permuted=True,
            trtllm_gen_n_shuffle=True,
            mma_k64=(fc2_k == 64),
        )
        self.fc1_tactic = fc1_tactic(fc1_k)


_RUNNERS: Dict[Tuple[int, int, int], _Runners] = {}
_CONSTANTS: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def runners(local_expert_offset: int, fc1_k: int, fc2_k: int) -> _Runners:
    """The runner pair of one (window, K forms), built once per process."""
    key = (int(local_expert_offset), int(fc1_k), int(fc2_k))
    r = _RUNNERS.get(key)
    if r is None:
        r = _RUNNERS[key] = _Runners(*key)
    return r


def constants(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """FC1's ``global_sf`` operand (not read in the gated-layout mode) and FC2's token scales (not read
    in ``store_permuted`` mode): any valid pointers of the right dtype, one pair per device."""
    c = _CONSTANTS.get(device)
    if c is None:
        c = _CONSTANTS[device] = (
            torch.ones(1, dtype=torch.float32, device=device),
            torch.zeros(1, TOP_K, dtype=torch.float32, device=device),
        )
    return c


class CuteExperts(OpWrapper):
    """``(gemm2_output [permuted rows, 4096] bf16, expanded_idx_to_permuted_idx [rows * 8] int32)``
    for the dispatched rows ``x_fp4 [rows, 2048]`` (packed e2m1) with linear e4m3 block scales
    ``x_sf`` (``rows * 256`` bytes), global top-8 ids ``topk_ids [rows, 8]`` (int32; -1 or an id
    outside ``[local_expert_offset, +32)`` is not local) and their routing weights (only sorted with
    the ids; no row carries a weight), over the TRTLLM-Gen NVFP4 leaf's expert tensors as served:
    ``w1 [32, 8192, 2048]`` / ``s1`` (shuffled gated rows, 128x4-swizzled e4m3 scales), ``w2 [32,
    4096, 2048]`` / ``s2``, ``fc1_alpha = [fc31_alpha | fc31_scale_c]`` (64 fp32) and ``fc2_alpha``
    (32 fp32). ``fc1_k`` / ``fc2_k`` name each GEMM's MMA instruction K (64 or 128).

    Fusion boundary: the dispatch producing the rows is before; the model's finalize reading
    ``gemm2_output`` through the index is after (a non-local slot's index is -1).
    """

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the first round of the dep8 band: 640 tokens per rank (bucket 512, K 128/128)",
            spec=dict(tpr=640),
        ),
        Cell(
            why="a prefill CUDA-graph bucket: 1,024 tokens per rank (bucket 1024, K 64/128)",
            spec=dict(tpr=1024),
        ),
        Cell(
            why="the prefill CUDA-graph bucket of a 1,600-token request: 1,792 (bucket 1024)",
            spec=dict(tpr=1792),
        ),
        Cell(
            why="the largest prefill CUDA-graph bucket: 3,072 tokens per rank (bucket 2048)",
            spec=dict(tpr=3072),
        ),
        Cell(
            why="the eager 8,000-token context step (64,000 dispatched rows, bucket 4096)",
            spec=dict(tpr=8000),
        ),
        Cell(
            why="max_num_tokens 8,192 per rank (65,536 dispatched rows, bucket 8192)",
            spec=dict(tpr=8192),
        ),
        Cell(why="the context step with this rank 2x hot (skew)", spec=dict(tpr=8000, hot=2.0)),
        Cell(
            why="a zero-token rank's 8,000 zero rows padded in (one fixed top-8 set, two of it local)",
            spec=dict(tpr=8000, zero_rank=True),
        ),
        Cell(why="sanitized rows (every id -1) among real rows", spec=dict(tpr=8000, sanitize=0.9)),
        Cell(
            why="a window at offset 224 (the last rank)",
            spec=dict(tpr=1792, local_expert_offset=224),
        ),
    )
    note = """
    Bitwise target: the TRTLLM-Gen runner's unfinalized call on the same tensors with the tactic
    the dep8 target names for the round's tuning bucket, compared through each call's own index
    for every local (token, slot), with the K forms that tactic issues
    (``kernels.cute_experts.BUCKET_K_FORMS``); the finalize reads only those rows. The rows of a
    non-local slot are never read. moe_sort pads each expert to whole 256-row tiles; padded rows
    are computed and never read. moe_sort's order of rows within an expert is not fixed from call to
    call; nothing reads a row by its permuted position except through the call's own index.
    K form: the entry's test drives each cell on realistic NVFP4 data (fp4_quantize of Gaussian
    rows, per-expert global scales) and the bucket's K forms on wide-range block scales, where a
    wrong form is caught.
    Not covered: tile 128 / 512, cluster N > 1, TMA A path, other geometries.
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
        fc1_k: int = 128,
        fc2_k: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = int(x_fp4.shape[0])
        r = runners(local_expert_offset, fc1_k, fc2_k)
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
            local_num_experts=LOCAL_EXPERTS,
            tile_tokens_dim=TILE,
        )
        global_sf, fc2_scales = constants(x_fp4.device)
        e = int(w1.shape[0])
        x = x_fp4.view(torch.uint8).view(torch.float4_e2m1fn_x2)
        xs = x_sf.view(torch.uint8).reshape(rows, -1)
        b1 = w1.view(torch.uint8).view(torch.float4_e2m1fn_x2)
        sf1 = s1.view(torch.uint8).reshape(e, int(w1.shape[1]), -1)
        h, h_sf = r.fc1(
            [
                x,
                b1,
                xs,
                sf1,
                fc1_alpha,
                tile_idx_to_expert_idx,
                tile_idx_to_mn_limit,
                permuted_idx_to_expanded_idx,
                num_non_exiting_tiles,
                global_sf,
                None,
                None,
            ],
            tactic=r.fc1_tactic,
        )
        m = int(permuted_idx_to_expanded_idx.shape[0])
        out = torch.empty(m, HIDDEN, dtype=torch.bfloat16, device=x_fp4.device)
        r.fc2(
            [
                h,
                w2.view(torch.uint8).view(torch.float4_e2m1fn_x2),
                h_sf,
                s2.view(torch.uint8).reshape(e, int(w2.shape[1]), -1),
                fc2_alpha,
                out,
                tile_idx_to_expert_idx,
                tile_idx_to_mn_limit,
                permuted_idx_to_expanded_idx,
                num_non_exiting_tiles,
                fc2_scales,
            ],
            tactic=FC2_TACTIC,
        )
        return out, expanded_idx_to_permuted_idx

    def fc1_only(
        self, x_fp4, x_sf, topk_ids, topk_weights, w1, s1, fc1_alpha, local_expert_offset, fc1_k=128
    ):
        """FC1's ``(h, h_sf)`` and the sort (the entry's test reads the intermediate)."""
        rows = int(x_fp4.shape[0])
        r = runners(local_expert_offset, fc1_k, 128)
        srt = torch.ops.trtllm.moe_sort(
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights.float(),
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            local_expert_offset=int(local_expert_offset),
            local_num_experts=LOCAL_EXPERTS,
            tile_tokens_dim=TILE,
        )
        global_sf, _ = constants(x_fp4.device)
        e = int(w1.shape[0])
        h, h_sf = r.fc1(
            [
                x_fp4.view(torch.uint8).view(torch.float4_e2m1fn_x2),
                w1.view(torch.uint8).view(torch.float4_e2m1fn_x2),
                x_sf.view(torch.uint8).reshape(rows, -1),
                s1.view(torch.uint8).reshape(e, int(w1.shape[1]), -1),
                fc1_alpha,
                srt[0],
                srt[1],
                srt[3],
                srt[5],
                global_sf,
                None,
                None,
            ],
            tactic=r.fc1_tactic,
        )
        return h, h_sf, srt

    def prepare(
        self,
        device: torch.device,
        local_expert_offset: int,
        fc1_k: int,
        fc2_k: int,
        rows: int = 2048,
    ) -> None:
        """Compile both kernels of one K-form pair (outside any graph capture) with an all-local
        routing of ``rows`` rows on zero operands; the compiled kernels serve every row count."""
        ids = (
            torch.arange(rows * TOP_K, device=device, dtype=torch.int32) % LOCAL_EXPERTS
            + int(local_expert_offset)
        ).reshape(rows, TOP_K)
        x = torch.zeros(rows, HIDDEN // 2, dtype=torch.uint8, device=device)
        xs = torch.zeros(rows * HIDDEN // 16, dtype=torch.uint8, device=device)
        w = torch.full((rows, TOP_K), 1.0 / TOP_K, device=device)
        w1 = torch.zeros(
            LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2, dtype=torch.uint8, device=device
        )
        s1 = torch.zeros(
            LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 16, dtype=torch.uint8, device=device
        )
        w2 = torch.zeros(LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 2, dtype=torch.uint8, device=device)
        s2 = torch.zeros(
            LOCAL_EXPERTS, HIDDEN, INTERMEDIATE // 16, dtype=torch.uint8, device=device
        )
        a1 = torch.zeros(2 * LOCAL_EXPERTS, dtype=torch.float32, device=device)
        a2 = torch.zeros(LOCAL_EXPERTS, dtype=torch.float32, device=device)
        self(x, xs, ids, w, w1, s1, w2, s2, a1, a2, local_expert_offset, fc1_k, fc2_k)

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
        fc1_k: int = 128,
        fc2_k: int = 128,
        tactic: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The TRTLLM-Gen runner's unfinalized call on the same tensors (the bitwise target), with the
        named ``tactic`` (the dep8 target's tactic for the round's bucket; None asks the autotuner).
        Returns its ``(gemm2_output, expanded_idx_to_permuted_idx)``. The window is the leaf's
        (``w1.shape[0]`` local experts: 32 under EP8, 64 under EP4); also the bitwise target of the
        sm103 op ``cute_experts_sm103``."""
        from tensorrt_llm._torch._experimental.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
            fp4_block_scale_moe_runner,
        )

        e = int(w1.shape[0])
        triple = fp4_block_scale_moe_runner(
            None,
            None,
            x_fp4,
            x_sf.reshape(-1).view(torch.float8_e4m3fn),
            w1,
            s1.view(torch.float8_e4m3fn),
            None,
            None,
            None,
            None,
            w2,
            s2.view(torch.float8_e4m3fn),
            None,
            fc1_alpha[e:].contiguous(),
            fc1_alpha[:e].contiguous(),
            fc2_alpha,
            NUM_EXPERTS,
            TOP_K,
            None,
            None,
            INTERMEDIATE,
            int(local_expert_offset),
            e,  # the leaf's window: 32 local experts under EP8, 64 under EP4 (DEP4)
            None,
            1,
            False,
            0,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=None,
            tune_max_num_tokens=8192,
            use_dp=True,
            tactic=tactic,
        )
        return triple[0], triple[2]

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
        fc1_k: int = 128,
        fc2_k: int = 128,
    ) -> None:
        """The kernels' preconditions the op does not check on the way in."""
        rows = int(x_fp4.shape[0])
        if fc1_k not in K_FORMS or fc2_k not in K_FORMS:
            raise ValueError(f"cute_experts: K forms are {K_FORMS}")
        if tuple(x_fp4.shape) != (rows, HIDDEN // 2) or x_fp4.view(torch.uint8).stride() != (
            HIDDEN // 2,
            1,
        ):
            raise ValueError("cute_experts reads dense [rows, 2048] packed e2m1 rows")
        if x_sf.numel() != rows * HIDDEN // 16:
            raise ValueError("cute_experts reads linear e4m3 block scales, one per 16 elements")
        if (
            tuple(topk_ids.shape) != (rows, TOP_K)
            or topk_ids.dtype != torch.int32
            or not topk_ids.is_contiguous()
        ):
            raise ValueError("cute_experts sorts dense int32 [rows, 8] ids")
        if tuple(w1.shape) != (LOCAL_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2) or tuple(w2.shape) != (
            LOCAL_EXPERTS,
            HIDDEN,
            INTERMEDIATE // 2,
        ):
            raise ValueError("cute_experts takes the leaf's 32-expert NVFP4 stacks")
        if fc1_alpha.numel() != 2 * LOCAL_EXPERTS or fc2_alpha.numel() != LOCAL_EXPERTS:
            raise ValueError(
                "cute_experts takes [fc31_alpha | fc31_scale_c] (64) and fc2_alpha (32)"
            )
        if fc1_alpha.dtype != torch.float32 or fc2_alpha.dtype != torch.float32:
            raise ValueError("cute_experts takes fp32 alphas")
        if local_expert_offset % LOCAL_EXPERTS or not 0 <= local_expert_offset < NUM_EXPERTS:
            raise ValueError("cute_experts: a 32-expert window at a multiple of 32")


cute_experts = CuteExperts()

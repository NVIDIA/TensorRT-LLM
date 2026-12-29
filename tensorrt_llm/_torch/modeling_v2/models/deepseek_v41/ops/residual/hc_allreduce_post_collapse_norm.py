# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`hc_post_collapse_norm` of the tensor-parallel sum of the previous sub-layer's partial output, the one-shot
all-reduce (and, for the MoE, the top-k combine) done inside the same launch."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_post_collapse_norm import (
    hc_post_collapse_norm,
)


class HcAllreducePostCollapseNorm(OpWrapper):
    """`(x_partial, residual, post_prev, comb_prev, pre_mix, norm_weight, norm_eps, allreduce)` ->
    `(residual_cur, h)` as `hc_post_collapse_norm(sum over ranks of x_partial, ...)`.

    `x_partial` is this rank's partial sum `[n, d]` bf16, or the engine's `MoeUnfinalized` (the routed expert
    rows before the top-k combine plus the shared-expert partial), which the kernel finalizes in fp32 as it
    reduces. `allreduce` is the engine's Lamport workspace of the group (`LamportAllReduce` over the IPC
    workspace inside one tray, `MnnvlLamportAllReduce` over the fabric across trays), built by the target once
    at load time (`mhc_lamport_allreduce`); over IPC the kernel advances the same flags and triple buffer as the
    engine's one-shot all-reduce, so the two interleave, and over the fabric it has a workspace of its own (groups
    of 2, 4, 8 or, across four trays, 16 ranks). The sum is fp32 in rank order, rounded once to bf16, so the result
    is bit-equal to all-reducing and then `hc_post_collapse_norm`.

    With an fp32 `nvfp4_scale [1]` (the MoE's input global scale, as stock's FFN boundary takes it) a third element:
    `(fp4 [n, d // 2] uint8, scales [n * d // 16] uint8)`, `h` quantized as `fp4_quantize(h, nvfp4_scale, 16, False,
    False)` (row-major scales), written by the same launch.

    `x_partial` may also be the engine's `ObUnprojected` (`mhc_lowm.defer_ob_projection`: the attention's bf16 latent
    `[n, k]` and its row-parallel O-B shard, E4M3 `[d, k]` with linear UE8M0 scales `[d, k / 32]`, at most 16 decode
    rows): the launch projects it first, with the low-M O-B GEMM's bits (`mxfp8_lowm_linear(o_lat, weight, scale)`),
    then reduces it as a bf16 partial, so the result is bit-equal to that GEMM followed by this op. SM107's fused launch
    (1..6 rows, 2, 4 or 8 ranks) sums the O-B's products in another FP32 order (within a bf16 ulp of the GEMM's).

    On SM103 a workspace with `sm103_six_rows` (`MnnvlLamportAllReduce.enable_sm103_six_rows`: 8 or 16 ranks over the
    fabric) runs six rows on the same fused kernels: the MoE partial on the rsar launch (within a bf16 ulp of the
    family's launch) and, on 8 ranks, the deferred O-B with the NVFP4 copy on the obar launch (its O-B K over two
    warps).
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="decode rows 6, bf16 partial, 4 ranks of one tray",
            spec=dict(n=6, d=5120, world=4, moe=False),
        ),
        Cell(
            why="TP16 decode: six MoE rows before the top-k combine, 16 ranks over four trays (fabric)",
            spec=dict(n=6, d=5120, world=16, moe=True),
        ),
        Cell(
            why="TP16 decode: six bf16 partial rows, 16 ranks over four trays (fabric)",
            spec=dict(n=6, d=5120, world=16, moe=False),
        ),
        Cell(
            why="TP16 decode: eight MoE rows (the routing tables' limit), 16 ranks over four trays",
            spec=dict(n=8, d=5120, world=16, moe=True),
        ),
        Cell(
            why="TP16 layout's attention replica: six bf16 rows, 8 ranks over two trays (fabric)",
            spec=dict(n=6, d=5120, world=16, tp=8, moe=False),
        ),
        Cell(
            why=(
                "TP16 layout's attention replica: six decode rows with the attention's O-B deferred into the launch "
                "(ObUnprojected), 8 ranks over two trays (fabric)"
            ),
            spec=dict(n=6, d=5120, world=16, tp=8, moe=False, ob_k=1024),
        ),
        Cell(
            why="decode rows 6, the attention's O-B deferred into the launch (ObUnprojected), 4 ranks of one tray",
            spec=dict(n=6, d=5120, world=4, moe=False, ob_k=1024),
        ),
        Cell(
            why="decode rows 16, the deferred O-B's last row count, 4 ranks of one tray",
            spec=dict(n=16, d=5120, world=4, moe=False, ob_k=1024),
        ),
        Cell(
            why="decode rows 6, the deferred O-B over the fabric workspace of one tray (4 ranks, SM107 fused launch)",
            spec=dict(n=6, d=5120, world=4, moe=False, ob_k=1024, mnnvl=True),
        ),
        Cell(
            why="draft decode rows 5, the deferred O-B over the fabric workspace of one tray (4 ranks)",
            spec=dict(n=5, d=5120, world=4, moe=False, ob_k=1024, mnnvl=True),
        ),
        Cell(
            why="decode rows 12, the deferred O-B over the fabric workspace of one tray: past the fused launch's rows",
            spec=dict(n=12, d=5120, world=4, moe=False, ob_k=1024, mnnvl=True),
        ),
        Cell(
            why="SM103 TP8 LL decode: six MoE rows on the six-row MoE-finalize launch, 8 ranks over two trays",
            spec=dict(n=6, d=5120, world=16, tp=8, moe=True, sm103_six_rows=True, arch=Arch.SM_103),
        ),
        Cell(
            why="SM103 TP16 LL decode: six MoE rows on the six-row MoE-finalize launch, 16 ranks over four trays",
            spec=dict(n=6, d=5120, world=16, moe=True, sm103_six_rows=True, arch=Arch.SM_103),
        ),
        Cell(
            why=(
                "SM103 TP8 LL decode: six rows with the O-B deferred into the six-row launch and the NVFP4 copy, "
                "8 ranks over two trays"
            ),
            spec=dict(
                n=6,
                d=5120,
                world=16,
                tp=8,
                moe=False,
                ob_k=1024,
                sm103_six_rows=True,
                arch=Arch.SM_103,
            ),
        ),
        Cell(why="decode rows 24, bf16 partial", spec=dict(n=24, d=5120, world=4, moe=False)),
        Cell(
            why="decode rows 24, MoE rows before the top-k combine",
            spec=dict(n=24, d=5120, world=4, moe=True),
        ),
    )
    note = """
    A collective: every rank of the group must call it in the same order. Over IPC it shares the engine's one-shot
    workspace with `AllReduce`, so calls interleave only with that; over the fabric the workspace is the boundary's
    own. Verified by the multi-rank test (needs `world` GPUs; the 16-rank cells an MPI job over four trays).
    `reference` needs a way to sum over the group: the test attaches `reference_sum` to the workspace object.
    """

    def __call__(
        self,
        x_partial,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        allreduce,
        nvfp4_scale: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from tensorrt_llm._torch.modules.mhc.mhc_lowm import mhc_allreduce_post_collapse_norm

        return mhc_allreduce_post_collapse_norm(
            x_partial,
            residual,
            post_prev,
            comb_prev,
            pre_mix,
            norm_weight,
            norm_eps,
            allreduce,
            nvfp4_scale=nvfp4_scale,
        )

    def reference(
        self,
        x_partial,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        allreduce,
        nvfp4_scale: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The group's sum (`allreduce.reference_sum`, finalizing a `MoeUnfinalized` or projecting an `ObUnprojected`
        first), then the split boundary."""
        from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeUnfinalized, ObUnprojected

        if isinstance(x_partial, ObUnprojected):
            # the O-B of the deferred latent: E4M3 times its power-of-two UE8M0 block scale, fp32 accumulation, bf16
            w = x_partial.weight.float() * torch.exp2(
                x_partial.scale_lin.float() - 127.0
            ).repeat_interleave(32, 1)
            part = (x_partial.o_lat.float() @ w.t()).to(torch.bfloat16)
        else:
            part = x_partial.finalize() if isinstance(x_partial, MoeUnfinalized) else x_partial
        out = hc_post_collapse_norm.reference(
            allreduce.reference_sum(part),
            residual,
            post_prev,
            comb_prev,
            pre_mix,
            norm_weight,
            norm_eps,
        )
        if nvfp4_scale is None:
            return out
        fp4, scales = torch.ops.trtllm.fp4_quantize(out[1], nvfp4_scale, 16, False, False)
        return (*out, (fp4, scales.reshape(-1)))

    def is_valid(
        self,
        x_partial,
        residual: torch.Tensor,
        post_prev: torch.Tensor,
        comb_prev: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        allreduce,
        nvfp4_scale: Optional[torch.Tensor] = None,
    ) -> None:
        from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeUnfinalized, ObUnprojected

        if isinstance(x_partial, ObUnprojected):
            ob = x_partial
            n, k = ob.o_lat.shape
            assert ob.o_lat.dtype == torch.bfloat16 and ob.o_lat.is_contiguous() and 0 < n <= 16
            assert ob.weight.dtype == torch.float8_e4m3fn and ob.weight.shape == (
                residual.shape[-1],
                k,
            )
            assert ob.scale_lin.dtype == torch.uint8 and ob.scale_lin.shape == (
                ob.weight.shape[0],
                k // 32,
            )
            assert allreduce.nranks in (2, 4, 8) and post_prev is not None
            return
        moe = isinstance(x_partial, MoeUnfinalized)
        part = x_partial.shared if moe else x_partial
        hc_post_collapse_norm.is_valid(
            part, residual, post_prev, comb_prev, pre_mix, norm_weight, norm_eps
        )
        assert post_prev is not None, (
            "the all-reduce is of a sub-layer output: there is a post update to apply"
        )
        assert (
            allreduce.nranks in (2, 4, 8) or (allreduce.nranks == 16 and allreduce.mnnvl)
        ) and part.is_contiguous()
        assert nvfp4_scale is None or (
            nvfp4_scale.dtype == torch.float32 and nvfp4_scale.numel() == 1
        ), "nvfp4_scale is the fp32 [1] global scale of the NVFP4 copy"
        if moe:
            m = x_partial
            assert (
                m.fc2.dtype == torch.bfloat16
                and m.perm.dtype == torch.int32
                and m.perm.is_contiguous()
            )
            assert m.scales.shape == m.perm.shape and m.scales.is_contiguous()
            assert all(t.data_ptr() % 16 == 0 for t in (m.fc2, m.scales, m.perm, m.shared)), (
                "the kernel reads the MoE operands as 16-byte aligned tensors "
                "(a permutation viewed from a routing table needs the table's rows aligned)"
            )


hc_allreduce_post_collapse_norm = HcAllreducePostCollapseNorm()

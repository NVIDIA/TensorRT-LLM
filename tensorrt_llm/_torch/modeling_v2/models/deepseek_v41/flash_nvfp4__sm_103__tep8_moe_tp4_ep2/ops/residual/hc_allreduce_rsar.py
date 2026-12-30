# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tep8 MoE-finalize boundary over 8 or 16 ranks on SM107: one rsar v5 launch of `hc_allreduce_post_collapse_norm`,
within one BF16 rounding of the family op; a Lamport partial runs the kernel's `fc2_lamport` form (same bits)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.ops.residual.hc_allreduce_post_collapse_norm import (
    hc_allreduce_post_collapse_norm,
)
from tensorrt_llm._torch.modules.mhc.mhc_lowm import MoeUnfinalized

MAX_ROWS = 12  # the kernel's band (`rsar.MAX_ROWS`)
CTAS_PER_ROW = 5  # the kernel's cluster per token row (`rsar.K_CTAS`)
# Lamport FC2 calls of up to this many rows leave the boundary's clusters their SMs (one-request decode rows)
_RESERVE_MAX_ROWS = 6


def rsar_fits(allreduce, hidden: int, topk: int) -> bool:
    """Whether a layer's MoE-finalize boundary over `allreduce` takes the kernel (a setup-free predicate on the
    load-time workspace: the fabric ring of 8 or 16 ranks, the kernel's width and top-k, SM107)."""
    from tensorrt_llm._torch.kernels.blackwell.mhc import rsar as rsar_kernel

    return (
        allreduce is not None
        and allreduce.mnnvl
        and rsar_kernel.rsar_fits(allreduce.nranks, hidden, topk)
    )


def rsar_takes(x_partial, rows: int, rsar_rows: int) -> bool:
    """Whether a MoE-finalize boundary call takes the kernel: an unfinalized MoE partial (`MoeUnfinalized`) of 1 up
    to the layer's load-time `rsar_rows` rows (0: none)."""
    return isinstance(x_partial, MoeUnfinalized) and 0 < rows <= rsar_rows


def rsar_prime(allreduce, topk: int, scale_bf16: bool, fc2_lamport: bool = False) -> None:
    """Compile the kernel of this group now (load time, never under capture); `fc2_lamport`: its Lamport form."""
    from tensorrt_llm._torch.kernels.blackwell.mhc.rsar import prime
    from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

    prime(allreduce.nranks, topk, scale_bf16, TRTLLM_ENABLE_PDL, fc2_lamport)


def rsar_fc2_reserve_sms(rows: int) -> int:
    """SMs a Lamport FC2 of `rows` rows leaves free, so the boundary's clusters start polling its rows as soon as the
    FC2 releases them."""
    return rows * CTAS_PER_ROW if rows <= _RESERVE_MAX_ROWS else 0


class HcAllreduceRsar(OpWrapper):
    """`-> (residual_cur, h)` as `hc_allreduce_post_collapse_norm`, for an unfinalized MoE partial (`MoeUnfinalized`)
    of 1 to 12 rows over the boundary's MNNVL ring of 8 or 16 ranks on SM107, no quantized copy."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="TP16 decode: six MoE rows before the top-k combine, 16 ranks over four trays (fabric)",
            spec=dict(n=6, d=5120, world=16, moe=True),
        ),
        Cell(
            why="TP16 decode: eight MoE rows (the routing tables' limit), 16 ranks over four trays",
            spec=dict(n=8, d=5120, world=16, moe=True),
        ),
        Cell(
            why="TP16 LL decode: six MoE rows polled in the Lamport FC2 buffer, 16 ranks over four trays",
            spec=dict(n=6, d=5120, world=16, moe=True, lamport=True),
        ),
    )
    note = """
    A collective over the boundary's ring (every rank of the group in the same order). The 16-rank test compares it
    with the family op and with the FP32 rank-order reference on the same ring (needs an MPI job over four trays), and
    a Lamport partial with the form that waits first, bit for bit, also with the FC2 rows landing after the launch.
    `reference` is the family op's (which needs `allreduce.reference_sum`).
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from tensorrt_llm._torch.kernels.blackwell.mhc.rsar import rsar_forward
        from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

        m, mult, hidden = residual.shape
        res_flat = residual.reshape(m, mult * hidden).contiguous()
        fc2, scales, perm, shared = (
            x_partial.fc2,
            x_partial.scales,
            x_partial.perm,
            x_partial.shared,
        )
        pre = pre_mix.reshape(m, mult).to(torch.float32).contiguous()
        post = post_prev.reshape(m, mult).to(torch.float32).contiguous()
        comb = comb_prev.reshape(m, mult * mult).to(torch.float32).contiguous()
        weight = norm_weight.to(torch.bfloat16).contiguous().view(1, hidden)
        res_flat, post, comb, pre, weight, scales, perm, shared = [
            t.clone() if t.data_ptr() % 16 else t
            for t in (res_flat, post, comb, pre, weight, scales, perm, shared)
        ]
        # Lamport rows are polled where FC2 writes them
        if fc2.data_ptr() % 16 and not x_partial.lamport:
            fc2 = fc2.clone()
        out = torch.empty((m, hidden), dtype=torch.bfloat16, device=residual.device)
        res_out = torch.empty_like(res_flat)
        table = allreduce.prepare(allreduce.nranks * m * hidden * res_flat.element_size())
        rsar_forward(
            fc2, scales, perm, shared, res_flat, post, comb, pre, weight, res_out, out, table, float(norm_eps), m,
            allreduce.rank, allreduce.nranks, perm.shape[1], scales.dtype == torch.bfloat16, TRTLLM_ENABLE_PDL,
            x_partial.lamport,
        )  # fmt: skip
        return res_out.view(m, mult, hidden), out

    def reference(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """The family op's reference (the group's sum via `allreduce.reference_sum`, then the split boundary)."""
        return hc_allreduce_post_collapse_norm.reference(*args, **kwargs)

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
        hc_allreduce_post_collapse_norm.is_valid(
            x_partial, residual, post_prev, comb_prev, pre_mix, norm_weight, norm_eps, allreduce
        )
        assert isinstance(x_partial, MoeUnfinalized), "an unfinalized MoE partial"
        assert nvfp4_scale is None, "no quantized copy"
        assert 1 <= residual.shape[0] <= MAX_ROWS, f"1..{MAX_ROWS} rows"
        assert rsar_fits(allreduce, residual.shape[2], x_partial.perm.shape[1])
        assert x_partial.scales.dtype in (torch.bfloat16, torch.float32)
        if x_partial.lamport:
            assert x_partial.scales.dtype == torch.bfloat16, (
                "Lamport rows take BF16 routing weights"
            )
            assert x_partial.fc2.data_ptr() % 16 == 0, (
                "Lamport rows are polled in place: 16-byte aligned"
            )


hc_allreduce_rsar = HcAllreduceRsar()

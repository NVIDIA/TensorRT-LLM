# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP MoE finalize: each token's top-k expert outputs, read out of the expert runner's
permuted FC2 output and weighted, summed into its bf16 row. The same sum as the runner's own
finalize kernel, launched as a Triton kernel that reads each row's indices and weights once."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe._moe_finalize_kernel import moe_finalize_kernel, moe_finalize_row_kernel

#: Mistral Large 4: hidden 6144, top-4.
HIDDEN = 6144
TOPK = 4


def _launch_config(rows: int) -> tuple[int, int]:
    """``(BLOCK_H, num_warps)`` for ``rows`` tokens: one program per token and BLOCK_H columns."""
    return (2048, 4) if rows >= 512 else (1024, 4)


class MoeFinalize(OpWrapper):
    """``out[t] = sum_k weights[t, k] * permuted[idx[t, k]]`` over the k with ``idx[t, k] >= 0``,
    accumulated in fp32 in k order and rounded once to bf16: the expert runner's finalize of its
    ``do_finalize=False`` outputs (the permuted FC2 output and the expanded-to-permuted index
    map), with the routing weights the runner was called with. A token with no expert in this
    rank's window comes back +0.0.

    ``permuted`` is bf16 ``[permuted rows, hidden]`` with unit stride over hidden, ``idx`` int32
    and ``weights`` bf16 ``[rows, topk]``. Writes ``out`` (bf16 ``[rows, hidden]``, unit stride
    over hidden) and returns it.

    Fusion boundary: replaces the runner's finalize kernel; the runner's GEMMs are untouched.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep decode small-block path (rows < 512, BLOCK_H=1024)",
            spec=dict(rows=(1, 64, 256), local_experts=16),
        ),
        Cell(
            why="dep decode large-block path (rows >= 512, BLOCK_H=2048)",
            spec=dict(rows=(512, 1024), local_experts=16),
        ),
        Cell(
            why="dep prefill a2a skip_empty path (rows=4096, BLOCK_H=2048, skip_empty=True)",
            spec=dict(rows=(4096,), local_experts=16, skip_empty=True),
        ),
        Cell(
            why="dep sparse skip_zero_rows path (rows=256, BLOCK_H=1024, skip_zero_rows=True)",
            spec=dict(rows=(256,), local_experts=16, skip_zero_rows=True),
        ),
    )

    note = """
    Bits: accumulates in fp32 in k order and rounds once to bf16, bitwise equal to ``reference``
    and the runner's finalize kernel (each bf16*bf16 product is exact in fp32). When
    ``skip_empty=True`` or ``skip_zero_rows=True``, rows whose ``idx`` entries are all negative
    return immediately without writing ``out`` (for A2A combine payloads or sparse Lamport
    combines where unrouted rows are never read).

    Launch: one Triton program per token and ``BLOCK_H`` columns (1024 below 512 rows, 2048 from
    512 rows up) for ``skip_empty=False``, or one program per token looping ``BLOCK_H`` tiles for
    ``skip_empty=True``; 4 warps, PDL controlled by ``use_pdl``.

    Not certified: hidden widths not divisible by ``BLOCK_H``; NaN or infinite expert outputs.
    """

    def __call__(
        self,
        permuted: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        out: torch.Tensor,
        *,
        skip_zero_rows: bool = False,
        skip_empty: bool = False,
        use_pdl: bool = True,
    ) -> torch.Tensor:
        rows, topk = idx.shape
        hidden = out.shape[1]
        if rows:
            block_h, warps = _launch_config(rows)
            pdl = bool(use_pdl)
            if skip_empty:
                moe_finalize_row_kernel[(rows,)](
                    permuted,
                    permuted.stride(0),
                    idx,
                    weights,
                    out,
                    out.stride(0),
                    HIDDEN=hidden,
                    TOPK=topk,
                    BLOCK_H=block_h,
                    USE_PDL=pdl,
                    SKIP_EMPTY=True,
                    num_warps=warps,
                    launch_pdl=pdl,
                )
            else:
                moe_finalize_kernel[(rows, hidden // block_h)](
                    permuted,
                    permuted.stride(0),
                    idx,
                    weights,
                    out,
                    out.stride(0),
                    TOPK=topk,
                    BLOCK_H=block_h,
                    USE_PDL=pdl,
                    SKIP_EMPTY=bool(skip_zero_rows),
                    num_warps=warps,
                    launch_pdl=pdl,
                )
        return out

    def reference(
        self,
        permuted: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        out: torch.Tensor,
        *,
        skip_zero_rows: bool = False,
        skip_empty: bool = False,
        use_pdl: bool = True,
    ) -> torch.Tensor:
        """The k-ordered fp32 sum of the weighted rows, rounded to bf16."""
        del use_pdl
        hidden = out.shape[1]
        acc = torch.zeros(idx.shape[0], hidden, dtype=torch.float32, device=out.device)
        for k in range(idx.shape[1]):
            p = idx[:, k].long()
            rows = permuted[p.clamp_min(0), :hidden].float()
            acc = torch.where(
                (p >= 0)[:, None], torch.addcmul(acc, weights[:, k : k + 1].float(), rows), acc
            )
        res = acc.to(torch.bfloat16)
        if skip_empty or skip_zero_rows:
            return torch.where((idx >= 0).any(dim=1)[:, None], res, out)
        return res

    def is_valid(
        self,
        permuted: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        out: torch.Tensor,
        *,
        skip_zero_rows: bool = False,
        skip_empty: bool = False,
        use_pdl: bool = True,
    ) -> None:
        del skip_zero_rows, skip_empty, use_pdl
        assert permuted.dtype == torch.bfloat16 and permuted.stride(1) == 1, (
            f"permuted must be bf16 with unit stride over hidden; got {permuted.dtype}, "
            f"strides {tuple(permuted.stride())}"
        )
        assert idx.dtype == torch.int32 and weights.shape == idx.shape, (
            f"idx must be int32 and weights its shape; got {idx.dtype} {tuple(idx.shape)}, "
            f"{tuple(weights.shape)}"
        )
        assert out.dtype == torch.bfloat16 and out.shape[0] == idx.shape[0], (
            f"out must be bf16 [rows, hidden]; got {out.dtype} {tuple(out.shape)}"
        )
        hidden = out.shape[1]
        block_h = _launch_config(idx.shape[0])[0]
        assert hidden % block_h == 0 and permuted.shape[1] >= hidden, (
            f"hidden {hidden} must split into blocks of {block_h}"
        )


moe_finalize = MoeFinalize()

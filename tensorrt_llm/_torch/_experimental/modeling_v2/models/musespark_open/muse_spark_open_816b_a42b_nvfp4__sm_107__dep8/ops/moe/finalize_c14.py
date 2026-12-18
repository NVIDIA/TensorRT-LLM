# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``finalize_bf16`` with its sparse band on the C14 CUDA kernel (the ctx lever ``finalize_c14``).

The call is ``finalize_bf16``'s, argument for argument, so it replaces that op wherever ``finalize_in_workspace``
installed it (the flat chain's ``_d8_finalize`` and the BF16-expert layers' ``WorkspaceFinalize.op``). The ``sparse``
band (the built-in's above 512 dispatched rows: the prefill call) runs ``_finalize_c14``'s kernel when the call is the
one it takes (BF16 out of row stride 4,096, BF16 weights and gain, 16-B aligned gemm2 rows / index / out); every other
call (the tile and hoisted bands, any other layout) is ``finalize_bf16`` itself. Bitwise ``finalize_bf16``'s sparse
kernel: the C14 kernel reproduces its arithmetic operation for operation (``_finalize_c14/finalize_c14.cu``;
266/266 checks; a test re-checks it against this tree's Triton kernel).

``skip_unrouted`` (keyword, the ctx lever ``finalize_skip``; False everywhere else): the C14 kernel does not store the
rows of tokens without a local slot (every index of the row < 0 or >= the gemm2 rows): the lab's SKIP flag. Only for a
caller whose readers never read such a row (``finalize_skip``: a stock-dispatched round's combine region, every filled
receive slot of which has a local slot). Every other row is stored bit for bit as without it; a call the kernel does not
take stores every row (``finalize_bf16``).
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from .finalize_bf16 import HIDDEN, finalize_bf16


def takes(gemm2_output, index, weights, norm_weight, out, kernel) -> bool:
    """Whether the C14 kernel takes the call (else ``finalize_bf16`` runs it)."""
    return (
        kernel == "sparse"
        and out is not None
        and out.dtype == torch.bfloat16
        and out.dim() == 2
        and out.shape[1] == HIDDEN
        and out.stride(0) == HIDDEN
        and out.stride(1) == 1
        and gemm2_output.dtype == torch.bfloat16
        and gemm2_output.stride(-1) == 1
        and gemm2_output.shape[-1] >= HIDDEN
        and (gemm2_output.stride(0) * 2) % 16 == 0
        and gemm2_output.data_ptr() % 16 == 0
        and index.dtype == torch.int32
        and index.is_contiguous()
        and index.data_ptr() % 16 == 0
        and weights.dtype == torch.bfloat16
        and weights.is_contiguous()
        and norm_weight.dtype == torch.bfloat16
        and norm_weight.is_contiguous()
        and out.data_ptr() % 16 == 0
    )


class FinalizeC14(OpWrapper):
    """``finalize_bf16`` (same arguments, same result) with the sparse band on the C14 kernel."""

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        Cell(why="the sparse kernel's first row count (513)", spec=dict(rows=513)),
        Cell(why="the eager 8,000-token context step's 64,000 rows", spec=dict(rows=64000)),
        Cell(why="64,000 rows rounded up (65,536)", spec=dict(rows=65536)),
        Cell(
            why="sanitized pad rows (every slot -1) among real rows, written as zeros",
            spec=dict(rows=4096, pad_rows=True),
        ),
        Cell(why="the hoisted band (256 rows): finalize_bf16 itself", spec=dict(rows=256)),
    )

    def __call__(
        self,
        gemm2_output: torch.Tensor,
        expanded_idx_to_permuted_idx: torch.Tensor,
        routing_weights: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor],
        kernel: str,
        num_warps: int,
        pdl: bool,
        *,
        skip_unrouted: bool = False,
    ) -> torch.Tensor:
        rows = routing_weights.shape[0]
        if out is None and kernel == "sparse":
            out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=gemm2_output.device)
        index = expanded_idx_to_permuted_idx.reshape(-1)
        weights = routing_weights.reshape(-1)
        if rows == 0 or not takes(gemm2_output, index, weights, norm_weight, out, kernel):
            return finalize_bf16(
                gemm2_output,
                expanded_idx_to_permuted_idx,
                routing_weights,
                norm_weight,
                eps,
                out,
                kernel,
                num_warps,
                pdl,
            )
        from ._finalize_c14.library import library

        lib = library()
        rc = (lib.lib.dep8_fin_c14_skip if skip_unrouted else lib.lib.dep8_fin_c14)(
            gemm2_output.data_ptr(),
            gemm2_output.stride(0),
            gemm2_output.shape[0],
            index.data_ptr(),
            weights.data_ptr(),
            norm_weight.data_ptr(),
            out.data_ptr(),
            rows,
            float(eps),
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"finalize_c14: launch failed ({rc}): {lib.error()}")
        return out

    def reference(
        self,
        gemm2_output,
        expanded_idx_to_permuted_idx,
        routing_weights,
        norm_weight,
        eps,
        out,
        kernel,
        num_warps,
        pdl,
        *,
        skip_unrouted=False,
    ) -> torch.Tensor:
        """``finalize_bf16`` itself (the bitwise contract)."""
        ref_out = None if out is None else torch.empty_like(out)
        return finalize_bf16(
            gemm2_output,
            expanded_idx_to_permuted_idx,
            routing_weights,
            norm_weight,
            eps,
            ref_out,
            kernel,
            num_warps,
            pdl,
        )

    def is_valid(
        self,
        gemm2_output,
        expanded_idx_to_permuted_idx,
        routing_weights,
        norm_weight,
        eps,
        out,
        kernel,
        num_warps,
        pdl,
        *,
        skip_unrouted=False,
    ) -> None:
        finalize_bf16.is_valid(
            gemm2_output,
            expanded_idx_to_permuted_idx,
            routing_weights,
            norm_weight,
            eps,
            out,
            kernel,
            num_warps,
            pdl,
        )


def unrouted_rows(index: torch.Tensor, gemm2_rows: int) -> torch.Tensor:
    """The rows ``skip_unrouted`` does not store (bool ``[rows]``): every slot's index outside ``[0, gemm2_rows)``."""
    idx = index.reshape(-1, 8)
    return ~((idx >= 0) & (idx < gemm2_rows)).any(dim=1)


finalize_c14 = FinalizeC14()

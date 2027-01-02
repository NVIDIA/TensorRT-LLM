# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The absorbed value projection of a sparse MLA decode step, written row-major for o_proj.

``out[r, h * V : (h + 1) * V] = latent[r, h, :] @ w_v_t[h]`` (BF16 inputs, FP32
accumulation), and zero for rows that selected no key: one launch in place of a batched GEMM
that returns head-major ``[H, R, V]``, a transposing copy and a select over the result. The
target runs it on its generation rows with a rank's 16 heads (``MlaLayer.generation_partial``).
Calls of up to ``_PREFETCH_MAX_ROWS`` rows launch with programmatic dependent launch
(``TRTLLM_ENABLE_PDL``): a program starts reading its head's weight tile before the grid-dependency
wait and reads latent rows after it, with the same products in the same order.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..gemm.low_m_bf16_gemm import gb300_gemms

#: Calls of at most this many rows read their weight tiles before the grid-dependency wait; more rows
#: run more programs than the registers of the prefetched tiles leave room for.
_PREFETCH_MAX_ROWS = 32


@triton.jit(do_not_specialize=["R"])
def _latent_values_kernel(
    lat_ptr,
    w_ptr,
    keep_ptr,
    out_ptr,
    R,
    H: tl.constexpr,
    L: tl.constexpr,
    V: tl.constexpr,
    BR: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PREFETCH: tl.constexpr,
):
    h = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    r = tl.program_id(2) * BR + tl.arange(0, BR)
    rm = r < R
    acc = tl.zeros((BR, BN), tl.float32)
    if PREFETCH and L == 2 * BK:
        k = tl.arange(0, BK)
        w_rows = w_ptr + (h * L + k[:, None]) * V + n[None, :]
        b0 = tl.load(w_rows)
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        lat_rows = lat_ptr + (r[:, None] * H + h) * L + k[None, :]
        acc = tl.dot(tl.load(lat_rows, mask=rm[:, None], other=0.0), b0)
        acc = tl.dot(
            tl.load(lat_rows + BK, mask=rm[:, None], other=0.0), tl.load(w_rows + BK * V), acc
        )
    elif PREFETCH:
        tl.static_assert(L == 4 * BK, "the weight tile is read as four K steps")
        k = tl.arange(0, BK)
        # The head's weight tile before the grid-dependency wait, the latent rows after it.
        w_rows = w_ptr + (h * L + k[:, None]) * V + n[None, :]
        b0 = tl.load(w_rows)
        b1 = tl.load(w_rows + BK * V)
        b2 = tl.load(w_rows + 2 * BK * V)
        b3 = tl.load(w_rows + 3 * BK * V)
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        lat_rows = lat_ptr + (r[:, None] * H + h) * L + k[None, :]
        acc += tl.dot(tl.load(lat_rows, mask=rm[:, None], other=0.0), b0)
        acc += tl.dot(tl.load(lat_rows + BK, mask=rm[:, None], other=0.0), b1)
        acc += tl.dot(tl.load(lat_rows + 2 * BK, mask=rm[:, None], other=0.0), b2)
        acc += tl.dot(tl.load(lat_rows + 3 * BK, mask=rm[:, None], other=0.0), b3)
    else:
        for k0 in range(0, L, BK):
            k = k0 + tl.arange(0, BK)
            a = tl.load(
                lat_ptr + (r[:, None] * H + h) * L + k[None, :], mask=rm[:, None], other=0.0
            )
            b = tl.load(w_ptr + (h * L + k[:, None]) * V + n[None, :])
            acc += tl.dot(a, b)
    keep = tl.load(keep_ptr + r, mask=rm, other=0) != 0
    acc = tl.where(keep[:, None], acc, 0.0)
    tl.store(
        out_ptr + r[:, None] * (H * V) + h * V + n[None, :], acc.to(tl.bfloat16), mask=rm[:, None]
    )


class LatentValues(OpWrapper):
    """``latent`` BF16 [R, H, L], ``w_v_t`` BF16 [H, L, V], ``keep`` bool [R] -> BF16 [R, H * V]."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="MTP-3 verify of one request", spec=dict(r=4, h=16, l=512, v=256)),
        Cell(why="MTP-3 verify of eight requests", spec=dict(r=32, h=16, l=512, v=256)),
        Cell(why="CUDA-graph batch of 64 verify requests", spec=dict(r=256, h=16, l=512, v=256)),
    )

    def __call__(
        self, latent: torch.Tensor, w_v_t: torch.Tensor, keep: torch.Tensor
    ) -> torch.Tensor:
        rows, heads, lat = latent.shape
        v = w_v_t.shape[2]
        out = torch.empty((rows, heads * v), dtype=torch.bfloat16, device=latent.device)
        prefetch = rows <= _PREFETCH_MAX_ROWS
        wide = prefetch and v % 64 == 0 and lat == 512 and gb300_gemms()
        bn = 64 if wide else 32
        _latent_values_kernel[(heads, v // bn, triton.cdiv(rows, 16))](
            latent,
            w_v_t,
            keep,
            out,
            rows,
            heads,
            lat,
            v,
            16,
            bn,
            lat // 2 if wide else lat // 4 if prefetch else 128,
            prefetch,
            num_warps=4,
            num_stages=4,
            launch_pdl=prefetch and get_env_enable_pdl(),
        )
        return out

    def reference(
        self, latent: torch.Tensor, w_v_t: torch.Tensor, keep: torch.Tensor
    ) -> torch.Tensor:
        with true_fp32_matmul():
            out = torch.einsum("rhl,hlv->rhv", latent.float(), w_v_t.float())
        out = torch.where(keep[:, None, None], out, 0.0)
        return out.reshape(latent.shape[0], -1).to(torch.bfloat16)

    def is_valid(self, latent: torch.Tensor, w_v_t: torch.Tensor, keep: torch.Tensor) -> None:
        assert latent.dtype == torch.bfloat16 and latent.is_contiguous() and latent.dim() == 3
        rows, heads, lat = latent.shape
        # The kernel reads w_v_t at (h * L + k) * V + n and takes H, L and V from latent and
        # w_v_t separately: a weight of other heads or another latent width is read misaligned.
        assert w_v_t.dtype == torch.bfloat16 and w_v_t.is_contiguous() and w_v_t.dim() == 3
        assert w_v_t.shape[:2] == (heads, lat), (
            f"w_v_t must be [{heads}, {lat}, V] for latent {tuple(latent.shape)}; "
            f"got {tuple(w_v_t.shape)}"
        )
        assert keep.dtype == torch.bool and keep.shape == (rows,)
        # Whole 32-column tiles of V and 128-wide K steps (four with the prefetch), with no masks
        # on either.
        assert w_v_t.shape[2] % 32 == 0 and lat % 128 == 0
        assert rows > _PREFETCH_MAX_ROWS or lat == 512, "the prefetch reads four 128-wide K steps"


latent_values = LatentValues()

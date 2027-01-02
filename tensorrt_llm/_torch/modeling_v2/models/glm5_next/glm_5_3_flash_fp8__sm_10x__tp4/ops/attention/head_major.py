# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 casts of head-major ``[H, R, D]`` batched-GEMM outputs into row-major ``[R, H * D]``.

The small GB300 query path fuses the per-head dot with its cast. Other paths use
``torch.bmm`` over the heads, which returns
head-major tensors: the query into the latent space (generation rows with a rank's 16 heads,
sequence-parallel context rows with all 64) and the context rows' latent output into the value
space. Each consumer wants the rows contiguous and in FP8, so each cast reads the head-major
tensor once and writes the row-major FP8 copy, in place of a transposing copy followed by the
cast.

``saturate_fp8``: the attention query, ``clamp(+-448)`` then E4M3 (the sparse attention takes an
E4M3 query).

``quantize_1x128``: the context rows' o_proj input, the 1 x 128 block quantization
``fp8_quantize_1x128`` computes (scale ``448 / amax`` with ``amax`` floored at BF16 ``1e-10``,
FP32 product, saturating E4M3), with its K-block-major ``[H * D / 128, R]`` FP32 dequantization
scales.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..quantization.fp8_quantize_1x128 import fp8_quantize_1x128

_FP8_MAX = 448.0


@triton.jit(do_not_specialize=["R"])
def _saturate_kernel(x_ptr, out_ptr, R, H: tl.constexpr, D: tl.constexpr, BR: tl.constexpr):
    h = tl.program_id(1)
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    d = tl.arange(0, D)
    mask = (r < R)[:, None]
    x = tl.load(x_ptr + (h * R + r[:, None]).to(tl.int64) * D + d[None, :], mask=mask)
    x = tl.minimum(tl.maximum(x.to(tl.float32), -448.0), 448.0)
    tl.store(
        out_ptr + (r[:, None].to(tl.int64) * H + h) * D + d[None, :], x.to(tl.float8e4nv), mask=mask
    )


@triton.jit(do_not_specialize=["R"])
def _quantize_kernel(
    x_ptr, out_ptr, scale_ptr, R, H: tl.constexpr, D: tl.constexpr, BR: tl.constexpr
):
    h = tl.program_id(1)
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mask = (r < R)[:, None, None]
    d = tl.arange(0, D).reshape(D // 128, 128)
    x = tl.load(x_ptr + (h * R + r[:, None, None]).to(tl.int64) * D + d[None, :, :], mask=mask)
    # The floor is 1e-10 rounded to BF16, as the quantizer compares in BF16.
    amax = tl.maximum(tl.max(tl.abs(x), axis=2).to(tl.float32), 1.000444171950221e-10)
    quant = tl.math.div_rn(tl.full(amax.shape, 448.0, tl.float32), amax)
    q = (x.to(tl.float32) * quant[:, :, None]).to(tl.float8e4nv)
    tl.store(out_ptr + (r[:, None, None].to(tl.int64) * H + h) * D + d[None, :, :], q, mask=mask)
    blk = h * (D // 128) + tl.arange(0, D // 128)
    dequant = tl.math.div_rn(tl.full(quant.shape, 1.0, tl.float32), quant)
    tl.store(scale_ptr + blk[None, :] * R + r[:, None], dequant, mask=(r < R)[:, None])


class SaturateFp8(OpWrapper):
    """``clamp(x, -448, 448)`` as E4M3, ``[H, R, D]`` BF16 -> ``[R, H, D]``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="MLA generation query, one draft row, 16 heads", spec=dict(h=16, r=1, d=512)),
        Cell(
            why="MLA generation query, MTP-3 verify of one request, 16 heads",
            spec=dict(h=16, r=4, d=512),
        ),
        Cell(
            why="MLA generation query, MTP-3 verify of eight requests, 16 heads",
            spec=dict(h=16, r=32, d=512),
        ),
        Cell(why="MLA context query, 13K prompt / 4 ranks", spec=dict(h=64, r=3328, d=512)),
        Cell(why="MLA context query, ragged rows", spec=dict(h=64, r=517, d=512)),
        Cell(why="MLA context query, 37-token prompt / 4 ranks", spec=dict(h=64, r=10, d=512)),
    )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        h, r, d = x.shape
        out = torch.empty((r, h, d), dtype=torch.float8_e4m3fn, device=x.device)
        _saturate_kernel[(triton.cdiv(r, 8), h)](x, out, r, h, d, 8, num_warps=4)
        return out

    def reference(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(0, 1).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)

    def is_valid(self, x: torch.Tensor) -> None:
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.dim() == 3
        assert x.shape[2] % 128 == 0


class Quantize1x128(OpWrapper):
    """``fp8_quantize_1x128`` of ``x.transpose(0, 1).reshape(R, H * D)`` for ``[H, R, D]`` BF16:
    E4M3 ``[R, H * D]`` and FP32 ``[H * D / 128, R]``."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="MLA context values, 13K prompt / 4 ranks", spec=dict(h=64, r=3328, d=256)),
        Cell(why="MLA context values, ragged rows", spec=dict(h=64, r=517, d=256)),
        Cell(why="MLA context values, 37-token prompt / 4 ranks", spec=dict(h=64, r=10, d=256)),
    )

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, r, d = x.shape
        out = torch.empty((r, h * d), dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty((h * d // 128, r), dtype=torch.float32, device=x.device)
        _quantize_kernel[(triton.cdiv(r, 8), h)](x, out, scale, r, h, d, 8, num_warps=4)
        return out, scale

    def reference(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``fp8_quantize_1x128``'s plain-torch reference on the row-major copy."""
        h, r, d = x.shape
        return fp8_quantize_1x128.reference(x.transpose(0, 1).reshape(r, h * d))

    def is_valid(self, x: torch.Tensor) -> None:
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.dim() == 3
        assert x.shape[2] % 128 == 0


saturate_fp8 = SaturateFp8()
quantize_1x128 = Quantize1x128()


@triton.jit(do_not_specialize=["rows"])
def _absorb_query_kernel(q, w, out, rows):
    h = tl.program_id(0)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    r = tl.program_id(2) * 16 + tl.arange(0, 16)
    k = tl.arange(0, 128)
    weights = w + (h * 256 + k[:, None]) * 512 + n[None, :]
    b0 = tl.load(weights)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    qp = q + (r[:, None] * 16 + h) * 256 + k[None, :]
    a = tl.load(qp, mask=r[:, None] < rows, other=0.0)
    acc = tl.dot(a, b0)
    b = tl.load(weights + 128 * 512)
    a = tl.load(qp + 128, mask=r[:, None] < rows, other=0.0)
    acc = tl.dot(a, b, acc)
    dst = out + (r[:, None] * 16 + h) * 512 + n[None, :]
    # The absorbed query rounds to BF16 before the saturating cache cast.
    x = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(dst, tl.clamp(x, -448.0, 448.0).to(tl.float8e4nv), mask=r[:, None] < rows)


@triton.jit
def _prefetch_output_kernel(w):
    # Each warp hints 256 KiB to L2. The grid covers the first half of the output weight.
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    ptr = w + (tl.program_id(0) * 32 + tl.arange(0, 32)) * 4096
    tl.inline_asm_elementwise(
        "cp.async.bulk.prefetch.L2.global [$1], $2; mov.u32 $0, 0;",
        "=r,l,r",
        [ptr, 8192],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


class AbsorbQueryFp8(OpWrapper):
    """BF16 ``q [R, 16, 256]`` times per-head BF16 ``w_k [16, 256, 512]`` into
    token-major E4M3 ``[R, 16, 512]``, with a BF16 rounding before saturation.
    The BF16 output projection ``output_weight [hidden, 4096]`` is only prefetched."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(why="one draft row", spec=dict(rows=1)),
        Cell(why="five verify windows and a partial second tile", spec=dict(rows=20)),
    )
    note = "One CTA per head and 16 x 64 tile, using a contiguous rank-local key shard."

    def __call__(
        self, q: torch.Tensor, w_k: torch.Tensor, output_weight: torch.Tensor
    ) -> torch.Tensor:
        out = q.new_empty((q.shape[0], 16, 512), dtype=torch.float8_e4m3fn)
        _absorb_query_kernel[(16, 8, triton.cdiv(len(q), 16))](
            q, w_k, out, len(q), num_warps=4, launch_pdl=get_env_enable_pdl()
        )
        if (
            len(q) <= 8
            and output_weight.shape == (4096, 4096)
            and output_weight.is_contiguous()
            and output_weight.data_ptr() % 16 == 0
        ):
            _prefetch_output_kernel[(64,)](
                output_weight, num_warps=1, launch_pdl=get_env_enable_pdl()
            )
        return out

    def reference(
        self, q: torch.Tensor, w_k: torch.Tensor, output_weight: torch.Tensor
    ) -> torch.Tensor:
        return saturate_fp8.reference(torch.bmm(q.transpose(0, 1), w_k))

    def is_valid(self, q: torch.Tensor, w_k: torch.Tensor, output_weight: torch.Tensor) -> None:
        assert output_weight.dtype == torch.bfloat16 and output_weight.device == q.device
        assert q.is_contiguous() and q.dtype == torch.bfloat16 and q.ndim == 3
        assert q.shape[1:] == (16, 256) and 0 < q.shape[0] <= 32
        assert w_k.is_contiguous() and w_k.dtype == torch.bfloat16
        assert w_k.shape == (16, 256, 512)


absorb_query_fp8 = AbsorbQueryFp8()

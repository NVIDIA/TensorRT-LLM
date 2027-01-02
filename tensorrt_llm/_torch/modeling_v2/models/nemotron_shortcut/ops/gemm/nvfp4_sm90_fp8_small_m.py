# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibrated FP8 projections of the NVFP4 SM90 ModelCore, with a kernel for few tokens.

The checkpoint of that ModelCore keeps some projections (attention Q/K/V and O, the index
Q/K, the MoE latent projections, the output head) in FP8 with a scalar input scale and a
scalar weight scale. `Fp8SmallMProjectionSm90` projects BF16 rows with one to three such
weights that read the same input, Q, K and V for example, and returns their outputs side by
side. Both branches quantize the input with the calibrated input scale of each weight, as
``fp8.Fp8ProjectionSm90`` does:

* a step with at most ``max_rows`` tokens runs the CuTe DSL kernel of
  ``kernels/nvfp4_sm90_small_m/fp8_tc.py``, one launch for all weights;
* any other step runs ``fp8.Fp8ProjectionSm90`` for each weight and concatenates the
  outputs.

The ModelCore fixes ``max_rows`` for each projection at load with `fp8_small_m_max_rows`.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Sequence
from types import ModuleType

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ..spans import one_device, plain_bits
from .fp8 import fp8_projection_sm90

__all__ = [
    "Fp8SmallMProjectionSm90",
    "fp8_small_m_configs",
    "fp8_small_m_max_rows",
    "fp8_small_m_projection",
    "precompile_fp8_small_m",
]

#: Weights that one call takes; the kernel reads at most three.
_MAX_SEGMENTS = 3
#: Rows of each weight and K of the kernel tiles.
_ROW_ALIGN = 16
_K_ALIGN = 64
#: The most tokens of the kernel: three tiles of the 8 tokens of one m16n8k16 MMA.
_MAX_ROWS = 24
#: Above this many output columns, only steps with up to `_WIDE_MAX_ROWS` tokens take the
#: kernel. An output head of 65568 columns, for example.
_WIDE_N = 8192
_WIDE_MAX_ROWS = 8
#: Above 8 tokens, the kernel runs 16 warps per CTA only for K at or above this and at most
#: `_SPLIT_K_MAX_N` output columns; otherwise 8, which fit more CTAs on an SM.
_SPLIT_K_MIN_K = 4096
_SPLIT_K_MAX_N = 4096


def fp8_small_m_max_rows(segment_rows: Sequence[int], k: int) -> int:
    """Return the most tokens of a step that takes the kernel for these weight shapes.

    ``segment_rows`` holds N of each weight, which all have K columns. 0 means that no
    step takes the kernel: more than three weights, an N that is not a multiple of 16 or a K
    that is not a multiple of 64.
    """
    if (
        not 1 <= len(segment_rows) <= _MAX_SEGMENTS
        or any(n <= 0 or n % _ROW_ALIGN for n in segment_rows)
        or k <= 0
        or k % _K_ALIGN
    ):
        return 0
    return _WIDE_MAX_ROWS if sum(segment_rows) > _WIDE_N else _MAX_ROWS


def _config(rows: int, n_total: int, k: int) -> tuple[int, int]:
    """Return ``(m_tiles, num_warps)`` of the kernel for a step with ``rows`` tokens."""
    m_tiles = (rows + 7) // 8
    if rows <= 8:
        num_warps = 8 if n_total > _WIDE_N else 16
    else:
        num_warps = 16 if (k >= _SPLIT_K_MIN_K and n_total <= _SPLIT_K_MAX_N) else 8
    return m_tiles, num_warps


def fp8_small_m_configs(n_total: int, k: int, max_rows: int) -> frozenset[tuple[int, int]]:
    """Return the kernel variants that steps of 1 to ``max_rows`` tokens run for this shape."""
    return frozenset(_config(rows, n_total, k) for rows in range(1, max_rows + 1))


@functools.cache
def _kernels() -> ModuleType:
    """Import the kernel module at its first use; it imports CuTe DSL."""
    from ...kernels.nvfp4_sm90_small_m import fp8_tc

    return fp8_tc


def precompile_fp8_small_m(device: torch.device, configs: Iterable[tuple[int, int]]) -> None:
    """Compile the kernel variants ``configs`` on ``device``.

    Call this at load, before CUDA graph capture. A kernel call of a variant that is not
    compiled raises RuntimeError.
    """
    _kernels().precompile(device, configs)


def _quantize_reference(x: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
    """E4M3 ``x`` as ``static_quantize_e4m3_per_tensor``: ``1 / s`` and the product in FP32."""
    factor = 1.0 / input_scale.float().reshape(())
    return (x.float() * factor).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


class Fp8SmallMProjectionSm90(OpWrapper):
    """``cat_s(bf16(e4m3(x / s_x[s]) @ W_s.T * s_x[s] * s_w[s]))`` for BF16 ``x`` ``[M, K]``."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="kernel at M=1 for an output head wider than 8192 columns: 8 warps per CTA",
            spec=dict(rows=1, segments=(8208,), k=1024, max_rows=8),
        ),
        Cell(
            why="kernel at M=8, the token limit of a head wider than 8192 columns",
            spec=dict(rows=8, segments=(8208,), k=1024, max_rows=8),
        ),
        Cell(
            why="per-weight cuBLAS at M=9, above the limit of a wide head",
            spec=dict(rows=9, segments=(8208,), k=1024, max_rows=8),
        ),
        Cell(
            why="kernel at M=5 for the TP4 Q, K and V weights with three input scales: each CTA "
            "reads the scales of its own segment, and the outputs lie side by side",
            spec=dict(rows=5, segments=(2048, 256, 256), k=5632, max_rows=24),
        ),
        Cell(
            why="kernel at M=24, its token limit, for the TP4 index Q and K weights: three "
            "token tiles, 16 warps per CTA",
            spec=dict(rows=24, segments=(128, 128), k=5632, max_rows=24),
        ),
        Cell(
            why="per-weight cuBLAS and concatenation at M=25, above the token limit",
            spec=dict(rows=25, segments=(2048, 256, 256), k=5632, max_rows=24),
        ),
        Cell(
            why="kernel at M=9 for the TP4 O projection, K=2048: two token tiles, 8 warps",
            spec=dict(rows=9, segments=(5632,), k=2048, max_rows=24),
        ),
        Cell(
            why="kernel at M=16 for the TP4 MoE latent up projection, K=1536",
            spec=dict(rows=16, segments=(5632,), k=1536, max_rows=24),
        ),
        Cell(
            why="kernel at M=3 for the TP4 MoE latent down projection; inputs far above "
            "448 * s_x saturate to +-448 as in the native quantization",
            spec=dict(rows=3, segments=(1536,), k=5632, max_rows=24, saturate=True),
        ),
        Cell(
            why="max_rows=0 keeps every step on per-weight cuBLAS, as for a shape the kernel "
            "does not take",
            spec=dict(rows=4, segments=(256,), k=5632, max_rows=0),
        ),
    )

    note = """
    Preconditions: `x` BF16 `[M, K]`. `weights` holds one to three E4M3 `[N_s, K]` weights,
    contiguous, 16-byte aligned, each N_s a multiple of 16; `input_scales` and
    `weight_scales` hold an FP32 tensor with one element for each weight, on the device.
    `max_rows` is 0 or at most `fp8_small_m_max_rows` of the weight shapes; with a positive
    `max_rows`, `precompile_fp8_small_m` has compiled `fp8_small_m_configs` of the shape.

    Selection by shape: a step with 1 to `max_rows` tokens runs the kernel; any other step
    runs `fp8.Fp8ProjectionSm90` for each weight. Both quantize `x` with the input scale of
    each weight as `static_quantize_e4m3_per_tensor` does, so both compute the same exact
    products. The kernel sums them in FP32 in an order that depends on K, the warps per CTA
    and nothing else, and multiplies the sum by s_x and then s_w in FP32; cuBLAS sums in its
    own FP32 order. The kernel has no atomics: two calls on the same input give the same
    bits, with or without a CUDA graph. The warps per CTA change at 8 tokens for some
    shapes, so the bits of a token can differ between steps of at most 8 and of more tokens.

    Hard limits
      x        the kernel reads a contiguous, 16-byte aligned `x`; the op copies one that
               is not
      output   row-contiguous BF16 `[M, sum N_s]`
      kernels  a kernel call of a variant that `precompile_fp8_small_m` did not compile
               raises RuntimeError
    """

    def __call__(
        self,
        x: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        input_scales: tuple[torch.Tensor, ...],
        weight_scales: tuple[torch.Tensor, ...],
        max_rows: int,
    ) -> torch.Tensor:
        rows = x.shape[0]
        if 0 < rows <= max_rows:
            xc = x.contiguous()
            if xc.data_ptr() % 16:
                xc = xc.clone()
            n_total = sum(weight.shape[0] for weight in weights)
            config = _config(rows, n_total, x.shape[1])
            return _kernels().run(config, xc, weights, input_scales, weight_scales)
        outputs = [
            fp8_projection_sm90(x, weight, input_scale, weight_scale)
            for weight, input_scale, weight_scale in zip(
                weights, input_scales, weight_scales, strict=True
            )
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)

    def reference(
        self,
        x: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        input_scales: tuple[torch.Tensor, ...],
        weight_scales: tuple[torch.Tensor, ...],
        max_rows: int,
    ) -> torch.Tensor:
        """Quantize as the native op, multiply in true FP32, scale and round once per weight.

        ``max_rows`` selects the kernel; both branches compute this result.
        """
        del max_rows
        outputs = []
        with true_fp32_matmul():
            for weight, input_scale, weight_scale in zip(
                weights, input_scales, weight_scales, strict=True
            ):
                packed = _quantize_reference(x, input_scale)
                product = packed.float() @ weight.float().T
                outputs.append(
                    (
                        product * input_scale.float().reshape(()) * weight_scale.float().reshape(())
                    ).to(x.dtype)
                )
        return torch.cat(outputs, dim=-1)

    def is_valid(
        self,
        x: torch.Tensor,
        weights: tuple[torch.Tensor, ...],
        input_scales: tuple[torch.Tensor, ...],
        weight_scales: tuple[torch.Tensor, ...],
        max_rows: int,
    ) -> None:
        # The kernel reads the weights and scales through raw pointers; it checks neither
        # shapes, strides nor dtypes of them.
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        assert 1 <= len(weights) <= _MAX_SEGMENTS
        assert len(input_scales) == len(weight_scales) == len(weights)
        k = x.shape[1]
        for weight, input_scale, weight_scale in zip(
            weights, input_scales, weight_scales, strict=True
        ):
            assert weight.ndim == 2 and weight.dtype == torch.float8_e4m3fn
            assert weight.shape[1] == k and weight.is_contiguous()
            assert weight.shape[0] % _ROW_ALIGN == 0 and weight.data_ptr() % 16 == 0
            for scale in (input_scale, weight_scale):
                assert scale.dtype == torch.float32 and scale.numel() == 1
        tensors = (x, *weights, *input_scales, *weight_scales)
        # `contiguous` keeps a negated view of `x`, and the kernel reads its stored bits.
        assert plain_bits(*tensors), (
            "the kernel reads the stored bits: no negated or conjugated view"
        )
        assert one_device(*tensors), "the kernel reads every tensor on one device"
        # A larger max_rows sends a shape to the kernel that its tiles do not cover.
        assert 0 <= max_rows <= fp8_small_m_max_rows([weight.shape[0] for weight in weights], k)


fp8_small_m_projection = Fp8SmallMProjectionSm90()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ops of the Hopper (SM90) W8A8 recipe: E4M3 weights with FP8 activations.

A target converts the checkpoint's MXFP8 tensors to these formats at load
(``fp8_rowwise_from_mxfp8``, ``fp8_block128_from_mxfp8``). Rowwise projections quantize
activations per token; routed experts quantize them per 1 x 128 slice. The plain-Torch
references repeat the scale floor, the division or multiplication and the saturating round to
nearest of the kernel that quantizes each activation.

With ``small_m_w8a16`` (a load-time choice of the target), the rowwise projections of up to
W8A16_MAX_ROWS rows run ``Fp8RowwiseW8A16Sm90`` instead. Its CuTe DSL kernels in
``kernels/w8a16_gemv.py`` and ``kernels/w8a16_tc.py`` read the BF16 activations as they are
(W8A16).
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass
from typing import Any

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.moe.fused_moe.fused_moe_triton_fp8_block_scale import moe_align_block_size

from ..moe import soft_clamped_relu2
from .kernels.w8a8 import (
    ACT_AMAX_FLOOR,
    EXPERT_BLOCK_M,
    SCALE_BLOCK,
    SMALL_M_BLOCK_N,
    SMALL_M_MIN_BLOCK_K,
    TOKEN_SCALE_FLOOR,
    grouped_block128_gemm,
    moe_local_bins,
    moe_topk_sum,
    moe_up_aligned,
    moe_up_fused,
    rowwise_small_m,
)

__all__ = [
    "ROW_ALIGN",
    "Fp8Block128ExpertsSm90",
    "Fp8RowwiseProjectionSm90",
    "Fp8RowwiseW8A16Sm90",
    "fp8_block128_from_mxfp8",
    "fp8_rowwise_from_mxfp8",
    "rowwise_rows",
]

_FP8_MAX = 448.0
#: Most activation rows the small-M kernel takes; more rows run torch._scaled_mm.
SMALL_M_MAX_ROWS = 128
#: Byte alignment of one BF16 pair, the narrowest read of ``fp8_quantize_1x128``.
_QUANT_INPUT_ALIGN = 4
# The default W8A16 recipe imports this module too. The floors name their dtype and device, so
# torch's defaults at import time (FP16, BF16, the meta device) do not change them. The
# per-token floor TOKEN_SCALE_FLOOR comes from the kernels module.
#: ``fp8_quantize_1x128`` clamps the BF16 group amax to BF16(1e-10f).
GROUP_AMAX_FLOOR = torch.tensor(1e-10, dtype=torch.float32, device="cpu").to(torch.bfloat16).item()


@dataclass(frozen=True)
class RowwiseTable:
    """Shape boundaries of the rowwise projection's kernels, the one place to recalibrate.

    A projection of a few rows streams its weight once, so a launch is as fast as the HBM
    bandwidth its programs reach. The defaults are set for a 132-SM GPU. N counts tiles of the 64
    weight rows of one program; K counts steps of 256, or of 128 when 256 does not divide K. The
    fields are constants, and the SM count is read once per device. Every call therefore picks
    its kernel from the host-side shape alone, and a CUDA graph replays the launches it captured.
    """

    #: Most rows that split K at any N. More rows, up to SMALL_M_MAX_ROWS, take the small-M
    #: kernel only at a narrow N.
    split_max_rows: int = 64
    #: Most N tiles at which more than ``split_max_rows`` rows can split K. A wider projection
    #: of that many rows keeps K whole up to ``wide_max_k`` and runs torch._scaled_mm above.
    wide_max_tiles: int = 64
    #: Most K of the small-M kernel for more than ``split_max_rows`` rows over a wide N.
    wide_max_k: int = 1024
    #: N tiles per SM from which up to ``split_max_rows`` rows keep K whole: the tiles alone
    #: keep the SMs busy.
    unsplit_tiles_per_sm: float = 1.5
    #: Programs per SM that a split launch aims for, by rows: each (rows, programs) entry
    #: holds up to that many rows. More rows load more per K step, so fewer programs suffice.
    split_programs_per_sm: tuple[tuple[int, float], ...] = ((32, 2.0), (64, 1.0), (128, 0.5))
    #: Fewest K steps that K is split over.
    min_k_steps: int = 8
    #: K steps per split, on average, at the most splits.
    k_steps_per_split: float = 2.75

    def __post_init__(self) -> None:
        assert 0 <= self.split_max_rows <= SMALL_M_MAX_ROWS and self.wide_max_tiles >= 0
        assert self.unsplit_tiles_per_sm > 0 and self.wide_max_k >= 0
        assert self.split_programs_per_sm[-1][0] >= SMALL_M_MAX_ROWS
        assert all(programs > 0 for _, programs in self.split_programs_per_sm)
        # Every split keeps two K steps, so the split kernel can step 256 wide when 256 divides K.
        assert self.min_k_steps >= 1 and self.k_steps_per_split >= 2


ROWWISE_TABLE = RowwiseTable()


def _cdiv(a: float, b: int) -> int:
    return int(-(-a // b))


@functools.cache
def _sm_count(device: torch.device) -> int:
    """SMs of a CUDA device, read at its first rowwise projection and kept."""
    return torch.cuda.get_device_properties(device).multi_processor_count


# ------------------------------------------------------------------ the weight formats

#: Row padding and column alignment of rowwise weights (torch._scaled_mm alignment).
ROW_ALIGN = 16
_UE8M0_NAN = 255


def rowwise_rows(rows: int) -> int:
    """Rows of a rowwise E4M3 weight: the logical rows padded to ROW_ALIGN."""
    return -(-rows // ROW_ALIGN) * ROW_ALIGN


def _exponent_scale(exponents: torch.Tensor) -> torch.Tensor:
    """FP32 power of two for each UE8M0 exponent; 255 encodes NaN."""
    return torch.where(
        exponents == _UE8M0_NAN,
        torch.full_like(exponents, float("nan"), dtype=torch.float32),
        torch.exp2((exponents - 127).float()),
    )


def _shift_blocks(
    weight: torch.Tensor, exponents: torch.Tensor, shared: torch.Tensor
) -> torch.Tensor:
    """Re-express each 32-element E4M3 block relative to a larger shared exponent.

    The relative factor is a power of two at most 1. An element changes only when the shift
    moves it below the E4M3 normal range, where it rounds to the subnormal grid.
    """
    *lead, k = weight.shape
    relative = torch.exp2((exponents - shared).float())
    shifted = weight.float().reshape(*lead, k // 32, 32) * relative[..., None]
    return shifted.reshape(*lead, k).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)


def fp8_rowwise_from_mxfp8(
    weight: torch.Tensor, scales: torch.Tensor, padded_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert linear MXFP8 ``[N, K]`` E4M3 and ``[N, K // 32]`` UE8M0 to rowwise E4M3.

    Each row takes the largest exponent of its blocks as its power-of-two scale. Rows are
    zero-padded to ``padded_rows``, with scale 1 on the padding.

    Returns:
        ``[padded_rows, K]`` E4M3 weights and ``[1, padded_rows]`` FP32 row scales.
    """
    rows, k = weight.shape
    exponents = scales.to(torch.int32)
    shared = exponents.amax(dim=1, keepdim=True)
    q = torch.zeros((padded_rows, k), dtype=torch.float8_e4m3fn, device=weight.device)
    q[:rows] = _shift_blocks(weight, exponents, shared)
    row_scales = torch.ones((1, padded_rows), dtype=torch.float32, device=weight.device)
    row_scales[0, :rows] = _exponent_scale(shared.squeeze(1))
    return q, row_scales


def fp8_block128_from_mxfp8(
    weight: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert linear MXFP8 ``[..., N, K]`` E4M3 and UE8M0 scales to 128 x 128 block E4M3.

    Each 128 x 128 block takes the largest exponent of its 128 x 4 MXFP8 blocks as its
    power-of-two scale. N and K must be multiples of 128.

    Returns:
        ``[..., N, K]`` E4M3 weights and ``[..., N // 128, K // 128]`` FP32 block scales.
    """
    *bank, n, k = weight.shape
    exponents = scales.to(torch.int32)
    tiles = exponents.reshape(
        *bank, n // SCALE_BLOCK, SCALE_BLOCK, k // SCALE_BLOCK, SCALE_BLOCK // 32
    )
    shared = tiles.amax(dim=(-3, -1), keepdim=True)
    per_block = shared.expand_as(tiles).reshape(*bank, n, k // 32)
    q = _shift_blocks(weight, exponents, per_block)
    return q, _exponent_scale(shared.squeeze(-1).squeeze(-2)).contiguous()


#: Most activation rows of the W8A16 kernels (``small_m_w8a16``).
W8A16_MAX_ROWS = 16
#: The (rows, weight rows per CTA) variants of the W8A16 GEMV.
W8A16_GEMV_CONFIGS: tuple[tuple[int, int], ...] = (
    (1, 2),
    (1, 4),
    (2, 2),
    (2, 4),
    (3, 2),
    (4, 2),
    (4, 4),
    (5, 2),
    (5, 4),
    (6, 2),
    (7, 2),
    (8, 2),
    (8, 4),
)
#: Widest N at which more than 8 rows take the W8A16 tensor-core kernel.
_W8A16_TC_WIDE_MAX_N = 8192


def rowwise_w8a16_kernel(rows: int, n: int, k: int) -> str | None:
    """The W8A16 kernel of ``rows`` BF16 rows of ``k`` onto ``n``: "gemv", "tc" or None.

    One or two rows take the GEMV. Three to W8A16_MAX_ROWS rows take the tensor-core kernel when
    64 divides K, except more than 8 rows onto more than 8192 rows of N. Up to 8 rows whose K 64
    does not divide take the GEMV. Both need K a multiple of 16. None leaves the projection on
    W8A8. The weight rows pad N to a multiple of 16, and 8192 is one. So the logical N and the
    padded N fall on the same side of the 8192 bound.
    """
    if not 1 <= rows <= W8A16_MAX_ROWS or k % 16:
        return None
    if rows >= 3 and k % 64 == 0 and (rows <= 8 or n <= _W8A16_TC_WIDE_MAX_N):
        return "tc"
    return "gemv" if rows <= 8 else None


@functools.cache
def rowwise_w8a16_variant(rows: int, n: int, n_pad: int, k: int, sm_count: int) -> tuple[Any, ...]:
    """Launch of the W8A16 kernel of ``rows`` rows onto ``n`` of ``n_pad`` weight rows.

    Returns ``("gemv", rows, rows_per_cta)`` or ``("tc", bn, m_tiles, num_warps)``, the key of
    the compiled kernel. The choice reads the padded rows. Its tile thresholds are 2/3, 5/3 and
    3 waves of ``sm_count``, which are 88, 220 and 396 tiles on 132 SMs. The warps that split K
    fix the order of the FP32 sums and so the bits; the other choices only place the work.
    """
    kernel = rowwise_w8a16_kernel(rows, n, k)
    if kernel is None:
        raise ValueError(f"no W8A16 kernel takes {rows} rows of K={k} onto N={n}")
    if kernel == "gemv":
        wide = n_pad >= 5120 and (rows, 4) in W8A16_GEMV_CONFIGS
        return "gemv", rows, 4 if wide else 2
    m_tiles = (rows + 7) // 8
    bn = 16
    if m_tiles == 2 and k >= 1024:
        tiles = _cdiv(n_pad, 32)
        tail = tiles % sm_count
        waves = tiles >= 3 * sm_count or tail == 0 or tail >= 2 * sm_count // 3
        if tiles >= 5 * sm_count // 3 and waves:
            bn = 32
    if k < 1024 and bn == 16:
        num_warps = 4
    elif bn == 16 and _cdiv(n_pad, bn) <= sm_count and k >= 2048:
        num_warps = 16
    else:
        num_warps = 8
    return "tc", bn, m_tiles, num_warps


#: Compiled W8A16 kernels by variant, in this process, filled at load by ``prepare_rowwise_w8a16``.
#: TensorRT-LLM runs one device per process, so the weights of one shape share their kernels.
_W8A16_KERNELS: dict[tuple[Any, ...], Any] = {}
#: A weight's W8A16 kernels by row count, from ``prepare_rowwise_w8a16``. Entry ``rows`` is
#: ``(variant, compiled kernel)``, or None where no W8A16 kernel takes that many rows.
W8A16Kernels = tuple[tuple[tuple[Any, ...], Any] | None, ...]


@functools.cache
def _w8a16_module(kernel: str) -> Any:
    """The CuTe DSL module of a W8A16 kernel ("gemv" or "tc"), imported on first use: the W8A16
    MXFP8 recipe and the W8A8 recipe without the switch import this module and never need CuTe
    DSL. Each name is a literal relative module, which the test selection reads as an import."""
    if kernel == "gemv":
        return importlib.import_module(".kernels.w8a16_gemv", __package__)
    if kernel == "tc":
        return importlib.import_module(".kernels.w8a16_tc", __package__)
    raise ValueError(f"no W8A16 kernel module {kernel!r}")


def _w8a16_kernel(variant: tuple[Any, ...]) -> Any:
    """The compiled kernel of a variant, compiled on the current device at its first request.

    Raises:
        RuntimeError: The variant is not compiled yet and a CUDA graph is being captured.
    """
    compiled = _W8A16_KERNELS.get(variant)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"the W8A16 kernel {variant} was not compiled before CUDA graph capture; a "
                "rowwise view compiles the kernels of its shape when it is built at load"
            )
        kernel, *config = variant
        module = _w8a16_module(kernel)
        compile_variant = module.compile_gemv if kernel == "gemv" else module.compile_tc
        compiled = _W8A16_KERNELS[variant] = compile_variant(*config)
    return compiled


def prepare_rowwise_w8a16(weight: torch.Tensor, out_features: int) -> W8A16Kernels:
    """Compile the W8A16 kernels that a rowwise weight runs, by row count.

    A view calls this when it is built at load, before warmup and CUDA graph capture. A few
    variants serve every weight; the weights of one shape share them through ``_W8A16_KERNELS``.

    Args:
        weight: ``[N_pad, K]`` E4M3 rows on an SM90 device.
        out_features: Logical rows N of ``weight``.

    Returns:
        Entries 0 to W8A16_MAX_ROWS. Entry ``rows`` is ``(variant, compiled kernel)`` of
        ``rowwise_w8a16_variant``, or None where ``rowwise_w8a16_kernel`` gives no kernel.

    Raises:
        ValueError: The device is not SM90.
        RuntimeError: A kernel is not compiled yet and a CUDA graph is being captured.
    """
    if torch.cuda.get_device_capability(weight.device) != (9, 0):
        raise ValueError("the W8A16 rowwise kernels target SM90")
    n_pad, k = weight.shape
    sm_count = _sm_count(weight.device)
    kernels: list[tuple[tuple[Any, ...], Any] | None] = []
    with torch.cuda.device(weight.device):
        for rows in range(W8A16_MAX_ROWS + 1):
            if rowwise_w8a16_kernel(rows, out_features, k) is None:
                kernels.append(None)
            else:
                variant = rowwise_w8a16_variant(rows, out_features, n_pad, k, sm_count)
                kernels.append((variant, _w8a16_kernel(variant)))
    return tuple(kernels)


def rowwise_plan(
    rows: int,
    n: int,
    k: int,
    sm_count: int,
    table: RowwiseTable = ROWWISE_TABLE,
    *,
    small_m_w8a16: bool = False,
) -> tuple[str, int]:
    """Kernel and K splits of a rowwise projection of [rows, k] onto n on ``sm_count`` SMs.

    Returns ``("w8a16", 1)``, ``("small_m", splits)`` or ``("scaled_mm", 1)``.
    ``small_m_w8a16`` is a load-time choice of the target. With it,
    the rows and shapes that ``rowwise_w8a16_kernel`` gives a kernel run ``Fp8RowwiseW8A16Sm90``.
    The other calls, and every call without it, plan as follows. Up to ``table.split_max_rows``
    rows keep K whole when the N tiles reach ``table.unsplit_tiles_per_sm`` per SM. More rows
    over more than ``table.wide_max_tiles`` N tiles keep K whole up to ``table.wide_max_k``
    and run torch._scaled_mm above. Otherwise K splits when it has ``table.min_k_steps``
    steps. The splits bring the launch to ``table.split_programs_per_sm`` programs per SM,
    rounded up, and keep ``table.k_steps_per_split`` steps each on average.
    """
    if small_m_w8a16 and rowwise_w8a16_kernel(rows, n, k) is not None:
        return "w8a16", 1
    if rows > SMALL_M_MAX_ROWS or k % SCALE_BLOCK:
        return "scaled_mm", 1
    tiles = _cdiv(n, SMALL_M_BLOCK_N)
    if rows > table.split_max_rows:
        if tiles > table.wide_max_tiles:
            return ("small_m", 1) if k <= table.wide_max_k else ("scaled_mm", 1)
    elif tiles >= table.unsplit_tiles_per_sm * sm_count:
        return "small_m", 1
    k_steps = k // 256 if k % 256 == 0 else k // SMALL_M_MIN_BLOCK_K
    if k_steps < table.min_k_steps:
        return "small_m", 1
    per_sm = next(programs for limit, programs in table.split_programs_per_sm if rows <= limit)
    splits = min(_cdiv(_cdiv(per_sm * sm_count, 1), tiles), int(k_steps // table.k_steps_per_split))
    return "small_m", max(splits, 1)


def _ieee_div(numerator: float | torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """FP32 division rounded once, like the kernels' ``/`` and ``div_rn``.

    torch evaluates ``scalar / tensor``, and on CUDA ``tensor / scalar``, as a product with a
    reciprocal, which can round differently. An elementwise quotient of two tensors does not.
    """
    if not isinstance(numerator, torch.Tensor):
        numerator = torch.full_like(denominator, numerator)
    return numerator / denominator


def _quantize_tokens_reference(x: torch.Tensor) -> torch.Tensor:
    """Round each row of x through E4M3 as ``vectorized_per_token_fp8_quant`` does.

    The scale is ``max(amax / 448, TOKEN_SCALE_FLOOR)`` and each value is divided by it.
    """
    wide = x.float()
    amax = wide.abs().amax(-1, keepdim=True)
    scale = _ieee_div(amax, torch.full_like(amax, _FP8_MAX)).clamp_min(TOKEN_SCALE_FLOOR)
    q = _ieee_div(wide, scale.expand_as(wide)).clamp(-_FP8_MAX, _FP8_MAX)
    return q.to(torch.float8_e4m3fn).float() * scale


def _quantize_groups_reference(x: torch.Tensor, amax_floor: float) -> torch.Tensor:
    """Round each 1 x 128 slice of x through E4M3 as the 1 x 128 quantization kernels do.

    The quantization factor is ``448 / max(amax, amax_floor)``; each value is multiplied by
    it, and the dequantization scale is its reciprocal.
    """
    wide = x.float().reshape(*x.shape[:-1], -1, SCALE_BLOCK)
    factor = _ieee_div(_FP8_MAX, wide.abs().amax(-1, keepdim=True).clamp_min(amax_floor))
    q = (wide * factor).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return (q.float() * _ieee_div(1.0, factor)).reshape(x.shape)


def _dequantize_block128_reference(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    expanded = scales.repeat_interleave(SCALE_BLOCK, -2).repeat_interleave(SCALE_BLOCK, -1)
    return weight.float() * expanded


class Fp8RowwiseProjectionSm90(OpWrapper):
    """Project BF16 rows with rowwise E4M3 weights and per-token E4M3 activations.

    Every kernel takes the E4M3 rows and scales of ``vectorized_per_token_fp8_quant``. With K a
    multiple of 128, ``rowwise_plan`` sends up to SMALL_M_MAX_ROWS rows to a Triton WGMMA kernel.
    That kernel promotes the tensor-core partial sums to FP32 every 128 elements of K. When the N
    tiles leave SMs idle, it splits K into FP32 partial sums added in split order. Other inputs
    run torch._scaled_mm without fast accumulation. No kernel uses atomics: two calls on one
    input give the same bits. The CELLS name their kernels for a 132-SM GPU.

    ``small_m_w8a16`` is a load-time choice of the target; a view
    passes it with each call. With it, the row counts and shapes that ``rowwise_plan`` gives to
    the W8A16 kernels run ``Fp8RowwiseW8A16Sm90`` on the unquantized activations. Without it, and
    for every other row count, the op runs as above. The view also passes the W8A16 kernels it
    compiled at load.

    Args:
        x: ``[rows, K]`` BF16 activations.
        weight: ``[N_pad, K]`` contiguous E4M3 rows, with N_pad and K multiples of 16.
        row_scales: ``[1, N_pad]`` contiguous FP32 row scales.
        out_features: Logical rows N of ``weight``; the rows past N are padding.
        small_m_w8a16: Run the calls that the W8A16 kernels take on ``Fp8RowwiseW8A16Sm90``.
        w8a16_kernels: The weight's table of ``prepare_rowwise_w8a16``, read only by the calls
            that run ``Fp8RowwiseW8A16Sm90``.

    Returns:
        ``[rows, out_features]`` BF16 outputs.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="largest small-M launch at the model's hidden K: two 64-row tiles over 4 N "
            "tiles split K 8 ways into 2 or 3 steps of 256, accumulation as accurate as "
            "torch._scaled_mm; floor and tie rows",
            spec=dict(rows=SMALL_M_MAX_ROWS, n=256, k=5632, edges=True, drift=True),
        ),
        Cell(
            why="first row count above the small-M bound runs torch._scaled_mm, floor and tie rows",
            spec=dict(rows=SMALL_M_MAX_ROWS + 1, n=256, k=256, edges=True),
        ),
        Cell(
            why="K not a multiple of 128 runs torch._scaled_mm at any row count",
            spec=dict(rows=4, n=64, k=48),
        ),
        Cell(
            why="single-token decode of the GDP input projection at TP8: 61 N tiles, the last "
            "masked, split K 5 ways into 4 or 5 steps of 256",
            spec=dict(rows=1, n=3860, k=5632, drift=True),
        ),
        Cell(
            why="sixteen-row decode at the hidden K: 29 N tiles, the last masked, split K 8 ways "
            "into 2 or 3 steps of 256; ordered FP32 sum of the splits; floor and tie rows",
            spec=dict(rows=16, n=1800, k=5632, edges=True, drift=True),
        ),
        Cell(
            why="shared-expert down projection at TP4: K = 1792 has 7 steps of 256, too few "
            "to split, so 88 N tiles run with K whole",
            spec=dict(rows=3, n=5632, k=1792, drift=True),
        ),
        Cell(
            why="five-row MTP verify of the shared-expert up projection at TP8: 14 N tiles "
            "split K 8 ways",
            spec=dict(rows=5, n=896, k=5632),
        ),
        Cell(
            why="40 rows split in one masked 64-row tile: 29 N tiles split K 5 ways",
            spec=dict(rows=40, n=1800, k=5632),
        ),
        Cell(
            why="200 N tiles reach 1.5 programs per SM, so K = 2048 stays whole",
            spec=dict(rows=2, n=12800, k=2048),
        ),
        Cell(
            why="65 rows over 64 N tiles still split: 8 steps of 256 give 2 splits of 4 steps",
            spec=dict(rows=65, n=4096, k=2048),
        ),
        Cell(
            why="65 rows over 65 N tiles keep K = 1024 whole in the small-M kernel",
            spec=dict(rows=65, n=4160, k=1024),
        ),
        Cell(
            why="65 rows over 65 N tiles run torch._scaled_mm at K = 1152",
            spec=dict(rows=65, n=4160, k=1152),
        ),
        Cell(
            why="a K of one 256-wide step leaves nothing to split: one program per 16-row tile",
            spec=dict(rows=4, n=88, k=256),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        row_scales: torch.Tensor,
        out_features: int,
        small_m_w8a16: bool = False,
        w8a16_kernels: W8A16Kernels = (),
    ) -> torch.Tensor:
        rows, k = x.shape
        if rows == 0:
            return x.new_empty((0, out_features))
        kernel, splits = rowwise_plan(
            rows, out_features, k, _sm_count(x.device), small_m_w8a16=small_m_w8a16
        )
        if kernel == "w8a16":
            return fp8_rowwise_w8a16_mm(x, weight, row_scales, out_features, w8a16_kernels)
        # MV2-EXCEPTION(op): per-token activation quantization is the operand preparation of
        # the FP8 GEMM; every kernel consumes the same quantized rows.
        q_x, x_scales = torch.ops.tensorrt_llm.vectorized_per_token_fp8_quant(x.contiguous())
        if kernel == "small_m":
            return rowwise_small_m(
                q_x, x_scales.view(-1), weight, row_scales.view(-1), out_features, splits
            )
        out = torch._scaled_mm(
            q_x,
            weight.t(),
            scale_a=x_scales,
            scale_b=row_scales,
            out_dtype=x.dtype,
            use_fast_accum=False,
        )
        return out if out.shape[1] == out_features else out[:, :out_features].contiguous()

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        row_scales: torch.Tensor,
        out_features: int,
        small_m_w8a16: bool = False,
        w8a16_kernels: W8A16Kernels = (),
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, out_features))
        if small_m_w8a16 and rowwise_w8a16_kernel(x.shape[0], out_features, x.shape[1]) is not None:
            return fp8_rowwise_w8a16_mm.reference(
                x, weight, row_scales, out_features, w8a16_kernels
            )
        dense = weight[:out_features].float() * row_scales[0, :out_features, None]
        return (_quantize_tokens_reference(x) @ dense.T).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        row_scales: torch.Tensor,
        out_features: int,
        small_m_w8a16: bool = False,
        w8a16_kernels: W8A16Kernels = (),
    ) -> None:
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        assert weight.ndim == 2 and weight.dtype == torch.float8_e4m3fn and weight.is_contiguous()
        assert weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0, (
            "torch._scaled_mm requires 16-element row and column alignment"
        )
        assert x.shape[1] == weight.shape[1]
        assert row_scales.shape == (1, weight.shape[0]) and row_scales.dtype == torch.float32
        assert row_scales.is_contiguous()
        assert 0 < out_features <= weight.shape[0]
        if small_m_w8a16 and rowwise_w8a16_kernel(x.shape[0], out_features, x.shape[1]) is not None:
            fp8_rowwise_w8a16_mm.is_valid(x, weight, row_scales, out_features, w8a16_kernels)


class Fp8RowwiseW8A16Sm90(OpWrapper):
    """Project up to W8A16_MAX_ROWS BF16 rows with rowwise E4M3 weights, without quantizing them.

    The kernels are the CuTe DSL W8A16 kernels of ``kernels/w8a16_gemv.py`` and
    ``kernels/w8a16_tc.py``. Each output is ``(x @ W.T) * s``: the E4M3 weights W widen to FP32
    for the GEMV's FMAs, or to BF16 for ``mma.sync`` with FP32 accumulators, the activations are
    the BF16 inputs, the FP32 row scale s multiplies the FP32 sum of each output and the result
    rounds once to BF16. The scales are taken as they are: powers of two for converted MXFP8
    weights. Warps split K and add their sums in warp order in shared memory; no kernel uses
    atomics, so two calls on one input give the same bits. ``rowwise_w8a16_variant`` picks the
    kernel and the warps from the row count, so the bits of a row depend on the rows of the call.
    The output is the contiguous [rows, out_features]; padding rows of the weight are read but
    not stored.

    ``prepare_rowwise_w8a16`` compiles a weight's kernels at load, by row count. A call launches
    the entry of its row count and compiles nothing. The CELLS name their variants for a 132-SM
    GPU.

    Args:
        x: ``[rows, K]`` BF16 activations, rows up to W8A16_MAX_ROWS.
        weight: ``[N_pad, K]`` contiguous E4M3 rows, with N_pad and K multiples of 16.
        row_scales: ``[1, N_pad]`` contiguous FP32 row scales.
        out_features: Logical rows N of ``weight``; the rows past N are padding.
        kernels: The table of ``prepare_rowwise_w8a16`` for ``weight`` and ``out_features``.

    Returns:
        ``[rows, out_features]`` BF16 outputs.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="single-token decode of the GDP input projection at TP4: GEMV with four weight "
            "rows per CTA over N = 7720 of the 7728 padded rows",
            spec=dict(rows=1, n=7720, k=5632),
        ),
        Cell(
            why="two rows onto a narrow N take the GEMV with two weight rows per CTA",
            spec=dict(rows=2, n=1792, k=5632),
        ),
        Cell(
            why="K = 528, not a multiple of 64: five rows stay on the GEMV; N = 87 is odd, so "
            "the last CTA reads padding row 87 and stores only row 86",
            spec=dict(rows=5, n=87, k=528, edges=True),
        ),
        Cell(
            why="three rows, the first tensor-core row count: 8 warps split K = 1792 into 4 "
            "steps of 512 for warps 0-3 and 3 for warps 4-7; a zero row and a row that selects "
            "one weight column",
            spec=dict(rows=3, n=5632, k=1792, edges=True),
        ),
        Cell(
            why="seven-row verify (one request, six draft tokens) of the shared-expert up "
            "projection at TP4: 112 N tiles fit one wave, so 16 warps split K = 5632 into 6 or "
            "5 steps of 1024",
            spec=dict(rows=7, n=1792, k=5632, edges=True),
        ),
        Cell(
            why="seven-row verify of the GDP output projection at TP4: K = 640 is below 1024, "
            "so 4 warps take 3 or 2 steps of 256",
            spec=dict(rows=7, n=5632, k=640),
        ),
        Cell(
            why="eight rows fill the 8-row B tile of m16n8k16, the last row count of one M tile",
            spec=dict(rows=8, n=2560, k=5632),
        ),
        Cell(
            why="nine rows take two M tiles, the loop without ping-pong weight registers, and "
            "mask seven rows of the second tile",
            spec=dict(rows=9, n=5632, k=5632, edges=True),
        ),
        Cell(
            why="sixteen rows at the GDP input projection's N: 242 tiles of 32 rows end 110 SMs "
            "into a second wave, so each CTA takes 32 weight rows; the last tile is masked",
            spec=dict(rows=16, n=7720, k=5632, edges=True),
        ),
        Cell(
            why="sixteen rows over 112 N tiles: two M tiles with 16 warps splitting K",
            spec=dict(rows=16, n=1792, k=5632),
        ),
        Cell(
            why="N = 88 pads to 96: the last tile clamps its 8 rows past N to row 87 and stores "
            "none of them; K = 256 is one step of each of 4 warps",
            spec=dict(rows=4, n=88, k=256, edges=True),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        row_scales: torch.Tensor,
        out_features: int,
        kernels: W8A16Kernels,
    ) -> torch.Tensor:
        rows = x.shape[0]
        if rows == 0:
            return x.new_empty((0, out_features))
        variant, compiled = kernels[rows]
        x = x.contiguous()
        if x.data_ptr() % 16:
            # The kernels read 16-byte vectors of activations; a fresh copy is aligned.
            x = x.clone()
        out = torch.empty((rows, out_features), dtype=torch.bfloat16, device=x.device)
        kernel, *config = variant
        module = _w8a16_module(kernel)
        if kernel == "gemv":
            module.launch_gemv(compiled, x, weight, row_scales, out, config[1])
        else:
            module.launch_tc(compiled, x, weight, row_scales, out, config[0])
        return out

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        row_scales: torch.Tensor,
        out_features: int,
        kernels: W8A16Kernels,
    ) -> torch.Tensor:
        """The FP32 product of the BF16 activations and the dequantized weights, rounded once.

        ``kernels`` is ignored: the kernel table does not change the product.
        """
        if x.shape[0] == 0:
            return x.new_empty((0, out_features))
        dense = weight[:out_features].float() * row_scales[0, :out_features, None]
        return (x.float() @ dense.T).to(x.dtype)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        row_scales: torch.Tensor,
        out_features: int,
        kernels: W8A16Kernels,
    ) -> None:
        """``kernels`` must hold this weight's kernel for the call's rows.

        The op launches entry ``rows`` as it is. A table of another shape launches the wrong
        kernel; a table without the entry has nothing to launch.
        """
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        assert weight.ndim == 2 and weight.dtype == torch.float8_e4m3fn and weight.is_contiguous()
        # 16-byte weight vectors; the GEMV's last CTA reads up to 3 rows past N, which the
        # padding to 16 rows holds.
        assert weight.data_ptr() % 16 == 0, "the W8A16 kernels read 16-byte weight vectors"
        assert weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0
        assert x.shape[1] == weight.shape[1]
        assert row_scales.shape == (1, weight.shape[0]) and row_scales.dtype == torch.float32
        assert row_scales.is_contiguous()
        assert 0 < out_features <= weight.shape[0]
        rows = x.shape[0]
        if rows:
            entry = kernels[rows] if rows < len(kernels) else None
            assert entry is not None, f"the kernel table has no W8A16 kernel of {rows} rows"
            n_pad, k = weight.shape
            variant = rowwise_w8a16_variant(rows, out_features, n_pad, k, _sm_count(x.device))
            assert entry[0] == variant, "the kernel table belongs to another weight shape"


@dataclass(frozen=True)
class ExpertTable:
    """Shape boundaries of the routed experts' kernels, the one place to recalibrate.

    Up to ``fused_max_pairs`` (token, expert) pairs, the FC1 kernel aligns the pairs itself: each
    program compares its pair with the pairs before it. More pairs take a separate alignment and
    1 x 128 quantization, in passes of at most ``chunk_tokens`` tokens. Every pass uses 16-row
    expert blocks: their GEMMs add each 128-wide K step in FP32, which FP8 WGMMA on wider blocks
    does not. The defaults are set for a 132-SM GPU. They are constants, so every call picks its
    kernels from the host-side shape alone and a CUDA graph replays the launches it captured.
    """

    #: Most pairs of the fused path. The bound of 80 covers a one-request decode step at TP4
    #: (70 pairs) and at TP8 (50 pairs).
    fused_max_pairs: int = 80
    #: Most tokens of one pass of the aligned path; bounds its workspaces.
    chunk_tokens: int = 8192

    def __post_init__(self) -> None:
        assert self.fused_max_pairs >= 0 and self.chunk_tokens > 0


EXPERT_TABLE = ExpertTable()


def _fused_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_weight: torch.Tensor,
    up_scales: torch.Tensor,
    down_weight: torch.Tensor,
    down_scales: torch.Tensor,
    ep_rank: int,
    clamp: float,
    out: torch.Tensor,
) -> None:
    """Write the experts of a few pairs into out in three launches.

    FC1 aligns the pairs, quantizes the BF16 tokens and quantizes FC2's input; FC2 reads the
    block table FC1 stores; the top-k sum writes every row of out.
    """
    num_local = up_weight.shape[0]
    base = ep_rank * num_local
    act_q, act_scales, sorted_ids, block_experts, used_rows = moe_up_fused(
        x, expert_ids, scores, up_weight, up_scales, base, clamp, GROUP_AMAX_FLOOR
    )
    pairs = act_q.shape[0]
    rows = torch.empty((pairs, x.shape[1]), dtype=torch.bfloat16, device=x.device)
    grouped_block128_gemm(
        act_q,
        act_scales,
        down_weight,
        down_scales,
        rows,
        sorted_ids,
        block_experts,
        used_rows,
        pairs,
        1,
    )
    moe_topk_sum(rows, expert_ids, base, num_local, out)


def _aligned_experts(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up_weight: torch.Tensor,
    up_scales: torch.Tensor,
    down_weight: torch.Tensor,
    down_scales: torch.Tensor,
    ep_rank: int,
    clamp: float,
    out: torch.Tensor,
) -> None:
    """Write the experts of one pass into out: alignment, quantization, FC1, FC2, top-k sum."""
    tokens, latent = x.shape
    num_local, inter, _ = up_weight.shape
    base = ep_rank * num_local
    topk = expert_ids.shape[1]
    pairs = tokens * topk
    # Pairs routed to an expert of another rank go to a sentinel bin whose blocks the GEMMs skip.
    bins = moe_local_bins(expert_ids, base, num_local)
    sorted_ids, block_experts, used_rows = moe_align_block_size(bins, EXPERT_BLOCK_M, num_local + 1)
    # Every block in use holds at least one pair; the bound is a host integer so graph
    # replay can change every routing decision.
    num_m_blocks = min(pairs, pairs // EXPERT_BLOCK_M + num_local + 1)
    # MV2-EXCEPTION(op): 1 x 128 activation quantization is the operand preparation of the
    # FP8 GEMM. On SM90 the scales come as [K // 128, tokens padded to 4] in one buffer.
    x_q, x_scales = torch.ops.trtllm.fp8_quantize_1x128(x.contiguous(), False)
    groups, padded = latent // SCALE_BLOCK, -(-tokens // 4) * 4
    x_scales = x_scales[: groups * padded].view(groups, padded).t()
    # Rows of remote pairs stay unwritten in both workspaces; no kernel reads them.
    act_q = torch.empty((pairs, inter), dtype=torch.float8_e4m3fn, device=x.device)
    act_scales = torch.empty((pairs, inter // SCALE_BLOCK), dtype=torch.float32, device=x.device)
    moe_up_aligned(
        x_q,
        x_scales,
        scores,
        up_weight,
        up_scales,
        sorted_ids,
        block_experts,
        used_rows,
        num_m_blocks,
        topk,
        clamp,
        act_q,
        act_scales,
    )
    rows = torch.empty((pairs, latent), dtype=torch.bfloat16, device=x.device)
    grouped_block128_gemm(
        act_q,
        act_scales,
        down_weight,
        down_scales,
        rows,
        sorted_ids,
        block_experts,
        used_rows,
        num_m_blocks,
        1,
    )
    moe_topk_sum(rows, expert_ids, base, num_local, out)


class Fp8Block128ExpertsSm90(OpWrapper):
    """Ungated routed experts on 128 x 128 block-scaled E4M3 weights with E4M3 activations.

    The tokens quantize per 1 x 128 slice as ``fp8_quantize_1x128`` does. FC1 and FC2 add the
    FP32 product of every 128-wide step of K to an FP32 sum. FC1's epilogue applies
    ``clamped_relu2``, the routing weight and the 1 x 128 quantization of FC2's input. The top-k
    sum adds each token's BF16 expert outputs in FP32 in slot order. Pairs routed to an expert of
    another rank stay out of every block and add nothing. No kernel accumulates with atomics, so
    two calls on one input give the same bits. Up to ``EXPERT_TABLE.fused_max_pairs`` pairs run
    in three launches. More pairs run in passes of at most ``EXPERT_TABLE.chunk_tokens`` tokens.

    Args:
        x: ``[tokens, latent]`` BF16 tokens.
        expert_ids: ``[tokens, top_k]`` global expert ids.
        scores: ``[tokens, top_k]`` routing weights.
        up_weight: ``[slots, inter, latent]`` contiguous E4M3 FC1 weights.
        up_scales: ``[slots, inter // 128, latent // 128]`` contiguous FP32 block scales.
        down_weight: ``[slots, latent, inter]`` contiguous E4M3 FC2 weights.
        down_scales: ``[slots, latent // 128, inter // 128]`` contiguous FP32 block scales.
        ep_rank: Expert-parallel rank; slot ``j`` holds expert ``ep_rank * slots + j``.
        clamp: Positive clamp of ``clamped_relu2``.

    Returns:
        ``[tokens, latent]`` FP32 sums of each token's local experts.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode on EP rank 1: remote pairs stay out of every block of the fused path; "
            "K=2048 FC2 takes the narrow-N tiles; floor and tie groups reach local experts; FC2 "
            "roundings, floor and scales",
            spec=dict(tokens=5, num_local=4, ep_rank=1, topk=2, inter=2048, latent=128, edges=True),
        ),
        Cell(
            why="more than 128 routed pairs, past the fused path's 80, use the multi-kernel "
            "alignment; 65 tokens pad both activation scale groups to 68 rows; 2-step K",
            spec=dict(tokens=65, num_local=8, ep_rank=0, topk=16, inter=128, latent=256),
        ),
        Cell(
            why="every pair routed off-rank: the GEMMs write no row even with a readable slot "
            "past the bank, and the output is zero",
            spec=dict(
                tokens=3, num_local=4, ep_rank=1, topk=2, inter=128, latent=128, all_remote=True
            ),
        ),
        Cell(
            why="five-token decode with every expert local (EP1): experts shared by several "
            "tokens take blocks of several rows",
            spec=dict(tokens=5, num_local=8, ep_rank=0, topk=4, experts=8, inter=256, latent=256),
        ),
        Cell(
            why="fused path past 128 pairs, run beyond the op's bound of 80: 70 tokens on 4 local "
            "experts give 280 pairs, five 16-row blocks per expert and three alignment steps; "
            "the op's aligned path gives the same bits",
            spec=dict(
                tokens=70,
                num_local=4,
                ep_rank=0,
                topk=4,
                experts=4,
                inter=128,
                latent=128,
                force_fused=True,
            ),
        ),
        Cell(
            why="prefill one token past the chunk: a pass of 8192 tokens, then a pass of one "
            "token, both in 16-row blocks; every token reaches a local expert",
            spec=dict(
                tokens=EXPERT_TABLE.chunk_tokens + 1,
                num_local=4,
                ep_rank=1,
                topk=4,
                inter=128,
                latent=128,
            ),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        ep_rank: int,
        clamp: float,
    ) -> torch.Tensor:
        tokens, latent = x.shape
        if tokens == 0:
            return x.float()
        out = torch.empty((tokens, latent), dtype=torch.float32, device=x.device)
        weights = (up_weight, up_scales, down_weight, down_scales, ep_rank, clamp)
        if tokens * expert_ids.shape[1] <= EXPERT_TABLE.fused_max_pairs:
            _fused_experts(x, expert_ids, scores, *weights, out)
            return out
        chunk = EXPERT_TABLE.chunk_tokens
        for start in range(0, tokens, chunk):
            stop = min(tokens, start + chunk)
            _aligned_experts(
                x[start:stop],
                expert_ids[start:stop],
                scores[start:stop],
                *weights,
                out[start:stop],
            )
        return out

    def reference(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        ep_rank: int,
        clamp: float,
    ) -> torch.Tensor:
        tokens, latent = x.shape
        out = torch.zeros((tokens, latent), dtype=torch.float32, device=x.device)
        if tokens == 0:
            return out
        num_local = up_weight.shape[0]
        up = _dequantize_block128_reference(up_weight, up_scales)
        down = _dequantize_block128_reference(down_weight, down_scales)
        x_hat = _quantize_groups_reference(x, GROUP_AMAX_FLOOR)
        local = expert_ids.long() - ep_rank * num_local
        for slot in range(expert_ids.shape[1]):
            y = torch.zeros((tokens, latent), dtype=x.dtype, device=x.device)
            for expert in range(num_local):
                rows = (local[:, slot] == expert).nonzero().squeeze(1)
                if rows.numel() == 0:
                    continue
                hidden = (x_hat[rows] @ up[expert].T).to(x.dtype)
                weighted = soft_clamped_relu2(hidden, clamp).float()
                weighted = weighted * scores[rows, slot, None].float()
                weighted = _quantize_groups_reference(weighted.to(x.dtype), ACT_AMAX_FLOOR)
                y[rows] = (weighted @ down[expert].T).to(x.dtype)
            # Each token adds its slots in order; a remote slot adds zero.
            out += y.float()
        return out

    def is_valid(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        ep_rank: int,
        clamp: float,
    ) -> None:
        del ep_rank
        assert x.ndim == 2 and x.dtype == torch.bfloat16
        # fp8_quantize_1x128 reads BF16 pairs from an input that is not 16-byte aligned. It would
        # read a contiguous input that starts on an odd element misaligned. A non-contiguous input
        # is first copied to a fresh allocation.
        assert not x.is_contiguous() or x.data_ptr() % _QUANT_INPUT_ALIGN == 0, (
            "the 1 x 128 activation quantization needs a 4-byte aligned input"
        )
        assert expert_ids.ndim == 2 and expert_ids.shape == scores.shape
        assert expert_ids.shape[0] == x.shape[0]
        # The kernels flatten the IDs and weights of the pairs and read them with unit stride.
        # A strided view such as ids[:, ::2] flattens to a view of stride 2.
        assert expert_ids.is_contiguous() and scores.is_contiguous(), (
            "the kernels read the expert IDs and routing weights of the pairs with unit stride"
        )
        assert clamp > 0, "the activation divides by the clamp"
        for weight, scales in ((up_weight, up_scales), (down_weight, down_scales)):
            assert weight.ndim == 3 and weight.dtype == torch.float8_e4m3fn
            assert weight.is_contiguous() and scales.is_contiguous()
            assert weight.shape[1] % SCALE_BLOCK == 0 and weight.shape[2] % SCALE_BLOCK == 0
            assert scales.dtype == torch.float32
            assert scales.shape == (
                weight.shape[0],
                weight.shape[1] // SCALE_BLOCK,
                weight.shape[2] // SCALE_BLOCK,
            )
        assert up_weight.shape[0] == down_weight.shape[0] > 0
        assert x.shape[1] == up_weight.shape[2] == down_weight.shape[1]
        assert up_weight.shape[1] == down_weight.shape[2]


fp8_rowwise_mm = Fp8RowwiseProjectionSm90()
fp8_rowwise_w8a16_mm = Fp8RowwiseW8A16Sm90()
fp8_block128_experts = Fp8Block128ExpertsSm90()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CSA2 query normalization, native MXFP8 projections and the grouped O-A projection.

The grouped O-A projection runs as batched MXFP8 GEMMs when the grouped weight's 128x128 block scales are
powers of two: the same E4M3 weight then has exact UE8M0 1x32 scales, and the attention output is quantized
to MXFP8 instead of 1x128 FP8 blocks.
"""

from functools import cache
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import torch
import triton
import triton.language as tl

from tensorrt_llm import _jit_share as jit_share
from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    BuildStrategy,
    DistributedTuningStrategy,
    OptimizationProfile,
    TunableRunner,
    TuningConfig,
    autotune,
)
from tensorrt_llm._torch.custom_ops.torch_custom_ops import mxfp8_gemm_autotuned
from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber
from tensorrt_llm._torch.modules.mxfp8_swapab import (
    alloc_tma_padded,
    cached_max_active_clusters,
    can_tma_pad_input,
    mxfp8_splitk_allowed,
    tma_padded_row_target,
)
from tensorrt_llm._utils import get_sm_version, is_sm_100f
from tensorrt_llm.logger import logger

from .sm103_support import is_sm103_device, sm103_op_supported

if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.linear import Linear


@triton.jit
def _zero_mhc_unscaled_groups(Q, S, rows, groups: tl.constexpr):
    # Invert the 128-row x 4-group scale swizzle. Skip payload traffic for ordinary tiles.
    tile = tl.program_id(0)
    i = tl.arange(0, 512)
    row = tile // (groups // 4) * 128 + i // 16 + (i // 4 % 4) * 32
    zero = (tl.load(S + tile * 512 + i) == 0) & (row < rows)
    if tl.max(zero.to(tl.int32), 0) != 0:
        group = row * groups + tile % (groups // 4) * 4 + i % 4
        offsets = group[:, None] * 8 + tl.arange(0, 8)[None, :]
        words = tl.load(Q + offsets, zero[:, None], other=0)
        tl.store(Q + offsets, words & ~0x7F7F7F7F, zero[:, None])


def finalize_mhc_prefill_mxfp8_(values: torch.Tensor, scales: torch.Tensor) -> None:
    """Match FlashInfer's signed zero for UE8M0 code 0 on private mHC output.

    ``values`` contains contiguous E4M3 [M, K] data. K must be a multiple of 128.
    ``scales`` contains contiguous uint8 [ceil(M / 128) * K / 128 * 512] swizzled scale bytes.
    The tiled mHC epilogue multiplies by 2**127 for that code, including tiny nonzero groups.
    """
    _zero_mhc_unscaled_groups[(scales.numel() // 512,)](
        values.view(torch.int32), scales.view(torch.uint8), values.shape[0], values.shape[1] // 32
    )


def native_mxfp8_gemm(
    linear: "Linear",
    activation: torch.Tensor,
    scales: torch.Tensor,
    *,
    weight: torch.Tensor | None = None,
    weight_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume prequantized input: SM107's prefill-sized GEMM for an opted-in ``linear``, else the
    native projection's startup tactic cache."""
    from tensorrt_llm._torch.modules.linear import _mxfp8_prefill_gemm_sm107

    weight = linear.weight if weight is None else weight
    weight_scale = linear.weight_scale if weight_scale is None else weight_scale
    output = _mxfp8_prefill_gemm_sm107(linear, activation, scales, weight, weight_scale)
    if output is not None:
        return output
    gemm = (
        torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
        if linear.quant_method.needs_native_autotune
        else torch.ops.trtllm.mxfp8_mxfp8_gemm
    )
    return gemm(
        activation,
        scales,
        weight,
        weight_scale,
        linear._mxfp8_alpha,
        linear.dtype,
    )


@triton.jit
def _prefetch_share(BASE, BYTES, LINES: tl.constexpr):
    """Prefetch this program's share of the ``BYTES`` bytes at ``BASE`` into L2.

    Program ``p`` of ``P`` takes the 128-byte lines ``p, p + P, ...``; ``LINES`` covers
    every line once over all programs.
    """
    programs = tl.num_programs(0)
    offsets = (tl.program_id(0) + tl.arange(0, LINES) * programs).to(tl.int64) * 128
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.u32 $0, 0; }",
        "=r,l,r",
        [BASE + offsets, (offsets < BYTES).to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


def _prefetch_args(tensors, programs: int, enabled: bool, slots: int = 2) -> list:
    """``(base, bytes, lines)`` kernel arguments that spread each tensor over ``programs``.

    Unused slots, and every slot unless ``enabled``, get zero lines, which the kernels
    skip at compile time.
    """
    if len(tensors) > slots or not all(tensor.is_contiguous() for tensor in tensors):
        raise ValueError("L2 prefetch takes at most two contiguous tensors")
    args = []
    for tensor in tensors if enabled else ():
        size = tensor.numel() * tensor.element_size()
        lines = triton.cdiv(size, 128)
        args += [
            tensor.view(torch.uint8),
            size,
            triton.next_power_of_2(triton.cdiv(lines, programs)),
        ]
    while len(args) < 3 * slots:
        args += [None, 0, 0]
    return args


@triton.jit
def _touch_range(BASE, WORDS, acc, BLOCK: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, WORDS, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        acc ^= tl.load(BASE + offsets, offsets < WORDS, 0)
    return acc


@triton.jit
def _l2_touch_kernel(A, A_WORDS, B, B_WORDS, C, C_WORDS, SINK, BLOCK: tl.constexpr):
    """Read every int32 word of three ranges, spread over the programs, so they land in L2."""
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    acc = _touch_range(A, A_WORDS, acc, BLOCK)
    acc = _touch_range(B, B_WORDS, acc, BLOCK)
    acc = _touch_range(C, C_WORDS, acc, BLOCK)
    # The per-program sink keeps the loads; nothing reads it.
    tl.store(SINK + tl.program_id(0), tl.sum(acc, 0))


def l2_touch(tensors: tuple[torch.Tensor, ...], sink: torch.Tensor, block: int = 2048) -> None:
    """Load up to three contiguous tensors on the current stream so later reads hit L2.

    Unlike ``prefetch.global.L2``, the loads cannot be dropped; ``sink`` (int32, one word per
    program) sizes the grid.
    """
    if len(tensors) > 3 or sink.dtype != torch.int32:
        raise ValueError("L2 touch takes at most three tensors and an int32 sink")
    args = []
    for tensor in tensors:
        size = tensor.numel() * tensor.element_size()
        if not tensor.is_contiguous() or size % 4:
            raise ValueError("L2 touch ranges must be contiguous whole int32 words")
        args += [tensor.view(torch.uint8).view(torch.int32), size // 4]
    while len(args) < 6:
        args += [sink, 0]
    a, a_words, b, b_words, c, c_words = args
    _l2_touch_kernel[(sink.numel(),)](a, a_words, b, b_words, c, c_words, sink, block, num_warps=8)


_PREFETCH_COMPILED = {}
# Per device: a word whose only use is to carry the TVM FFI stream into the prefetch launch.
_PREFETCH_ANCHOR: dict[int, torch.Tensor] = {}


def prefetch_output_weights(
    o_a_weight: torch.Tensor,
    o_b_weight: torch.Tensor,
    ctas: int,
    budget_ns: int,
) -> bool:
    """TMA-prefetch E4M3 O-A ``[groups, R, D]`` and O-B ``[hidden, groups*R]`` into L2 from
    ``ctas`` CTAs, each issuing for at most ``budget_ns``; False (nothing launched) if a capture
    would compile the kernel."""
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.csa2_weight_prefetch import Csa2WeightPrefetch
    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    shapes = tuple(
        (weight.numel() // weight.shape[-1], weight.shape[-1])
        for weight in (o_a_weight, o_b_weight)
    )
    device = o_a_weight.device
    key = (device.index, shapes)
    compiled = _PREFETCH_COMPILED.get(key)
    anchor = _PREFETCH_ANCHOR.get(device.index)
    if compiled is None or anchor is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        if anchor is None:
            anchor = _PREFETCH_ANCHOR[device.index] = torch.zeros(
                1, device=device, dtype=torch.int32
            )
        if compiled is None:
            pointers = (
                make_ptr(
                    cutlass.Float8E4M3FN,
                    weight.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                for weight in (o_a_weight, o_b_weight)
            )
            compiled = _PREFETCH_COMPILED[key] = cute.compile(
                Csa2WeightPrefetch(*shapes).run,
                *pointers,
                cute.runtime.from_dlpack(anchor),
                ctas,
                budget_ns,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
    compiled(o_a_weight.data_ptr(), o_b_weight.data_ptr(), anchor, ctas, budget_ns)
    return True


# QUANTIZE is a runtime value, so both modes run one compiled kernel and write the same BF16
# rows; it only masks the MXFP8 stores.
@triton.jit(do_not_specialize=["M", "QUANTIZE"])
def _rms_norm_mxfp8_kernel(
    X,
    W,
    Y,
    Q,
    S,
    M,
    QUANTIZE,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
    PDL: tl.constexpr,
    NORM: tl.constexpr,
    STORE_NORM: tl.constexpr,
    PA,
    PA_BYTES,
    PA_LINES: tl.constexpr,
    PB,
    PB_BYTES,
    PB_LINES: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK)
    # Under PDL, the next projection's weights head for L2 while earlier kernels finish.
    if PA_LINES > 0:
        _prefetch_share(PA, PA_BYTES, PA_LINES)
    if PB_LINES > 0:
        _prefetch_share(PB, PB_BYTES, PB_LINES)
    if NORM:
        weight = tl.load(W + columns, columns < N, 0).to(tl.float32)
    if PDL:
        gdc_wait_with_memory_clobber()
    x = tl.load(X + row * STRIDE + columns, (row < M) & (columns < N), 0).to(tl.float32)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    if NORM:
        inv = tl.rsqrt(tl.sum(x * x, 0) / N + EPS)
        normalized = ((x * inv) * weight).to(tl.bfloat16)
        if STORE_NORM:
            tl.store(Y + row * N + columns, normalized, (row < M) & (columns < N))
        # Quantization consumes the same rounded BF16 value as the separate norm.
        values = tl.reshape(normalized.to(tl.float32), (BLOCK // 32, 32))
    else:
        values = tl.reshape(x, (BLOCK // 32, 32))
    amax = tl.max(tl.abs(values), 1)
    scale = amax * (1.0 / 448.0)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exponent = tl.where(scale <= 2.0**-127, 0, tl.minimum(exponent, 254))
    reciprocal = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    reciprocal = tl.where(amax == 0, 0.0, reciprocal)
    quantized = (values * reciprocal[:, None]).to(tl.float8e4nv)
    quantize = QUANTIZE != 0
    tl.store(
        Q + row * N + columns,
        tl.reshape(quantized, (BLOCK,)),
        (row < M) & (columns < N) & quantize,
    )
    blocks = tl.arange(0, BLOCK // 32)
    # CUTLASS 128x4 scale layout, including initialized padding rows.
    offset = (
        (row // 128) * (N // 32) * 128
        + (blocks // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + blocks % 4
    )
    tl.store(S + offset, tl.where(row < M, exponent, 0).to(tl.uint8), (blocks < N // 32) & quantize)


def _sm103_norm_quant_supported(device: torch.device) -> bool:
    return is_sm103_device(device) and sm103_op_supported("mhc_sm103_supported", device)


def fused_qnorm_mxfp8_swa_scatter(
    combined: torch.Tensor,
    q_norm_w: torch.Tensor,
    q_eps: float,
    kv_norm_w: torch.Tensor,
    kv_eps: float,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    swa_pool: torch.Tensor,
    swa_slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-pass SM103 QKV-A split [M, 1792] -> Q-Norm+MXFP8 + SWA K-Norm+RoPE+FP8 QuantizeScatter.

    Args:
        combined: ``[M, 1792]`` CUDA BF16 QKV-A output (``[:, :1280]`` Q latent, ``[:, 1280:]`` SWA KV).
        q_norm_w: ``[1280]`` contiguous CUDA BF16 Q-Norm weight.
        q_eps: RMSNorm epsilon for Q-Norm.
        kv_norm_w: ``[512]`` contiguous CUDA BF16 SWA K-Norm weight.
        kv_eps: RMSNorm epsilon for SWA K-Norm.
        positions: ``[M]`` CUDA int32 token positions for RoPE.
        cos_sin: ``[..., 64]`` CUDA FP32 RoPE cos/sin table.
        swa_pool: ``[capacity, >=528]`` CUDA uint8 SWA cache pool buffer (written in place).
        swa_slots: ``[M]`` CUDA int64 destination slot indices (negative slots skip scatter).

    Returns:
        ``(quantized_q, scales_q)`` MXFP8 pair when the SM103 kernel runs, else ``None``.
    """
    if not _sm103_norm_quant_supported(combined.device):
        return None
    rows, total_w = combined.shape
    if (
        rows <= 0
        or total_w != 1792
        or combined.dtype != torch.bfloat16
        or combined.stride(1) != 1
        or combined.data_ptr() % 16 != 0
        or (rows > 1 and combined.stride(0) % 8 != 0)
        or q_norm_w.dtype != torch.bfloat16
        or not q_norm_w.is_contiguous()
        or q_norm_w.data_ptr() % 16 != 0
        or q_norm_w.numel() != 1280
        or kv_norm_w.dtype != torch.bfloat16
        or not kv_norm_w.is_contiguous()
        or kv_norm_w.data_ptr() % 16 != 0
        or kv_norm_w.numel() != 512
        or positions.dtype != torch.int32
        or positions.numel() != rows
        or cos_sin.dtype != torch.float32
        or cos_sin.shape[-1] != 64
        or swa_pool.ndim != 2
        or swa_pool.dtype != torch.uint8
        or swa_pool.shape[1] < 528
        or swa_pool.stride(1) != 1
        or swa_pool.data_ptr() % 16 != 0
        or swa_pool.stride(0) % 16 != 0
        or swa_slots.dtype != torch.int64
        or swa_slots.numel() != rows
    ):
        return None
    padded_rows = triton.cdiv(rows, 128) * 128
    quantized = torch.empty((rows, 1280), device=combined.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(padded_rows * 40, device=combined.device, dtype=torch.uint8)
    torch.ops.trtllm.mhc_fused_qnorm_mxfp8_swa_scatter_sm103(
        combined,
        q_norm_w,
        quantized,
        scales,
        kv_norm_w,
        positions.contiguous(),
        cos_sin.contiguous(),
        swa_pool,
        swa_slots,
        float(q_eps),
        float(kv_eps),
        bool(_pdl()),
    )
    return quantized, scales


def _sm103_lowm_mxfp8_applies(
    x: torch.Tensor,
    width: int,
    weight: torch.Tensor | None = None,
    pos: torch.Tensor | None = None,
    cs: torch.Tensor | None = None,
) -> bool:
    if x.ndim != 2 or not (0 < x.shape[0] <= 64 and x.is_cuda and x.dtype == torch.bfloat16):
        return False
    rows, dev = x.shape[0], x.device
    if (
        x.shape[1] != width
        or x.stride(1) != 1
        or x.data_ptr() % 16
        or (rows > 1 and x.stride(0) % 8)
    ):
        return False
    for t, dt, al, ok in (
        (weight, torch.bfloat16, 16, weight is None or weight.numel() == width),
        (pos, torch.int32, 1, pos is None or pos.numel() == rows),
        (cs, torch.float32, 1, cs is None or (cs.numel() > 0 and cs.numel() % 64 == 0)),
    ):
        if t is not None and not (ok and t.device == dev and t.dtype == dt):
            return False
        if t is not None and (not t.is_contiguous() or t.data_ptr() % al):
            return False
    from .direct_decode import h8_sm103_enabled

    return h8_sm103_enabled(x.get_device())


def rms_norm_mxfp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    prefetch: tuple[torch.Tensor, ...] = (),
    normalized: bool = True,
    quantize: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return normalized BF16, E4M3 values and swizzled UE8M0 scales.

    The BF16 output preserves the indexer's independent input; without ``normalized``
    it is not stored and None is returned in its place, and without ``quantize`` neither
    are the E4M3 values and scales. Column slices of fused projections are supported
    without copying their row padding. Under PDL, the kernel pulls the (at most two)
    contiguous ``prefetch`` tensors into L2 before waiting on earlier kernels.
    """
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.stride(1) != 1
        or x.shape[1] % 128
        or x.shape[1] > 8192
        or weight.shape != (x.shape[1],)
        or not weight.is_contiguous()
        or weight.device != x.device
        or weight.dtype != x.dtype
    ):
        raise ValueError("CSA2 fused norm requires CUDA BF16 rows with 128-aligned width <= 8192")
    if not (normalized or quantize):
        raise ValueError("CSA2 fused norm must store its BF16 rows or their MXFP8 copy")
    rows, width = x.shape
    output = torch.empty((rows, width), device=x.device, dtype=x.dtype) if normalized else None
    quantized = scales = None
    programs = rows
    if quantize:
        # The scale layout's padding rows are written too.
        programs = triton.cdiv(rows, 128) * 128
        quantized, _ = alloc_tma_padded(rows, width, dtype=torch.float8_e4m3fn, device=x.device)
        scales = torch.empty(programs * (width // 32), device=x.device, dtype=torch.uint8)
    if rows:
        pdl = _pdl()
        if (
            quantize
            and width == 1280
            and rows >= 1024
            and not prefetch
            and _sm103_norm_quant_supported(x.device)
            and x.data_ptr() % 16 == 0
            and weight.data_ptr() % 16 == 0
            and x.stride(0) % 8 == 0
        ):
            torch.ops.trtllm.mhc_rms_norm_mxfp8_1280_sm103(
                x,
                weight,
                output,
                quantized,
                scales,
                float(eps),
                bool(pdl),
            )
            return output, quantized, scales
        if quantize and not prefetch and _sm103_lowm_mxfp8_applies(x, 1280, weight=weight):
            torch.ops.trtllm.csa2_rms_norm_mxfp8_1280(
                x, weight, output, quantized, scales, float(eps), bool(pdl)
            )
            return output, quantized, scales
        _rms_norm_mxfp8_kernel[(programs,)](
            x,
            weight,
            quantized if output is None else output,
            # Unwritten outputs take same-typed views of the BF16 rows: one compiled kernel.
            quantized if quantized is not None else output.view(torch.float8_e4m3fn),
            scales if scales is not None else output.view(torch.uint8),
            rows,
            int(quantize),
            width,
            x.stride(0),
            eps,
            triton.next_power_of_2(width),
            pdl,
            True,
            normalized,
            *_prefetch_args(prefetch, programs, pdl),
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=pdl,
        )
    return output, quantized, scales


def mxfp8_quantize_rows(
    x: torch.Tensor, *, prefetch: tuple[torch.Tensor, ...] = ()
) -> tuple[torch.Tensor, torch.Tensor]:
    """``mxfp8_quantize(x, True)`` of BF16 rows: E4M3 values and swizzled UE8M0 scales.

    Scale rows past ``x`` up to the next multiple of 128 are written as zero. Under
    PDL, the kernel pulls the (at most two) contiguous ``prefetch`` tensors into L2
    before waiting on earlier kernels.
    """
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.stride(1) != 1
        or x.shape[1] % 128
        or x.shape[1] > 8192
    ):
        raise ValueError(
            "CSA2 row quantization requires CUDA BF16 rows with 128-aligned width <= 8192"
        )
    rows, width = x.shape
    padded_rows = triton.cdiv(rows, 128) * 128
    quantized, _ = alloc_tma_padded(rows, width, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(padded_rows * (width // 32), device=x.device, dtype=torch.uint8)
    if rows:
        pdl = _pdl()
        if (
            not prefetch
            and rows >= 128
            and (width >= 2048 or rows <= 4096)
            and _sm103_norm_quant_supported(x.device)
            and x.data_ptr() % 32 == 0
            and (x.stride(0) * 2) % 32 == 0
        ):
            torch.ops.trtllm.mhc_mxfp8_quantize_v256_sm103(
                x,
                quantized,
                scales,
                bool(pdl),
            )
            return quantized, scales
        _rms_norm_mxfp8_kernel[(padded_rows,)](
            x,
            x,
            x,
            quantized,
            scales,
            rows,
            1,
            width,
            x.stride(0),
            0.0,
            triton.next_power_of_2(width),
            pdl,
            False,
            False,
            *_prefetch_args(prefetch, padded_rows, pdl),
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=pdl,
        )
    return quantized, scales


# Decode steps of up to this many rows run the attention projections (QKV-A, Q-B, O-B) without the
# FlashInfer CUTLASS GEMM. Their weights then stream from HBM, where it loses to the CuTe DSL GEMMs
# on GB300, while the autotuner compares the candidates with the weight resident in L2.
PROJECTION_CUTE_DSL_ROWS = 256


def projection_backends(rows: int, allowed_backends: tuple[str, ...]) -> tuple[str, ...]:
    """Filter ``allowed_backends`` for a ``rows``-row projection (``PROJECTION_CUTE_DSL_ROWS``).

    Never injects backends absent from ``allowed_backends``: omits ``flashinfer_cutlass`` for
    decode-sized steps and retains ``cutedsl_splitk`` only for eligible SM100/SM103 low-M steps
    when determinism is not forced.
    """
    allow_splitk = 12 <= rows <= PROJECTION_CUTE_DSL_ROWS and mxfp8_splitk_allowed()
    kept = tuple(
        backend
        for backend in allowed_backends
        if not (rows <= PROJECTION_CUTE_DSL_ROWS and backend == "flashinfer_cutlass")
        and not (not allow_splitk and backend == "cutedsl_splitk")
    )
    return kept if kept and kept != ("cutedsl_sm103_ob",) else allowed_backends


def mxfp8_query_gemm(
    activation: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    allowed_backends: tuple[str, ...] | None = None,
    query_b: bool = False,
    tune: bool | None = None,
) -> torch.Tensor:
    """Consume fused activation quantization, with optional Q-B tuning control."""
    from tensorrt_llm._torch.custom_ops import mxfp8_gemm
    from tensorrt_llm._torch.custom_ops.torch_custom_ops import _choose_mxfp8_tactic

    backends = mxfp8_gemm.MXFP8_DEFAULT_BACKENDS if allowed_backends is None else allowed_backends
    if query_b:
        runner = mxfp8_gemm.CSA2QbMXFP8GemmRunner(torch.bfloat16, backends)
        inputs = [activation, scales, weight, weight_scale]
        if tune is None and AutoTuner.get().is_tuning_mode:
            tune = True
        tactic = _choose_mxfp8_tactic(mxfp8_gemm.CSA2_QB_MXFP8_AUTOTUNED_OP, runner, inputs, tune)
        return runner(inputs, tactic=tactic)
    return mxfp8_gemm_autotuned(
        activation,
        scales,
        weight,
        weight_scale,
        torch.bfloat16,
        backends,
    )


def mxfp8_linear_quantized(
    linear: "Linear",
    activation: torch.Tensor,
    scales: torch.Tensor,
    *,
    cute_min_rows: int | None = None,
    allowed_backends: tuple[str, ...] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``linear`` applied to an MXFP8-quantized activation, dispatched as its ``apply`` would.

    ``scales`` are the activation's CUTLASS-swizzled UE8M0 scales, as from
    ``mxfp8_quantize``; ``linear`` must use the CUTLASS MXFP8 method without bias. From
    ``cute_min_rows`` rows on, the native GEMM runs as the byte-identical persistent CuTe
    DSL GEMM (``dense_mxfp8_gemm``), which writes into ``out`` when given. The autotuned GEMM
    chooses among ``allowed_backends``, by default the linear's.
    """
    from tensorrt_llm._torch.modules.linear import (
        _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE,
        _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE,
    )

    method = linear.quant_method
    capture = _FLASHINFER_MXFP8_DECODE_GRAPH_CAPTURE_ACTIVE.get()
    tune = _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get()
    if method.uses_mxfp8_backend_autotune:
        return mxfp8_query_gemm(
            activation,
            scales,
            linear.weight,
            linear.weight_scale,
            allowed_backends=(
                linear.mxfp8_allowed_backends if allowed_backends is None else allowed_backends
            ),
        )
    if method.backend == "flashinfer" or (
        method.backend == "auto" and (tune or (method._flashinfer_autotuned and capture))
    ):
        return method._flashinfer_mxfp8(
            activation, scales, linear.weight, linear.weight_scale, linear.dtype
        )
    if cute_min_rows is not None:
        return dense_or_native_mxfp8_gemm(
            linear, activation, scales, min_rows=cute_min_rows, out=out
        )
    return native_mxfp8_gemm(linear, activation, scales)


def dense_or_native_mxfp8_gemm(
    linear: "Linear",
    activation: torch.Tensor,
    scales: torch.Tensor,
    *,
    min_rows: int = 1,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``native_mxfp8_gemm`` of ``linear`` on the byte-identical persistent CuTe DSL GEMM
    (``dense_mxfp8_gemm``, which writes into ``out`` when given) from ``min_rows`` rows where its
    weight shape allows; a graph capture takes that GEMM only once an eager call compiled it."""
    columns, depth = linear.weight.shape
    if (
        activation.shape[0] >= max(min_rows, 1)
        and linear.dtype == torch.bfloat16
        and columns % 256 == 0
        and depth % 128 == 0
        and linear.weight.is_contiguous()
        and linear.weight_scale.numel() == columns * depth // 32
        and (
            not torch.cuda.is_current_stream_capturing()
            or dense_mxfp8_gemm_compiled(activation.device, columns, depth, activation.shape[0])
        )
    ):
        return dense_mxfp8_gemm(
            activation,
            scales,
            linear.weight,
            linear.weight_scale,
            linear._mxfp8_alpha,
            out=out,
        )
    return native_mxfp8_gemm(linear, activation, scales)


# Rows a small-M projection serves: decode with a handful of tokens per step.
SMALL_M_ROWS = 16
# Past this FP8 weight size the warp-MMA kernel's weight stream is slower than the tensor-core GEMM.
LOWM_MAX_WEIGHT_BYTES = 8 << 20  # 8 MiB

# FP32 partial sums and self-clearing tile counters per (device, call site, shape).
_SPLIT_K_WORKSPACES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _split_k_workspace(
    device: torch.device, name: str, columns: int, tiles: int, split_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Workspace of one call site, kept for the lifetime of the graphs that captured it."""
    key = (device, name, columns, tiles, split_k)
    workspace = _SPLIT_K_WORKSPACES.get(key)
    if workspace is None:
        workspace = (
            torch.empty(split_k * SMALL_M_ROWS * columns, device=device, dtype=torch.float32),
            torch.zeros(max(tiles, 1), device=device, dtype=torch.int32),
        )
        _SPLIT_K_WORKSPACES[key] = workspace
    return workspace


# Zero-padded UE8M0 activation scales of quantized small-M outputs, per call site.
_SMALL_M_SCALES: dict[tuple, torch.Tensor] = {}


def _small_m_scales(device: torch.device, name: str, columns: int) -> torch.Tensor:
    """CUTLASS 128x4 scale buffer of one 128-row tile; rows past the step stay zero."""
    key = (device, name, columns)
    scales = _SMALL_M_SCALES.get(key)
    if scales is None:
        scales = torch.zeros(128 * columns // 32, device=device, dtype=torch.uint8)
        _SMALL_M_SCALES[key] = scales
    return scales


def _pdl() -> bool:
    return get_env_enable_pdl() and get_sm_version() >= 90


@triton.jit
def _wait_prefetching(rows, span: tl.constexpr, LINES: tl.constexpr):
    """Prefetch ``span`` bytes from each row pointer into L2, then wait on earlier kernels.

    Weights do not depend on earlier kernels, so under PDL their HBM reads overlap them.
    """
    lines = tl.minimum(tl.arange(0, LINES), (span + 127) // 128 - 1)
    tl.inline_asm_elementwise(
        "mov.u32 $0, 0; prefetch.global.L2 [$1];",
        "=r,l",
        [rows[:, None] + lines[None, :] * 128],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    gdc_wait_with_memory_clobber()


@triton.jit
def _store_small_m_output(
    total,
    Y,
    SF,
    M,
    stride_ym,
    columns,
    COLUMNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    """Store BF16 rows, or their MXFP8 quantization when the columns are one 1x32 block.

    The quantization matches ``mxfp8_quantize`` of the BF16 rows: E4M3 values in ``Y``
    and UE8M0 bytes in ``SF`` (CUTLASS 128x4 layout of a single 128-row tile).
    """
    rows = tl.arange(0, BLOCK_M)
    mask = rows[:, None] < M
    output = Y + rows[:, None] * stride_ym + columns[None, :]
    if QUANTIZE:
        values = total.to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.abs(values), 1)
        scale = amax * (1.0 / 448.0)
        bits = scale.to(tl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        exponent = tl.where(scale <= 2.0**-127, 0, tl.minimum(exponent, 254))
        reciprocal = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
        reciprocal = tl.where(amax == 0, 0.0, reciprocal)
        tl.store(output, (values * reciprocal[:, None]).to(tl.float8e4nv), mask)
        block = tl.min(columns, 0) // 32
        offset = (block // 4) * 512 + (rows % 32) * 16 + (rows // 32) * 4 + block % 4
        tl.store(SF + offset, tl.where(rows < M, exponent, 0).to(tl.uint8))
    else:
        tl.store(output, total.to(tl.bfloat16), mask)


@triton.jit
def _split_k_epilogue(
    accumulator,
    Y,
    SF,
    P,
    C,
    M,
    stride_ym,
    columns,
    tile,
    part,
    COLUMNS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    """Store one K part; the last part of a tile adds all parts in a fixed order."""
    rows = tl.arange(0, BLOCK_M)
    mask = rows[:, None] < M
    if SPLIT_K == 1:
        _store_small_m_output(accumulator, Y, SF, M, stride_ym, columns, COLUMNS, BLOCK_M, QUANTIZE)
    else:
        partials = P + rows[:, None] * COLUMNS + columns[None, :]
        tl.store(partials + part * BLOCK_M * COLUMNS, accumulator, mask)
        tl.debug_barrier()
        if tl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu") == SPLIT_K - 1:
            total = tl.load(partials, mask, 0.0, cache_modifier=".cg")
            for index in tl.static_range(1, SPLIT_K):
                total += tl.load(
                    partials + index * BLOCK_M * COLUMNS, mask, 0.0, cache_modifier=".cg"
                )
            _store_small_m_output(total, Y, SF, M, stride_ym, columns, COLUMNS, BLOCK_M, QUANTIZE)
            tl.store(C + tile, 0)


@triton.jit
def _inverse_rope_block128_small_m_kernel(
    X,
    POS,
    CS,
    W,
    S,
    Y,
    SF,
    P,
    C,
    M,
    stride_xm,
    stride_ym,
    GROUPS: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PDL: tl.constexpr,
    PREFETCH_LINES: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    """Y[M, g, :] = inverse_rope(X[M, g]) @ dequant(W[g])^T with block-128 FP8 weights.

    X holds BF16 attention output, heads of 512 channels whose last 64 carry GPT-J
    RoPE; those are rotated back in FP32 on load. Programs own BLOCK_N columns of one
    group and one of SPLIT_K slices of its heads, prefetched into L2 before waiting on
    earlier kernels under PDL. Each 128-wide K chunk is one weight scale block: its
    FP32 dot product is scaled once, as the block-128 BMM does, but the activation
    stays BF16 instead of being quantized to E4M3.
    """
    tile = tl.program_id(0)
    part = tl.program_id(1)
    group = tile // (R // BLOCK_N)
    local = (tile % (R // BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)
    weights = W + group * R * D + local[:, None] * D
    heads: tl.constexpr = D // 512 // SPLIT_K
    if PDL:
        _wait_prefetching(
            W + group * R * D + local * D + part * heads * 512, heads * 512, PREFETCH_LINES
        )
    rows = tl.arange(0, BLOCK_M)
    positions = tl.load(POS + rows, rows < M, 0)
    pairs = tl.arange(0, 64)
    rotary = (rows[:, None] < M) & (pairs >= 32)[None, :]
    trig = positions[:, None] * 64 + tl.where(pairs >= 32, pairs - 32, 0)[None, :]
    # Pairs 32..63 of a head's last chunk are rotary; the rest keep cos 1, sin 0.
    cosine = tl.load(CS + trig, rotary, 1.0)
    sine = tl.load(CS + trig + 32, rotary, 0.0)
    scales = S + (group * (R // 128) + local // 128) * (D // 128)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for head in range(part * heads, part * heads + heads):
        for chunk in tl.static_range(4):
            depth = head * 512 + chunk * 128 + tl.arange(0, 128)
            x = tl.load(
                X + rows[:, None] * stride_xm + group * D + depth[None, :],
                rows[:, None] < M,
                0.0,
            ).to(tl.float32)
            if chunk == 3:
                even, odd = tl.split(tl.reshape(x, (BLOCK_M, 64, 2)))
                x = tl.reshape(
                    tl.join(even * cosine + odd * sine, odd * cosine - even * sine),
                    (BLOCK_M, 128),
                )
            w = tl.load(weights + depth[None, :])
            partial = tl.dot(x.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))
            accumulator += partial * tl.load(scales + head * 4 + chunk)[None, :]
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    _split_k_epilogue(
        accumulator,
        Y,
        SF,
        P,
        C,
        M,
        stride_ym,
        group * R + local,
        tile,
        part,
        GROUPS * R,
        BLOCK_M,
        SPLIT_K,
        QUANTIZE,
    )


def inverse_rope_block128_small_m(
    output: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    name: str,
    block_n: int = 32,
    split_k: int | None = None,
    num_warps: int = 4,
    num_stages: int = 2,
    quantize_output: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Grouped O-A projection of at most ``SMALL_M_ROWS`` decode rows with inverse RoPE fused.

    ``output`` is ``[M, groups * D]`` BF16 attention output (GPT-J rotary tails),
    ``weight`` ``[groups, R, D]`` E4M3 and ``weight_scale`` ``[groups, R / 128, D / 128]``
    FP32. ``split_k`` must divide the ``D / 512`` heads of a group; unset, every head
    up to eight is its own K slice. ``name`` identifies the call site's split-K
    workspace. Returns BF16 ``[M, groups * R]``, or with ``quantize_output`` (32-column
    tiles) its MXFP8 E4M3 values and CUTLASS-swizzled UE8M0 scales as ``mxfp8_quantize``
    lays them out; the scales belong to the call site and are rewritten by its next call.
    """
    rows = output.shape[0]
    groups, rank, depth = weight.shape
    if split_k is None:
        split_k = next((split for split in (8, 4, 2) if depth % (512 * split) == 0), 1)
    if (
        output.dtype != torch.bfloat16
        or output.stride(1) != 1
        or output.shape[1] != groups * depth
        or not 0 < rows <= SMALL_M_ROWS
        or positions.dtype != torch.int32
        or positions.numel() != rows
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or weight_scale.dtype != torch.float32
        or weight_scale.shape != (groups, rank // 128, depth // 128)
        or not weight_scale.is_contiguous()
        or depth % 512
        or (depth // 512) % split_k
        or rank % 128
        or 128 % block_n
        or (quantize_output and block_n != 32)
    ):
        raise ValueError("CSA2 small-M O-A projection got an unsupported input")
    tiles = groups * rank // block_n
    partials, counters = _split_k_workspace(output.device, name, groups * rank, tiles, split_k)
    out = torch.empty(
        (rows, groups * rank),
        device=output.device,
        dtype=torch.float8_e4m3fn if quantize_output else torch.bfloat16,
    )
    scales = _small_m_scales(output.device, name, groups * rank) if quantize_output else out
    pdl = _pdl()
    _inverse_rope_block128_small_m_kernel[(tiles, split_k)](
        output,
        positions,
        cos_sin,
        weight,
        weight_scale,
        out,
        scales,
        partials,
        counters,
        rows,
        output.stride(0),
        out.stride(0),
        groups,
        rank,
        depth,
        SMALL_M_ROWS,
        block_n,
        split_k,
        pdl,
        triton.next_power_of_2(depth // split_k // 128),
        quantize_output,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=pdl,
    )
    return (out, scales) if quantize_output else out


@triton.jit
def _gptj_rope_small_m_kernel(
    Q,
    POS,
    CS,
    AMAX,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    HAS_AMAX: tl.constexpr,
    PDL: tl.constexpr,
):
    """Rotate the last 64 channels of every head of one token in place, as ``mla_rope_inplace``.

    With ``HAS_AMAX`` the token's rotated ``amax(|Q|)`` also raises the int32 at ``AMAX`` to
    its FP32 bits: a BF16 with its sign bit cleared orders as an integer, NaN above infinity.
    """
    token = tl.program_id(0)
    heads = tl.arange(0, BLOCK_H)
    valid = (heads < HEADS)[:, None]
    trig = tl.load(POS + token).to(tl.int64) * 64 + tl.arange(0, 32)
    cosine = tl.load(CS + trig)[None, :]
    sine = tl.load(CS + trig + 32)[None, :]
    base = (token * HEADS + heads[:, None]).to(tl.int64) * HEAD_DIM
    offset = base + (HEAD_DIM - 64) + tl.arange(0, 64)[None, :]
    if PDL:
        gdc_wait_with_memory_clobber()
    x, y = tl.split(tl.reshape(tl.load(Q + offset, valid, 0.0).to(tl.float32), (BLOCK_H, 32, 2)))
    if HAS_AMAX:
        channels = tl.arange(0, NOPE_BLOCK)[None, :]
        nope = tl.load(Q + base + channels, valid & (channels < HEAD_DIM - 64), 0.0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    # A rounded product, then one FMA, then a BF16 round, as the CUDA RoPE kernel.
    rotated = tl.join(tl.fma(cosine, x, -(sine * y)), tl.fma(sine, x, cosine * y))
    rotated = tl.reshape(rotated, (BLOCK_H, 64)).to(tl.bfloat16)
    tl.store(Q + offset, rotated, valid)
    if HAS_AMAX:
        largest = tl.maximum(
            tl.max(tl.max(nope.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF, 1), 0),
            tl.max(tl.max(rotated.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF, 1), 0),
        )
        if largest > 0:
            tl.atomic_max(AMAX, largest << 16)


def gptj_rope_small_m(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    amax: torch.Tensor | None = None,
) -> None:
    """GPT-J RoPE of the last 64 channels of each head of ``q`` (``[M, heads, D]`` BF16), in place.

    For at most ``SMALL_M_ROWS`` tokens; bit-identical to ``mla_rope_inplace`` and launched
    with PDL so it overlaps the end of the projection that produced ``q``. ``amax`` (int32),
    when given, is raised to the FP32 bits of the rotated ``amax(|q|)``, exactly as the CSA2
    staging scale reduction reads it from ``q``.
    """
    rows, heads, depth = q.shape
    if (
        q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or not 0 < rows <= SMALL_M_ROWS
        or depth < 64
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.numel() != rows
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or (
            amax is not None
            and (amax.dtype != torch.int32 or amax.numel() < 1 or amax.device != q.device)
        )
    ):
        raise ValueError("CSA2 small-M RoPE got an unsupported input")
    pdl = _pdl()
    _gptj_rope_small_m_kernel[(rows,)](
        q,
        positions,
        cos_sin,
        positions if amax is None else amax,
        heads,
        triton.next_power_of_2(heads),
        depth,
        triton.next_power_of_2(max(depth - 64, 1)),
        amax is not None,
        pdl,
        num_warps=2 if amax is None else 4,
        enable_fp_fusion=False,
        launch_pdl=pdl,
    )


@triton.jit
def _gptj_rope_e4m3_small_m_kernel(
    Q,
    POS,
    CS,
    Q8,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PDL: tl.constexpr,
    SCALE: tl.constexpr = 1.0,
):
    """One token's ``BLOCK_H`` heads: GPT-J RoPE of the last 64 channels, then E4M3(q * SCALE).

    The rotated channels round to BF16 exactly as ``_gptj_rope_small_m_kernel`` stores them; every
    BF16 value then takes the power-of-two ``SCALE`` exactly and converts with
    ``cvt.rn.satfinite.e4m3x2.f32``, the conversion PrimTS's own query staging applies, so
    ``Q8`` holds the bytes that staging would write.
    """
    token = tl.program_id(0)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid = (heads < HEADS)[:, None]
    trig = tl.load(POS + token).to(tl.int64) * 64 + tl.arange(0, 32)
    cosine = tl.load(CS + trig)[None, :]
    sine = tl.load(CS + trig + 32)[None, :]
    base = (token * HEADS + heads[:, None]).to(tl.int64) * HEAD_DIM
    if PDL:
        # The memory clobber keeps the Q loads below the wait.
        gdc_wait_with_memory_clobber()
    plain = tl.load(Q + base + tl.arange(0, HEAD_DIM)[None, :], valid, 0.0).to(tl.float32)
    rope = base + (HEAD_DIM - 64) + tl.arange(0, 64)[None, :]
    x, y = tl.split(tl.reshape(tl.load(Q + rope, valid, 0.0).to(tl.float32), (BLOCK_H, 32, 2)))
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    rotated = tl.join(tl.fma(cosine, x, -(sine * y)), tl.fma(sine, x, cosine * y))
    rotated = tl.reshape(rotated, (BLOCK_H, 64)).to(tl.bfloat16).to(tl.float32)
    if SCALE != 1.0:
        plain = plain * SCALE
        rotated = rotated * SCALE
    # Pair p of a head holds channels 2p (low byte) and 2p + 1; the first HEAD_DIM / 2 - 32
    # pairs come from the loaded row, the last 32 from the rotated channels.
    pair_base = base // 2
    _store_e4m3_pairs(Q8 + pair_base, plain, valid, BLOCK_H, HEAD_DIM, HEAD_DIM // 2 - 32)
    _store_e4m3_pairs(Q8 + pair_base + (HEAD_DIM // 2 - 32), rotated, valid, BLOCK_H, 64, 32)


@triton.jit
def _store_e4m3_pairs(PAIRS, values, valid, BLOCK_H: tl.constexpr, WIDTH: tl.constexpr, LIMIT):
    """Store the first ``LIMIT`` RN/satfinite E4M3 pairs of each ``[BLOCK_H, WIDTH]`` row."""
    low, high = tl.split(tl.reshape(values, (BLOCK_H, WIDTH // 2, 2)))
    packed = tl.inline_asm_elementwise(
        "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
        "=h,r,r",
        [low, high],
        dtype=tl.int16,
        is_pure=True,
        pack=1,
    )
    pair = tl.arange(0, WIDTH // 2)[None, :]
    tl.store(PAIRS + pair, packed, valid & (pair < LIMIT))


def gptj_rope_e4m3_small_m(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    q8: torch.Tensor,
    *,
    scale_exponent: int = 0,
) -> None:
    """Write the E4M3 query of the RoPE'd ``q`` into ``q8``, leaving ``q`` as is.

    ``q`` is the pre-RoPE BF16 ``[M, heads, D]`` projection output of a small decode step and
    ``q8`` a contiguous ``[M, heads * D]`` E4M3 tensor viewed as int16 pairs. The bytes equal
    ``gptj_rope_small_m`` (``mla_rope_inplace``) followed by PrimTS's RN/satfinite query staging
    at ``2**scale_exponent`` (E4M3(q / 2**e)), in one PDL launch of one program per token and
    four heads.
    """
    rows, heads, depth = q.shape
    if (
        q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or rows <= 0
        or depth != 512
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.numel() != rows
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or q8.dtype != torch.float8_e4m3fn
        or q8.shape != (rows, heads * depth)
        or not q8.is_contiguous()
        or q8.device != q.device
    ):
        raise ValueError("CSA2 small-M RoPE/E4M3 query got an unsupported input")
    block_h = min(4, triton.next_power_of_2(heads))
    pdl = _pdl()
    _gptj_rope_e4m3_small_m_kernel[(rows, triton.cdiv(heads, block_h))](
        q,
        positions,
        cos_sin,
        q8.view(torch.int16),
        heads,
        block_h,
        depth,
        pdl,
        SCALE=2.0**-scale_exponent,
        num_warps=4,
        enable_fp_fusion=False,
        launch_pdl=pdl,
    )


def mxfp8_weight_scale(scale: torch.Tensor | None) -> torch.Tensor | None:
    """CUTLASS-swizzled UE8M0 ``[groups, R * D / 32]`` scales equal to power-of-two 128-block ones.

    ``scale`` is the FP32 ``[groups, R / 128, D / 128]`` block scale. Returns None when
    any block scale is not an exact power of two in the UE8M0 range.
    """
    if scale is None or scale.dtype != torch.float32 or scale.ndim != 3 or scale.numel() == 0:
        return None
    mantissa, exponent = torch.frexp(scale)
    if not bool(((mantissa == 0.5) & (exponent >= -126) & (exponent <= 128)).all()):
        return None
    # 2**k = 0.5 * 2**(k + 1), so the UE8M0 byte k + 127 is exponent + 126.
    rows = (exponent + 126).to(torch.uint8).repeat_interleave(128, 1).repeat_interleave(4, 2)
    return torch.stack(
        [torch.ops.trtllm.block_scale_interleave(group.contiguous()).reshape(-1) for group in rows]
    )


@triton.jit
def _mxfp8_blocks(values):
    """E4M3 values and UE8M0 exponents of rows of 32 FP32 values, as ``mxfp8_quantize``."""
    amax = tl.max(tl.abs(values), 1)
    scale = amax * (1.0 / 448.0)
    bits = scale.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exponent = tl.where(scale <= 2.0**-127, 0, tl.minimum(exponent, 254))
    reciprocal = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    reciprocal = tl.where(amax == 0, 0.0, reciprocal)
    return (values * reciprocal[:, None]).to(tl.float8e4nv), exponent


# The row counts are runtime values, so every token count runs one compiled kernel.
@triton.jit(do_not_specialize=["M", "SF_ROWS"])
def _inverse_rope_mxfp8_kernel(
    X,
    POS,
    CS,
    Q,
    S,
    M,
    SF_ROWS,
    stride_xm,
    D: tl.constexpr,
    HEADS: tl.constexpr,
):
    """One token row x HEADS heads of one group -> E4M3 ``[groups, M, D]`` + swizzled UE8M0.

    Channels 0..447 of each head quantize as loaded. The last 64 carry GPT-J RoPE:
    they load again as pairs, rotate back in FP32 and round to BF16 before their two
    1x32 blocks quantize. Padding rows up to SF_ROWS write zero scales.
    """
    # Element offsets reach groups * M * D, which passes int32 for long token batches.
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    part = tl.program_id(2)
    valid = row < M
    heads = part * HEADS + tl.arange(0, HEADS)
    channel = tl.arange(0, 512)
    column = heads[:, None] * 512 + channel[None, :]
    source = X + row * stride_xm + group * D
    target = Q + (group * M + row) * D
    # CUTLASS 128x4 scale layout per group.
    scales = (
        S
        + group * SF_ROWS * (D // 32)
        + (row // 128) * (D // 32) * 128
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
    )
    plain = (channel < 448)[None, :]
    x = tl.load(source + column, valid & plain, 0.0).to(tl.float32)
    quantized, exponent = _mxfp8_blocks(tl.reshape(x, (HEADS * 16, 32)))
    tl.store(target + column, tl.reshape(quantized, (HEADS, 512)), valid & plain)
    blocks = part * HEADS * 16 + tl.arange(0, HEADS * 16)
    tl.store(
        scales + (blocks // 4) * 512 + blocks % 4,
        tl.where(valid, exponent, 0).to(tl.uint8),
        blocks % 16 < 14,
    )
    tail = heads[:, None] * 512 + 448 + tl.arange(0, 64)[None, :]
    trig = tl.load(POS + row, valid, 0) * 64 + tl.arange(0, 32)
    cosine = tl.load(CS + trig, valid, 1.0)[None, :]
    sine = tl.load(CS + trig + 32, valid, 0.0)[None, :]
    even, odd = tl.split(
        tl.reshape(tl.load(source + tail, valid, 0.0).to(tl.float32), (HEADS, 32, 2))
    )
    rotated = tl.join(even * cosine + odd * sine, odd * cosine - even * sine)
    quantized, exponent = _mxfp8_blocks(
        tl.reshape(rotated.to(tl.bfloat16).to(tl.float32), (HEADS * 2, 32))
    )
    tl.store(target + tail, tl.reshape(quantized, (HEADS, 64)), valid)
    blocks = (heads * 16 + 14)[:, None] + tl.arange(0, 2)[None, :]
    tl.store(
        scales + (blocks // 4) * 512 + blocks % 4,
        tl.reshape(tl.where(valid, exponent, 0).to(tl.uint8), (HEADS, 2)),
    )


def inverse_rope_mxfp8(
    output: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, groups: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse GPT-J RoPE and MXFP8 quantization of ``[M, groups * D]`` BF16 attention output.

    Returns E4M3 ``[groups, M, D]`` and per-group CUTLASS-swizzled UE8M0 scales with
    rows padded to 128.
    """
    rows = output.shape[0]
    depth = output.shape[1] // groups
    sf_rows = triton.cdiv(rows, 128) * 128
    quantized = torch.empty((groups, rows, depth), device=output.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty(groups * sf_rows * (depth // 32), device=output.device, dtype=torch.uint8)
    if groups == 1 and _sm103_lowm_mxfp8_applies(output, 4096, pos=positions, cs=cos_sin):
        torch.ops.trtllm.csa2_invrope_mxfp8_4096(
            output, positions, cos_sin, quantized, scales, bool(_pdl())
        )
        return quantized, scales
    heads = next(count for count in (8, 4, 2, 1) if (depth // 512) % count == 0)
    _inverse_rope_mxfp8_kernel[(sf_rows, groups, depth // 512 // heads)](
        output,
        positions,
        cos_sin,
        quantized,
        scales,
        rows,
        sf_rows,
        output.stride(0),
        depth,
        heads,
        num_warps=2,
    )
    return quantized, scales


@cache
def _kernel_type() -> type:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.dense_blockscaled_gemm_persistent import (
        Sm100BlockScaledPersistentDenseGemmKernel,
    )

    class GroupedOutputGemm(Sm100BlockScaledPersistentDenseGemmKernel):
        @cute.jit
        def wrapper_grouped(
            self,
            m: cutlass.Int64,
            sf_m: cutlass.Int64,
            n: cutlass.Constexpr,
            k: cutlass.Constexpr,
            groups: cutlass.Constexpr,
            a: cute.Pointer,
            b: cute.Pointer,
            sa: cute.Pointer,
            sb: cute.Pointer,
            c: cute.Pointer,
            c_scale: cute.Pointer,
            alpha: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            a_tensor = cute.make_tensor(
                a, cute.make_ordered_layout((m, k, groups), order=(1, 0, 2))
            )
            b_tensor = cute.make_tensor(
                b, cute.make_ordered_layout((n, k, groups), order=(1, 0, 2))
            )
            # Rows are tokens holding every group's ranks side by side: [M, groups * N].
            c_layout = cute.make_layout((m, n, groups), stride=(groups * n, 1, n))
            sa_tensor = cute.make_tensor(
                sa,
                cute.make_ordered_layout(
                    (32, 4, sf_m, 4, k // 128, groups), order=(2, 1, 4, 0, 3, 5)
                ),
            )
            sb_tensor = cute.make_tensor(
                sb,
                cute.make_ordered_layout(
                    (32, 4, n // 128, 4, k // 128, groups), order=(2, 1, 4, 0, 3, 5)
                ),
            )
            if cutlass.const_expr(self.mxfp8_out):
                # The BF16 tile is never stored; its descriptor only needs a valid address.
                quantized = cute.make_tensor(c, c_layout)
                self(
                    a_tensor,
                    b_tensor,
                    sa_tensor,
                    sb_tensor,
                    cute.make_tensor(cute.recast_ptr(c, dtype=cutlass.BFloat16), c_layout),
                    alpha,
                    max_active_clusters,
                    stream,
                    q_fp8_tensor=quantized,
                    out_scale_tensor=cute.make_tensor(
                        c_scale, cute.make_layout((sf_m * 128 * groups * n // 32,))
                    ),
                )
            else:
                self(
                    a_tensor,
                    b_tensor,
                    sa_tensor,
                    sb_tensor,
                    cute.make_tensor(c, c_layout),
                    alpha,
                    max_active_clusters,
                    stream,
                )

    return GroupedOutputGemm


CSA2_GROUPED_OUTPUT_AUTOTUNED_OP = "trtllm::csa2_grouped_output_mxfp8"
_COLD_L2_FLUSH_BYTES = 256 << 20  # 256 MiB
_COMPILED = {}

# Rows from which the 2-CTA kernel walks each 256-row input block's output columns before the
# next block (N-major), so the block stays in L2 rather than streaming the input once per column
# tile. GB300, 8 groups, rank 1024, depth 4096, cold weights, MXFP8 output: 8K rows 195 -> 190 us,
# 16K rows 407 -> 376 us, 32K rows 898 -> 834 us; equal at 2K and 4K.
_MXFP8_N_MAJOR_MIN_ROWS = 4096  # 4K


class _GroupedOutputTactic(NamedTuple):
    tile: tuple[int, int]
    cluster: tuple[int, int]
    swizzle_size: int = 1
    raster_along_m: bool = True
    b_evict_first: bool = False
    early_pdl_mode: int = 0
    pdl_prefetch_b: int = 0
    min_rows: int = 1
    max_rows: int | None = None
    require_quantized: bool = False
    use_sm107_mma: bool = False


# Curated Low-M / Mid-M / High-M grouped O-A persistent CuTe DSL tactics.
# Includes both pdl_prefetch_b=0 and >0 so AutoTuner decouples PDL prefetch from wide FP8 epilogue.
# Indices are stable for AutoTuner JSON cache serialization (append-only).
_GROUPED_OUTPUT_TACTICS: tuple[_GroupedOutputTactic, ...] = (
    # Low-M (rows <= 128)
    _GroupedOutputTactic((128, 64), (1, 1), 1, True, True, 0, 0, min_rows=1, max_rows=128),
    _GroupedOutputTactic((128, 64), (1, 1), 1, False, True, 1, 8, min_rows=1, max_rows=128),
    _GroupedOutputTactic((128, 128), (1, 1), 1, True, True, 0, 0, min_rows=1, max_rows=128),
    _GroupedOutputTactic((128, 128), (1, 1), 1, True, True, 1, 4, min_rows=1, max_rows=128),
    # Mid-M / High-M (rows > 128)
    _GroupedOutputTactic((256, 128), (2, 1), 1, True, False, 0, 0, min_rows=129),
    _GroupedOutputTactic((256, 128), (2, 1), 1, False, False, 0, 0, min_rows=129),
    _GroupedOutputTactic((256, 128), (2, 1), 1, False, True, 1, 4, min_rows=129),
    _GroupedOutputTactic(
        (256, 128), (2, 1), 1, False, False, 2, 0, min_rows=129, require_quantized=True
    ),
    _GroupedOutputTactic((256, 192), (2, 1), 1, True, True, 0, 0, min_rows=129),
    _GroupedOutputTactic((256, 256), (2, 1), 1, True, False, 0, 0, min_rows=129),
    _GroupedOutputTactic((256, 256), (2, 1), 8, False, False, 0, 0, min_rows=2048),
    _GroupedOutputTactic((256, 256), (2, 2), 1, True, False, 0, 0, min_rows=129),
    _GroupedOutputTactic(
        (256, 256), (2, 2), 1, True, True, 2, 0, min_rows=129, require_quantized=True
    ),
)


# SM107 grouped O-A (8 groups of rank 1024 over 4096 channels) row bands that beat the autotuned K32 tactics:
# (first row, last row, tile, cluster, K64 MMA); K64 changes only the MMA's K step; other rows keep the autotuner.
_SM107_OA_SHAPE = (8, 1024, 4096)
_SM107_OA_BANDS = (
    (129, 256, (256, 128), (2, 1), True),
    (257, 384, (128, 128), (1, 1), False),  # one wave of 1-CTA tiles, the K32 bits
    (641, 768, (256, 256), (2, 1), True),  # one wave of 2x1 clusters
    (769, 1100, (256, 192), (2, 1), True),
    (1101, 1536, (256, 256), (2, 1), True),
    (2049, 2304, (256, 256), (2, 1), True),
    (2305, 2880, (256, 192), (2, 1), True),
)
# The most band rows that release their dependents early: the decode steps of attention-DP ranks.
_SM107_OA_EARLY_RELEASE_MAX_ROWS = 256


def _sm107_grouped_output_tactic(rows: int, groups: int, rank: int, depth: int):
    """The SM107 band's grouped O-A tactic for ``rows``, else None (the autotuned tactics serve the rows)."""
    if (groups, rank, depth) != _SM107_OA_SHAPE or get_sm_version() != 107:
        return None
    for lo, hi, tile, cluster, k64 in _SM107_OA_BANDS:
        if lo <= rows <= hi:
            return _GroupedOutputTactic(tile, cluster, use_sm107_mma=k64)
    return None


def _default_grouped_output_tactic(rows: int) -> _GroupedOutputTactic:
    if rows <= 128:
        return _GroupedOutputTactic((128, 64), (1, 1), 1, True, True, 0, 0)
    return _GroupedOutputTactic((256, 128), (2, 1), 1, rows < _MXFP8_N_MAJOR_MIN_ROWS, False, 0, 0)


def _grouped_output_cache_key(
    device_index: int,
    tactic: _GroupedOutputTactic,
    rank: int,
    depth: int,
    groups: int,
    quantize_output: bool,
    active: int,
) -> tuple:
    tile, cluster = tactic.tile, tactic.cluster
    reclaim_sc = quantize_output
    wide_fp8_epi = quantize_output and tile[1] % 64 == 0 and rank % 64 == 0
    return (
        device_index,
        tile,
        cluster,
        tactic.swizzle_size,
        tactic.raster_along_m,
        tactic.b_evict_first,
        tactic.early_pdl_mode,
        tactic.pdl_prefetch_b,
        reclaim_sc,
        wide_fp8_epi,
        rank,
        depth,
        groups,
        quantize_output,
        active,
        tactic.use_sm107_mma,
    )


def _max_active_clusters_for(device_index: int, cluster: tuple[int, int]) -> int | None:
    return cached_max_active_clusters(device_index, cluster[0] * cluster[1])


def _valid_grouped_output_tactics(rows: int, rank: int, quantize_output: bool) -> list[int]:
    valid: list[int] = []
    for idx, tactic in enumerate(_GROUPED_OUTPUT_TACTICS):
        if rows < tactic.min_rows or (tactic.max_rows is not None and rows > tactic.max_rows):
            continue
        if tactic.require_quantized and not quantize_output:
            continue
        tile, cluster = tactic.tile, tactic.cluster
        if tile[1] == 256 and rank % 256 != 0:
            continue
        if cluster[1] > 1 and rank < tile[1] * cluster[1]:
            continue
        valid.append(idx)
    return valid


def _grouped_output_lookup(
    device_index: int | None,
    tactic: _GroupedOutputTactic,
    rank: int,
    depth: int,
    groups: int,
    quantize_output: bool,
) -> tuple[int | None, tuple | None]:
    active = _max_active_clusters_for(device_index, tactic.cluster)
    if active is None:
        return None, None
    key = _grouped_output_cache_key(
        device_index, tactic, rank, depth, groups, quantize_output, active
    )
    return active, key


def _run_grouped_output_mxfp8(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    *,
    quantize_output: bool,
    tactic: _GroupedOutputTactic,
    cache: dict | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    groups, rows, depth = quantized.shape
    rank = weight.shape[1]
    tile, cluster = tactic.tile, tactic.cluster
    reclaim_sc = quantize_output
    wide_fp8_epi = quantize_output and tile[1] % 64 == 0 and rank % 64 == 0
    store = cache if isinstance(cache, jit_share.SharedKernelCache) else _COMPILED
    active, key = _grouped_output_lookup(
        quantized.device.index, tactic, rank, depth, groups, quantize_output
    )
    if (key is None or key not in store) and torch.cuda.is_current_stream_capturing():
        logger.warning(
            "[CSA2] Skipping grouped_output_mxfp8 during CUDA graph capture: uncompiled kernel "
            "for tile=%s cluster=%s shape=(rows=%d, groups=%d, rank=%d, depth=%d, quant=%s)",
            tile,
            cluster,
            rows,
            groups,
            rank,
            depth,
            quantize_output,
        )
        return None
    assert key is not None and active is not None
    sf_rows = triton.cdiv(rows, 128) * 128
    if quantize_output:
        projected, _ = alloc_tma_padded(
            rows, groups * rank, dtype=torch.float8_e4m3fn, device=quantized.device
        )
        projected_scale = torch.empty(
            sf_rows * groups * rank // 32, device=quantized.device, dtype=torch.uint8
        )
    else:
        projected = torch.empty(
            (rows, groups * rank), device=quantized.device, dtype=torch.bfloat16
        )
        projected_scale = projected
    tensors = (quantized, weight, scales, weight_scale, projected, projected_scale)
    if key not in store:
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E4M3FN if quantize_output else cutlass.BFloat16,
            cutlass.Uint8,
        )
        pointers = [
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for tensor, dtype in zip(tensors, dtypes)
        ]
        kernel = _kernel_type()(
            32,
            tile,
            cluster,
            use_prefetch=False,
            swizzle_size=tactic.swizzle_size,
            raster_along_m=tactic.raster_along_m,
            mxfp8_out=quantize_output,
            reclaim_sc=reclaim_sc,
            b_evict_first=tactic.b_evict_first,
            wide_fp8_epi=wide_fp8_epi,
            early_pdl=tactic.early_pdl_mode > 0,
            early_pdl_mode=tactic.early_pdl_mode if tactic.early_pdl_mode > 0 else 1,
            pdl_prefetch_b=tactic.pdl_prefetch_b,
            use_sm107_mma=tactic.use_sm107_mma,
        )
        store[key] = cute.compile(
            kernel.wrapper_grouped,
            rows,
            sf_rows // 128,
            rank,
            depth,
            groups,
            *pointers,
            cute.runtime.from_dlpack(alpha),
            active,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
    store[key](rows, sf_rows // 128, *(tensor.data_ptr() for tensor in tensors), alpha)
    return (projected, projected_scale) if quantize_output else projected


class GroupedOutputMXFP8Runner(TunableRunner):
    """AutoTuner runner for the grouped MXFP8 O-A projection with Fast Epilogue v2."""

    # Tune independently per rank (no collectives inside choose_one, safe under attention DP where
    # ranks may take different output paths) and merge winners via agree_mxfp8_tactics().
    tuning_config = TuningConfig(
        cold_l2_flush_bytes=_COLD_L2_FLUSH_BYTES,
        distributed_tuning_strategy=DistributedTuningStrategy.INDEPENDENT,
        build_strategy=BuildStrategy.SHARED,
    )
    kernel_cache: ClassVar[dict] = _COMPILED
    primes_cached_tactics: ClassVar[bool] = True

    def __init__(self, quantize_output: bool) -> None:
        self.quantize_output = quantize_output

    def unique_id(self) -> tuple[bool]:
        return (self.quantize_output,)

    def get_valid_tactics(
        self, inputs: list[torch.Tensor], profile: OptimizationProfile | None, **kwargs
    ) -> list[int]:
        quantized, scales, weight, weight_scale, alpha = inputs
        return _valid_grouped_output_tactics(
            quantized.shape[1], weight.shape[1], self.quantize_output
        )

    def forward(
        self, inputs: list[torch.Tensor], *, tactic: int = -1
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
        quantized, scales, weight, weight_scale, alpha = inputs
        if tactic == -1:
            cfg = _default_grouped_output_tactic(quantized.shape[1])
        else:
            cfg = _GROUPED_OUTPUT_TACTICS[tactic]
        return _run_grouped_output_mxfp8(
            quantized,
            scales,
            weight,
            weight_scale,
            alpha,
            quantize_output=self.quantize_output,
            tactic=cfg,
            cache=self.kernel_cache,
        )


def _select_grouped_output_tactic(
    device_index: int | None,
    rows: int,
    weight_shape: tuple[int, ...],
    weight_scale_shape: tuple[int, ...],
    alpha_shape: tuple[int, ...],
    quantize_output: bool,
    *,
    capturing: bool,
    runner: GroupedOutputMXFP8Runner | None = None,
    prequantized_shapes: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> int | None:
    """Resolve the cached/default grouped O-A tactic; returns None if capture would compile."""
    groups, rank, depth = weight_shape
    if runner is None:
        runner = GroupedOutputMXFP8Runner(quantize_output)
    sf_rows = triton.cdiv(rows, 128) * 128
    input_shapes = (
        (groups, rows, depth) if prequantized_shapes is None else prequantized_shapes[0],
        (groups * sf_rows * depth // 32,)
        if prequantized_shapes is None
        else prequantized_shapes[1],
        weight_shape,
        weight_scale_shape,
        alpha_shape,
    )
    hit, _, cached_tactic, _ = AutoTuner.get().profiling_cache.search_cache(
        CSA2_GROUPED_OUTPUT_AUTOTUNED_OP,
        [runner],
        input_shapes,
        runner.tuning_config,
        apply_map_to_tuning_buckets=False,
    )
    tactic: int = cached_tactic if hit else -1
    if not capturing:
        return tactic
    cfg = _default_grouped_output_tactic(rows) if tactic == -1 else _GROUPED_OUTPUT_TACTICS[tactic]
    store = (
        runner.kernel_cache
        if isinstance(runner.kernel_cache, jit_share.SharedKernelCache)
        else _COMPILED
    )
    _, key = _grouped_output_lookup(device_index, cfg, rank, depth, groups, quantize_output)
    if key is not None and key in store:
        return tactic
    # If no exact-row profile existed (e.g. warmup pass skipped), reuse any already
    # compiled valid tactic for this shape instead of failing capture.
    if tactic == -1:
        for cand_idx in _valid_grouped_output_tactics(rows, rank, quantize_output):
            _, cand_key = _grouped_output_lookup(
                device_index,
                _GROUPED_OUTPUT_TACTICS[cand_idx],
                rank,
                depth,
                groups,
                quantize_output,
            )
            if cand_key is not None and cand_key in store:
                return cand_idx
    return None


def grouped_output_mxfp8_ready(
    device: torch.device,
    rows: int,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    quantize_output: bool,
) -> bool:
    """Whether ``grouped_output_mxfp8`` can run without compiling during CUDA graph capture."""
    if not torch.cuda.is_current_stream_capturing():
        return True
    band = _sm107_grouped_output_tactic(rows, *weight.shape)
    if band is not None:
        _, key = _grouped_output_lookup(
            device.index, band, weight.shape[1], weight.shape[2], weight.shape[0], quantize_output
        )
        return key is not None and key in _COMPILED
    return (
        _select_grouped_output_tactic(
            device.index,
            rows,
            weight.shape,
            weight_scale.shape,
            alpha.shape,
            quantize_output,
            capturing=True,
        )
        is not None
    )


def grouped_output_mxfp8(
    output: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    *,
    quantize_output: bool = False,
    prequantized: tuple[torch.Tensor, torch.Tensor] | None = None,
    raster_along_m: bool | None = None,
    tune: bool | None = None,
    early_release: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    """Grouped O-A of BF16 attention output with inverse RoPE, as MXFP8 GEMMs.

    ``output`` is ``[M, groups * D]`` BF16 with GPT-J rotary tails on each 512-channel
    head, ``weight`` ``[groups, R, D]`` E4M3, ``weight_scale`` from ``mxfp8_weight_scale``
    and ``alpha`` a unit FP32 scalar. ``prequantized``, when given, is what
    ``inverse_rope_mxfp8`` makes of ``output``, which is then not read. Returns BF16
    ``[M, groups * R]``, or with ``quantize_output`` its MXFP8 E4M3 values and
    CUTLASS-swizzled UE8M0 scales as ``mxfp8_quantize`` lays them out. Returns None while
    a graph capture would have to compile the GEMM.
    ``raster_along_m`` sets the persistent tile order of the 2-CTA kernel (same bits); by
    default N-major from ``_MXFP8_N_MAJOR_MIN_ROWS`` rows.
    ``early_release`` (every reader waits for this grid): small SM107 band steps release dependents after the last load.
    """
    rows = output.shape[0]
    groups, rank, depth = weight.shape
    if (
        rows == 0
        or output.dtype != torch.bfloat16
        or output.stride(1) != 1
        or output.stride(0) % 8
        or output.shape[1] != groups * depth
        or positions.numel() != rows
        or positions.dtype not in (torch.int32, torch.int64)
        or not positions.is_contiguous()
        or cos_sin.dtype != torch.float32
        or not cos_sin.is_contiguous()
        or weight.dtype != torch.float8_e4m3fn
        or not weight.is_contiguous()
        or weight_scale.dtype != torch.uint8
        or weight_scale.numel() != groups * rank * depth // 32
        or not weight_scale.is_contiguous()
        or alpha.dtype != torch.float32
        or alpha.numel() != 1
        or depth % 512
        or rank % 128
    ):
        raise ValueError("CSA2 grouped MXFP8 O-A projection got an unsupported input")
    capturing = torch.cuda.is_current_stream_capturing()
    band = (
        _sm107_grouped_output_tactic(rows, groups, rank, depth) if raster_along_m is None else None
    )
    if band is not None and early_release and rows <= _SM107_OA_EARLY_RELEASE_MAX_ROWS:
        from tensorrt_llm._torch.kernels.blackwell.utils import TRTLLM_ENABLE_PDL

        if TRTLLM_ENABLE_PDL:
            band = band._replace(early_pdl_mode=1)
    if raster_along_m is not None or band is not None:
        cfg = band if band is not None else _default_grouped_output_tactic(rows)
        if band is None and rows > 128:
            cfg = cfg._replace(raster_along_m=raster_along_m)
        if capturing:
            _, key = _grouped_output_lookup(
                output.device.index, cfg, rank, depth, groups, quantize_output
            )
            if key is None or key not in _COMPILED:
                return None
        quantized, scales = (
            prequantized
            if prequantized is not None
            else inverse_rope_mxfp8(output, positions, cos_sin, groups)
        )
        return _run_grouped_output_mxfp8(
            quantized,
            scales,
            weight,
            weight_scale,
            alpha,
            quantize_output=quantize_output,
            tactic=cfg,
            cache=_COMPILED,
        )
    if capturing:
        # Never profile or compile inside CUDA graph capture.
        tune = False
    elif tune is None:
        from tensorrt_llm._torch.modules.linear import _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE

        tune = _FLASHINFER_MXFP8_AUTOTUNE_ACTIVE.get() or AutoTuner.get().is_tuning_mode
    runner = GroupedOutputMXFP8Runner(quantize_output)
    tuner = AutoTuner.get()
    tactic: int = -1
    if not tune:
        # Check kernel compilation BEFORE running inverse_rope_mxfp8 so capture misses do not
        # record discarded inverse-RoPE kernels into the CUDA graph.
        selected = _select_grouped_output_tactic(
            output.device.index,
            rows,
            weight.shape,
            weight_scale.shape,
            alpha.shape,
            quantize_output,
            capturing=capturing,
            runner=runner,
            prequantized_shapes=(
                None if prequantized is None else (prequantized[0].shape, prequantized[1].shape)
            ),
        )
        if selected is None:
            logger.warning(
                "[CSA2] Skipping grouped_output_mxfp8 during CUDA graph capture: "
                "no compiled tactic for shape=(rows=%d, groups=%d, rank=%d, depth=%d, quant=%s)",
                rows,
                groups,
                rank,
                depth,
                quantize_output,
            )
            return None
        tactic = selected
    quantized, scales = (
        prequantized
        if prequantized is not None
        else inverse_rope_mxfp8(output, positions, cos_sin, groups)
    )
    inputs = [quantized, scales, weight, weight_scale, alpha]
    if tune:
        with autotune(tune_mode=True, skip_dynamic_tuning_buckets=True, quiet=True):
            _, tactic = tuner.choose_one(
                CSA2_GROUPED_OUTPUT_AUTOTUNED_OP, [runner], runner.tuning_config, inputs
            )
    return runner(inputs, tactic=tactic)


def prewarm_grouped_output_mxfp8(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    *,
    quantize_output: bool,
    max_rows: int,
) -> int:
    """Compile the default grouped MXFP8 O-A tactics reachable up to ``max_rows``.

    The CuTe cache keys on tactic and weight geometry, not row count.
    One minimal launch per tactic compiles all serving row counts in that regime.
    Returns the number of kernels compiled on this call.
    """
    if (
        max_rows <= 0
        or torch.cuda.is_current_stream_capturing()
        or not weight.is_cuda
        or not is_sm_100f()
        or weight.ndim != 3
        or weight.dtype != torch.float8_e4m3fn
        or weight_scale.dtype != torch.uint8
        or alpha.dtype != torch.float32
        or alpha.numel() != 1
        or not all(t.is_contiguous() for t in (weight, weight_scale, alpha))
    ):
        return 0
    groups, rank, depth = weight.shape
    if (
        rank % 128
        or depth % 128
        or weight_scale.shape != (groups, rank * depth // 32)
        or weight_scale.device != weight.device
        or alpha.device != weight.device
    ):
        return 0
    tactics: list[_GroupedOutputTactic] = []
    for sample_rows in (1, 129, _MXFP8_N_MAJOR_MIN_ROWS):
        if sample_rows <= max_rows:
            tactic = _default_grouped_output_tactic(sample_rows)
            if tactic not in tactics:
                tactics.append(tactic)
    device = weight.device
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    cache = GroupedOutputMXFP8Runner.kernel_cache
    store = cache if isinstance(cache, jit_share.SharedKernelCache) else _COMPILED
    compiled = 0
    with torch.cuda.device(device):
        for tactic in tactics:
            _, key = _grouped_output_lookup(
                device_index, tactic, rank, depth, groups, quantize_output
            )
            if key is None or key in store:
                continue
            rows = tactic.tile[0]
            quantized = torch.zeros((groups, rows, depth), dtype=torch.float8_e4m3fn, device=device)
            scales = torch.full(
                (groups * rows * depth // 32,), 127, dtype=torch.uint8, device=device
            )
            _run_grouped_output_mxfp8(
                quantized,
                scales,
                weight,
                weight_scale,
                alpha,
                quantize_output=quantize_output,
                tactic=tactic,
                cache=cache,
            )
            compiled += 1
    return compiled


_DENSE_TILE, _DENSE_CLUSTER = (256, 256), (2, 2)
# From this many bytes of E4M3 input, the 2-CTA kernel walks each 256-row input block's output
# columns before the next block (N-major, on 2x1 clusters), so the block stays in L2 rather than
# streaming the input once per column tile (same bits). GB300, O-B (N 5120, K 8192), cold weights:
# 16K rows 484 -> 460 us, 32K rows 982 -> 917 us; equal at 8K rows, slower at 4K.
_DENSE_N_MAJOR_MIN_BYTES = 128 << 20  # 128 MiB
# SM107: very wide outputs take 2x1 clusters where 2x2 would need an extra wave (same tile and K order, same bits).
_DENSE_WIDE_PAIR_MIN_COLUMNS = 16384
_DENSE_WIDE_PAIR_ROWS = (1, 1023)


_DENSE_OB_SCHEDULE = (_DENSE_TILE, (2, 1), True)


def _sm103_ob_weight(device: torch.device, columns: int, depth: int) -> bool:
    return (columns, depth) == (5120, 8192) and is_sm103_device(device)


def _dense_wide_pair(device: torch.device, columns: int, rows: int) -> bool:
    """Whether SM107 runs this very wide output on 2x1 clusters (`_DENSE_WIDE_PAIR_ROWS`)."""
    if (
        columns < _DENSE_WIDE_PAIR_MIN_COLUMNS
        or not _DENSE_WIDE_PAIR_ROWS[0] <= rows <= _DENSE_WIDE_PAIR_ROWS[1]
        or get_sm_version() != 107
    ):
        return False
    if rows > _DENSE_TILE[0]:
        return True
    index = device.index if device.index is not None else torch.cuda.current_device()
    tiles = triton.cdiv(columns, _DENSE_TILE[1])
    pairs = cached_max_active_clusters(index, 2)
    quads = cached_max_active_clusters(index, 4)
    return (
        pairs is not None and quads is not None and tiles <= pairs and triton.cdiv(tiles, 2) > quads
    )


def _dense_schedule(device: torch.device, columns: int, depth: int, rows: int) -> tuple:
    """Select the tile, cluster shape and M-major order for the dense MXFP8 projection."""
    if 3584 < rows <= 3840 and _sm103_ob_weight(device, columns, depth):
        return _DENSE_OB_SCHEDULE
    if rows * depth >= _DENSE_N_MAJOR_MIN_BYTES:
        return _DENSE_TILE, (2, 1), False
    if _dense_wide_pair(device, columns, rows):
        return _DENSE_TILE, (2, 1), True
    return _DENSE_TILE, _DENSE_CLUSTER, True


def _dense_key(device: torch.device, columns: int, depth: int, schedule: tuple) -> tuple:
    return ("dense", device.index, *schedule, columns, depth)


def dense_mxfp8_gemm_compiled(device: torch.device, columns: int, depth: int, rows: int) -> bool:
    """Whether ``dense_mxfp8_gemm`` is compiled for ``rows`` rows and an ``[N, K]`` weight, so a
    graph capture can run it."""
    schedule = _dense_schedule(device, columns, depth, rows)
    return _dense_key(device, columns, depth, schedule) in _COMPILED


def dense_mxfp8_gemm(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    alpha: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """BF16 ``activation @ weight.T`` of MXFP8 operands on the persistent CuTe DSL GEMM.

    ``activation`` is E4M3 ``[M, K]`` and ``weight`` E4M3 ``[N, K]``, each with
    CUTLASS-swizzled UE8M0 scales (activation rows padded to 128), and ``alpha`` a unit
    FP32 scalar. The result equals ``mxfp8_mxfp8_gemm`` byte for byte; measured on GB300
    for the O-B shape (N 5120, K 8192), 2-CTA 256x256 tiles on 2x2 clusters beat the
    autotuned CUTLASS GEMM from 1024 rows on. A contiguous BF16 ``[M, N]`` ``out`` receives it.
    """
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    rows, depth = activation.shape
    columns = weight.shape[0]
    if (
        rows == 0
        or activation.dtype != torch.float8_e4m3fn
        or weight.dtype != torch.float8_e4m3fn
        or weight.shape[1] != depth
        or depth % 128
        or columns % 256
        or activation_scale.dtype != torch.uint8
        or activation_scale.numel() != triton.cdiv(rows, 128) * 128 * depth // 32
        or weight_scale.dtype != torch.uint8
        or weight_scale.numel() != columns * depth // 32
        or alpha.dtype != torch.float32
        or alpha.numel() != 1
        or not all(
            tensor.is_contiguous()
            for tensor in (activation, activation_scale, weight, weight_scale, alpha)
        )
    ):
        raise ValueError("CSA2 dense MXFP8 GEMM got an unsupported input")
    schedule = _dense_schedule(activation.device, columns, depth, rows)
    key = _dense_key(activation.device, columns, depth, schedule)
    use_caller_out = (
        out is not None
        and out.shape == (rows, columns)
        and out.dtype == torch.bfloat16
        and out.device == activation.device
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
    )
    target_rows = tma_padded_row_target(rows)
    rows_exec = (
        target_rows if (not use_caller_out and can_tma_pad_input(activation, target_rows)) else rows
    )
    sf_rows = triton.cdiv(rows_exec, 128) * 128
    if out is not None and use_caller_out:
        output = out
    else:
        output = torch.empty((rows_exec, columns), device=activation.device, dtype=torch.bfloat16)
    tensors = (activation, weight, activation_scale, weight_scale, output, output)
    if key not in _COMPILED:
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float8E8M0FNU,
            cutlass.Float8E8M0FNU,
            cutlass.BFloat16,
            cutlass.Uint8,
        )
        pointers = [
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for tensor, dtype in zip(tensors, dtypes)
        ]
        # M is dynamic. Compile the short O-B schedule with the first eager O-B call.
        schedules = [schedule]
        if schedule != _DENSE_OB_SCHEDULE and _sm103_ob_weight(activation.device, columns, depth):
            schedules.append(_DENSE_OB_SCHEDULE)
        for candidate in schedules:
            candidate_key = _dense_key(activation.device, columns, depth, candidate)
            if candidate_key in _COMPILED:
                continue
            tile, cluster, raster_along_m = candidate
            # One group of the grouped O-A kernel is a plain [M, N] GEMM.
            kernel = _kernel_type()(32, tile, cluster, raster_along_m=raster_along_m)
            active = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
            _COMPILED[candidate_key] = cute.compile(
                kernel.wrapper_grouped,
                rows_exec,
                sf_rows // 128,
                columns,
                depth,
                1,
                *pointers,
                cute.runtime.from_dlpack(alpha),
                active,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--opt-level 2 --enable-tvm-ffi",
            )
    _COMPILED[key](rows_exec, sf_rows // 128, *(tensor.data_ptr() for tensor in tensors), alpha)
    return output[:rows] if rows_exec != rows else output


@cache
def _block128_kernel_type() -> type:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.blockwise_gemm.blockwise_gemm import (
        Sm100BlockwiseGemmKernel,
    )

    class GroupedBlock128OutputGemm(Sm100BlockwiseGemmKernel):
        @cute.jit
        def wrapper_mxfp8(
            self,
            m: cutlass.Int32,
            sf_m: cutlass.Int32,
            n: cutlass.Constexpr,
            k: cutlass.Constexpr,
            groups: cutlass.Constexpr,
            a: cute.Pointer,
            b: cute.Pointer,
            sa: cute.Pointer,
            c: cute.Pointer,
            c_scale: cute.Pointer,
            sb: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            # ``sb`` is a tensor so that TVM FFI finds the device stream.
            # Rows are tokens holding every group's ranks side by side: [M, groups * N].
            c_layout = cute.make_layout((m, n, groups), stride=(groups * n, 1, n))
            self(
                cute.make_tensor(a, cute.make_ordered_layout((m, k, groups), order=(1, 0, 2))),
                cute.make_tensor(b, cute.make_ordered_layout((n, k, groups), order=(1, 0, 2))),
                # The BF16 tile is never stored; its descriptor only sizes the output.
                cute.make_tensor(cute.recast_ptr(c, dtype=cutlass.BFloat16), c_layout),
                cute.make_tensor(
                    sa, cute.make_ordered_layout((sf_m, k // 128, groups), order=(0, 1, 2))
                ),
                cute.make_tensor(
                    sb.iterator,
                    cute.make_ordered_layout((n // 128, k // 128, groups), order=(1, 0, 2)),
                ),
                max_active_clusters,
                stream,
                c_fp8=cute.make_tensor(c, c_layout),
                c_scale=cute.make_tensor(
                    c_scale, cute.make_layout(((m + 127) // 128 * 128 * groups * n // 32,))
                ),
            )

    return GroupedBlock128OutputGemm


@cache
def _n256_kernel_type() -> type:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.blockwise_gemm.blockwise_gemm_n256 import (
        Sm100BlockwiseGemmMxfp8N256Kernel,
    )

    class GroupedN256OutputGemm(Sm100BlockwiseGemmMxfp8N256Kernel):
        @cute.jit
        def wrapper_mxfp8(
            self,
            m: cutlass.Int32,
            sf_m: cutlass.Int32,
            n: cutlass.Constexpr,
            k: cutlass.Constexpr,
            groups: cutlass.Constexpr,
            a: cute.Pointer,
            b: cute.Pointer,
            sa: cute.Pointer,
            c: cute.Pointer,
            c_scale: cute.Pointer,
            sb: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            # Same operands and token-major output as the 256x128 kernel's ``wrapper_mxfp8``.
            self(
                cute.make_tensor(a, cute.make_ordered_layout((m, k, groups), order=(1, 0, 2))),
                cute.make_tensor(b, cute.make_ordered_layout((n, k, groups), order=(1, 0, 2))),
                cute.make_tensor(c, cute.make_layout((m, n, groups), stride=(groups * n, 1, n))),
                cute.make_tensor(
                    sa, cute.make_ordered_layout((sf_m, k // 128, groups), order=(0, 1, 2))
                ),
                cute.make_tensor(
                    sb.iterator,
                    cute.make_ordered_layout((n // 128, k // 128, groups), order=(1, 0, 2)),
                ),
                max_active_clusters,
                stream,
                out_sf=cute.make_tensor(
                    c_scale, cute.make_layout(((m + 127) // 128 * 128 * groups * n // 32,))
                ),
            )

    return GroupedN256OutputGemm


# Rows from which the 2-CTA 256x256 tiles beat the 256x128 ones on GB300 when a context pass
# brings each layer's weights in cold.
_N256_MIN_ROWS = 4096  # 4K
_BLOCK128_COMPILED = {}


def grouped_output_block128_mxfp8(
    data: torch.Tensor,
    scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    cluster: tuple[int, int] | None = None,
    raster_along_m: bool = False,
    n256: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grouped O-A of 1x128 block-scaled E4M3 attention output, quantized to MXFP8 for O-B.

    ``data`` is E4M3 ``[groups, M, D]`` with FP32 ``scale`` ``[groups, D / 128, pad4(M)]``
    (one scale per token and 128 channels), ``weight`` E4M3 ``[groups, R, D]`` with FP32
    128x128 block scales ``[groups, R / 128, D / 128]``. Returns the projection's MXFP8
    E4M3 values ``[M, groups * R]`` and CUTLASS-swizzled UE8M0 scales, as ``mxfp8_quantize``
    of the BF16 projection lays them out, without materializing that BF16 tensor.
    ``cluster`` overrides the measured cluster shape of the 2-CTA 256x128 tiles;
    ``raster_along_m`` sets the persistent tile order (same bits); N-major order keeps a
    group's 128-row input block in L2 while its output columns are computed.
    ``n256`` runs the N-major 2-CTA 256x256-tile kernel instead (same bits; default from
    ``_N256_MIN_ROWS`` rows when the rank is a multiple of 256).
    """
    import cutlass
    import cutlass.cute as cute

    from tensorrt_llm._torch.kernels.blackwell.utils import make_ptr

    groups, rows, depth = data.shape
    rank = weight.shape[1]
    if (
        rows == 0
        or data.dtype != torch.float8_e4m3fn
        or not data.is_contiguous()
        or weight.dtype != torch.float8_e4m3fn
        or weight.shape != (groups, rank, depth)
        or not weight.is_contiguous()
        or scale.dtype != torch.float32
        or scale.shape != (groups, depth // 128, (rows + 3) // 4 * 4)
        or not scale.is_contiguous()
        or weight_scale.dtype != torch.float32
        or weight_scale.shape != (groups, rank // 128, depth // 128)
        or not weight_scale.is_contiguous()
        or depth % 128
        or rank % 128
    ):
        raise ValueError("CSA2 grouped block-128 O-A projection got an unsupported input")
    if n256 is None:
        n256 = _N256_MIN_ROWS <= rows and rank % 256 == 0
    elif n256 and rank % 256:
        raise ValueError("The 256x256-tile O-A needs a rank that is a multiple of 256")
    # Measured on GB300 at 16K rows: 2-CTA 256x128 tiles on 2x2 clusters. A cluster cannot
    # span groups, so it pairs N tiles only when every group has an even number of them
    # (a pair would otherwise idle half its CTAs).
    tactic = (True, (256, 128), cluster or (2, 2 if rank % 256 == 0 else 1))
    key = (
        (data.device.index, "n256", rank, depth, groups)
        if n256
        else (data.device.index, tactic, rank, depth, groups, raster_along_m)
    )
    sf_rows = triton.cdiv(rows, 128) * 128
    projected = torch.empty((rows, groups * rank), device=data.device, dtype=torch.float8_e4m3fn)
    projected_scale = torch.empty(
        sf_rows * groups * rank // 32, device=data.device, dtype=torch.uint8
    )
    tensors = (data, weight, scale, projected, projected_scale)
    if key not in _BLOCK128_COMPILED:
        dtypes = (
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            cutlass.Float32,
            cutlass.Float8E4M3FN,
            cutlass.Uint8,
        )
        pointers = [
            make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
            for tensor, dtype in zip(tensors, dtypes)
        ]
        use_2cta, tile, cluster = tactic
        if n256:
            cluster = (2, 1)  # the 256x256-tile kernel's fixed cluster shape
            kernel = _n256_kernel_type()()
        else:
            kernel = _block128_kernel_type()(
                cutlass.Float32,
                use_2cta,
                tile,
                cluster,
                mxfp8_out=True,
                raster_along_m=raster_along_m,
            )
        active = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
        _BLOCK128_COMPILED[key] = cute.compile(
            kernel.wrapper_mxfp8,
            rows,
            (rows + 3) // 4 * 4,
            rank,
            depth,
            groups,
            *pointers,
            cute.runtime.from_dlpack(weight_scale),
            active,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--opt-level 2 --enable-tvm-ffi",
        )
    _BLOCK128_COMPILED[key](
        rows, (rows + 3) // 4 * 4, *(tensor.data_ptr() for tensor in tensors), weight_scale
    )
    return projected, projected_scale

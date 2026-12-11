# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LayerNorm + adaLN modulate + NVFP4 quantize of an NVFP4 block's input in one Triton pass.

Without this op, the sm_107 NVFP4 block computes ``(1 + scale) * LayerNorm(x) + shift`` (FP32
LayerNorm, no affine) as one Inductor reduction kernel that writes the BF16 modulated rows, and
then quantizes them with ``torch.ops.trtllm.tunable_fp4_quantize`` for the Prims-TS QKV GEMM
and the gate_up GEMM (one quantize, shared). This op computes the same values in one kernel and
returns what the quantize returns: E2M1 codes ``[M, D / 2]`` uint8 and 128x4-swizzled E4M3
block scales ``[ceil128(M) * D / 16]`` uint8. The BF16 modulated rows are never written: no
consumer reads them once the quantize is shared.

**Not bitwise.** The arithmetic is the block's, but the LayerNorm statistics are summed in
another FP32 order than Inductor's, so the BF16 modulated value, and with it an E2M1 code or an
E4M3 block scale, can differ from the unfused path's at a rounding boundary. Per row (one
program, D = 3072 as three register-resident chunks of 1024):

- ``mean = sum(x) / D``, ``var = sum((x - mean)^2) / D`` in FP32 (two passes over the
  registers), ``rstd = rsqrt(var + eps)`` (libdevice, as Inductor), ``v = (x - mean) * rstd``.
  Inductor uses a looped Welford reduction instead: the same mathematical mean and variance
  with another FP32 accumulation order, so ``rstd`` and ``mean`` can differ in the last bits.
- The LayerNorm affine is the identity (the target's ``LayerNorm`` has a ones weight and a
  zeros bias, checked once by ``block_supported``): ``v * 1 + 0`` is ``v`` exactly (``v`` is
  never -0, because ``x - mean`` rounds an exact zero to +0).
- ``y = bf16_rn(fma(f32(scale) + 1, v, f32(shift)))``: Inductor (default options, no
  ``emulate_precision_casts``) elides the LayerNorm's ``.to(bf16)`` and computes the modulation
  in FP32 with one final rounding, and its kernel's default FP fusion contracts the mul + add;
  here that contraction is one explicit ``tl.fma`` and FP fusion is otherwise off. (Expected
  from Inductor's defaults; the sm_107 generated kernel was not read to confirm the FMA.)
- NVFP4 quantize of ``y`` with ``gs = input_scale`` (the quantize multiplier, read on the
  device), per 16 consecutive elements: ``amax = max |y|``, ``sf = e4m3_rn_satfinite(gs *
  (amax * rcp.approx.ftz(6)))``, ``out_scale = f32(sf) != 0 ? rcp.approx.ftz(f32(sf) *
  rcp.approx.ftz(gs)) : 0``, codes ``cvt.rn.satfinite.e2m1x2(y * out_scale)`` (even element in
  the low nibble). That is the fast-math formula of TRT-LLM's C++ NVFP4 quantize
  (``quantization.cuh``), except that the C++ kernel selects the output scale on
  ``amax != 0``; that only changes codes in groups whose block scale is 0, where every
  dequantized value is 0 either way. The unfused path's quantize is
  ``tunable_fp4_quantize``, whose autotuner picks among TRT-LLM's C++ quantizer and
  FlashInfer's: in the measured runs it picked FlashInfer's CuTe DSL quantizer
  (``Fp4QuantTactic.FLASHINFER_CUTE_DSL``, tactic 2) at every row count it tuned for D = 3072.
  On an SM107 GPU the op test found no block scale or code that differs between this quantize
  and that quantizer (16384 and 16464 shift-only rows, a calibrated and a power-of-two global
  scale; codes compared in blocks whose scale is not 0). ``_rcp_approx``, ``_cvt_e4m3``,
  ``_e2m1x2`` and ``_output_scale`` are the inline PTX of the FLUX.3 family's
  ``ops/norm/_adaln_nvfp4_triton.py`` (the sm_120 entry's kernel).
- Scales in the 128x4 layout ``[m // 128, k // 4, m % 32, (m % 128) // 32, k % 4]``; the grid
  covers ``ceil128(M)`` rows and the padding rows get zero scales.

Bandwidth: per call the kernel reads x, scale and shift once (3 x M x 6 KB) and writes the codes
and scales (M x 1.5 KB + 192 B per padded row); each program issues all nine chunk loads of its
row (18 KB) before the reduction. Scale and shift must be real rows or a broadcast row.

Off switch and fallbacks:

- ``TLLM_FLUX3_SM107_FUSED_ADALN=0`` (``ENV_VAR``, read when the blocks are prepared at load,
  ``block_supported``) keeps every block on the unfused, compiled LayerNorm + modulate +
  ``tunable_fp4_quantize``: the bitwise-V1 path. Unset or ``1``: the kernel runs where it
  applies.
- Per call, inputs the kernel does not take run ``_stock``.
- A failed compile or launch disables the kernel for the process (``_STATE["disabled"]``), and
  every later call of the op runs ``_stock``. ``_stock`` is eager (PyTorch's LayerNorm
  reduction), so it is neither the kernel's values nor the compiled block's (not bitwise V1);
  only blocks prepared after that keep the compiled unfused path.

Tests: ``tests/unittest/_torch/visual_gen/modeling_v2/models/flux3/flux3_klein_nvfp4__sm_107__tp1/
test_flux3_klein_sm107_adaln_nvfp4.py`` (the kernel and its fallback against one FP64 +
``nvfp4_reference`` reference, the quantize stage bitwise TRT-LLM's and compared with
FlashInfer's CuTe DSL quantizer, layouts, fallbacks).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn
from torch._inductor.runtime.triton_helpers import libdevice

from tensorrt_llm.logger import logger

from . import OP_NAMESPACE

#: The hidden size the kernel takes: three chunks of ``_CHUNK``.
HIDDEN = 3072
#: Elements per chunk: 8 warps x 32 threads x 4 bf16 (one 8-byte load per thread per tensor).
_CHUNK = 1024
#: Warps per program (one program per row).
_NUM_WARPS = 8
#: NVFP4 elements per E4M3 block scale.
_SF_VEC = 16

#: The user-facing off switch: ``0`` / ``off`` / ``false`` keeps every NVFP4 block on the
#: unfused, compiled steps (bitwise V1); unset, empty, ``1`` / ``on`` / ``true`` lets the
#: blocks take the kernel. Read when the blocks are prepared (at load), so set it before the
#: pipeline loads.
ENV_VAR = "TLLM_FLUX3_SM107_FUSED_ADALN"
_ENV_ON = ("", "1", "on", "true")
_ENV_OFF = ("0", "off", "false")

_STATE = {
    # The reason the Triton kernel is off for this process, or None. Set when it fails to
    # compile or launch (every later call then runs ``_stock``); blocks prepared while it is
    # set keep the unfused path (``block_supported``).
    "disabled": None,
    # Whether the one-time INFO line of the first Triton call was logged.
    "logged": False,
    # Whether the one-time INFO line of ``ENV_VAR`` switching the kernel off was logged.
    "env_off_logged": False,
}


def env_enabled() -> bool:
    """Whether ``ENV_VAR`` lets the blocks prepare the kernel (the default). Raises ValueError on
    a value that is neither on nor off."""
    value = os.environ.get(ENV_VAR, "").strip().lower()
    if value in _ENV_ON:
        return True
    if value in _ENV_OFF:
        return False
    raise ValueError(
        f"{ENV_VAR}={os.environ[ENV_VAR]!r}: expected 1/on/true (the default) or 0/off/false"
    )


def _pad128(rows):
    return (rows + 127) // 128 * 128


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _cvt_e4m3(x):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b16 fp8_pair;
            .reg .f32 zero;
            mov.f32 zero, 0f00000000;
            cvt.rn.satfinite.e4m3x2.f32 fp8_pair, zero, $1;
            cvt.u32.u16 $0, fp8_pair;
        }
        """,
        "=r,f",
        [x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _e2m1x2(lo, hi, out_scale):
    # One packed byte (lo nibble = lo) replicated in all four bytes of the u32; caller masks 0xFF.
    return tl.inline_asm_elementwise(
        """
        {
            .reg .f32 a, b;
            .reg .b8 byte0;
            mul.f32 a, $1, $3;
            mul.f32 b, $2, $3;
            cvt.rn.satfinite.e2m1x2.f32 byte0, b, a;
            mov.b32 $0, {byte0, byte0, byte0, byte0};
        }
        """,
        "=r,f,f,f",
        [lo, hi, out_scale],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _output_scale(sf_bits, gs):
    # FlashInfer's nvfp4_compute_output_scale: rcp(f32(e4m3) * rcp(gs)), 0 when the E4M3 scale
    # is 0 (TRT-LLM's C++ quantizer selects on amax == 0 instead, which differs only in groups
    # whose block scale is 0, where every dequantized value is 0).
    return tl.inline_asm_elementwise(
        """
        {
            .reg .pred p_zero;
            .reg .b16 fp8_pair;
            .reg .b32 h2_32;
            .reg .b16 h_lo, h_hi;
            .reg .f32 scale_f32, rcp_gs, product, result;
            cvt.u16.u32 fp8_pair, $1;
            cvt.rn.f16x2.e4m3x2 h2_32, fp8_pair;
            mov.b32 {h_lo, h_hi}, h2_32;
            cvt.f32.f16 scale_f32, h_lo;
            rcp.approx.ftz.f32 rcp_gs, $2;
            mul.f32 product, scale_f32, rcp_gs;
            rcp.approx.ftz.f32 result, product;
            setp.eq.f32 p_zero, scale_f32, 0f00000000;
            selp.f32 $0, 0f00000000, result, p_zero;
        }
        """,
        "=f,r,f",
        [sf_bits, gs],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _modulate_quantize_chunk(
    d,  # [CHUNK] f32: x - mean for this chunk
    sc,  # [CHUNK] bf16: scale
    sh,  # [CHUNK] bf16: shift
    rstd,
    gs,
    fp4_max_rcp,
    row64,
    row_ok,
    fp4_ptr,
    sf_ptr,
    C: tl.constexpr,
    CHUNK: tl.constexpr,
    D: tl.constexpr,
):
    GROUPS: tl.constexpr = CHUNK // 16
    SF_COLS: tl.constexpr = D // 16
    # ---- LayerNorm (identity affine) + adaLN modulate, one bf16 rounding ----
    v = d * rstd
    s1 = sc.to(tl.float32) + 1.0
    y = tl.fma(s1, v, sh.to(tl.float32))
    yq = y.to(tl.bfloat16).to(tl.float32)

    # ---- NVFP4 quantize of the bf16 rows: 16-element groups, pairs kept in one thread ----
    pairs = tl.reshape(yq, [GROUPS, 8, 2])
    lo, hi = tl.split(pairs)  # [GROUPS, 8] each
    amax = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), axis=1)  # [GROUPS]
    sf_bits = _cvt_e4m3(gs * (amax * fp4_max_rcp))
    out_scale = _output_scale(sf_bits, gs)
    os2 = tl.broadcast_to(out_scale[:, None], [GROUPS, 8])
    codes = (_e2m1x2(lo, hi, os2) & 0xFF).to(tl.uint8)
    byte_off = C * (CHUNK // 2) + tl.arange(0, GROUPS)[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(fp4_ptr + row64 * (D // 2) + byte_off, codes, mask=row_ok)

    # 128x4 swizzle (get_sf_out_offset_128x4): [m // 128, k // 4, m % 32, (m % 128) // 32, k % 4].
    k = C * GROUPS + tl.arange(0, GROUPS)
    sf_off = (
        (k % 4)
        + (k // 4) * 512
        + (row64 % 32) * 16
        + ((row64 % 128) // 32) * 4
        + (row64 // 128) * (128 * SF_COLS)
    )
    tl.store(sf_ptr + sf_off, sf_bits.to(tl.uint8))


@triton.jit
def _adaln_nvfp4_quant_sm107_kernel(
    x_ptr,  # [M, D] bf16, unit column stride
    scale_ptr,  # [M, D] bf16 rows (row stride 0 for a broadcast row)
    shift_ptr,  # [M, D] bf16 rows (row stride 0 for a broadcast row)
    gs_ptr,  # [1] f32: the NVFP4 quantize multiplier (qkv input_scale)
    fp4_ptr,  # [M, D // 2] uint8
    sf_ptr,  # [ceil128(M) * D // 16] uint8, 128x4 swizzled
    M,
    x_row_stride,
    scale_row_stride,
    shift_row_stride,
    EPS: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
):
    tl.static_assert(D == 3 * CHUNK)
    tl.static_assert(CHUNK % 16 == 0)
    # One program per row of the ceil128(M) scale rows; rows >= M load zeros (amax 0, scale 0)
    # and store no codes.
    row = tl.program_id(0)
    row64 = row.to(tl.int64)
    row_ok = row < M
    offs = tl.arange(0, CHUNK)
    xr = x_ptr + row64 * x_row_stride
    sr = scale_ptr + row64 * scale_row_stride
    hr = shift_ptr + row64 * shift_row_stride
    # Every load of the row is issued before the reduction (18 KB per program in flight); scale
    # and shift stay bf16 in registers until the pointwise pass.
    xa = tl.load(xr + offs, mask=row_ok, other=0.0, eviction_policy="evict_first")
    xb = tl.load(xr + (CHUNK + offs), mask=row_ok, other=0.0, eviction_policy="evict_first")
    xc = tl.load(xr + (2 * CHUNK + offs), mask=row_ok, other=0.0, eviction_policy="evict_first")
    sa = tl.load(sr + offs, mask=row_ok, other=0.0, eviction_policy="evict_first")
    sb = tl.load(sr + (CHUNK + offs), mask=row_ok, other=0.0, eviction_policy="evict_first")
    sc = tl.load(sr + (2 * CHUNK + offs), mask=row_ok, other=0.0, eviction_policy="evict_first")
    ha = tl.load(hr + offs, mask=row_ok, other=0.0, eviction_policy="evict_first")
    hb = tl.load(hr + (CHUNK + offs), mask=row_ok, other=0.0, eviction_policy="evict_first")
    hc = tl.load(hr + (2 * CHUNK + offs), mask=row_ok, other=0.0, eviction_policy="evict_first")

    # ---- FP32 LayerNorm statistics (two-pass over the register-resident row) ----
    fa = xa.to(tl.float32)
    fb = xb.to(tl.float32)
    fc = xc.to(tl.float32)
    mean = tl.sum(fa + fb + fc, axis=0) / D
    da = fa - mean
    db = fb - mean
    dc = fc - mean
    var = tl.sum(da * da + db * db + dc * dc, axis=0) / D
    rstd = libdevice.rsqrt(var + EPS)

    gs = tl.load(gs_ptr)
    fp4_max_rcp = _rcp_approx(tl.full([1], 6.0, tl.float32))
    _modulate_quantize_chunk(
        da, sa, ha, rstd, gs, fp4_max_rcp, row64, row_ok, fp4_ptr, sf_ptr, 0, CHUNK, D
    )
    _modulate_quantize_chunk(
        db, sb, hb, rstd, gs, fp4_max_rcp, row64, row_ok, fp4_ptr, sf_ptr, 1, CHUNK, D
    )
    _modulate_quantize_chunk(
        dc, sc, hc, rstd, gs, fp4_max_rcp, row64, row_ok, fp4_ptr, sf_ptr, 2, CHUNK, D
    )


def block_supported(hidden: int, norm: nn.Module) -> bool:
    """Whether a block's pre-attention LayerNorm can run in the kernel: hidden 3072 and an
    identity affine (the target's ``LayerNorm(has_weights=False, has_bias=False)``), the kernel
    not switched off by ``ENV_VAR`` and not disabled for the process. Load time only (reads the
    buffers on the host)."""
    if not env_enabled():
        if not _STATE["env_off_logged"]:
            _STATE["env_off_logged"] = True
            logger.info(
                f"FLUX.3 sm_107 target: {ENV_VAR}={os.environ[ENV_VAR]}: the NVFP4 blocks keep "
                "the unfused LayerNorm + modulate + tunable_fp4_quantize (bitwise V1)."
            )
        return False
    if _STATE["disabled"] is not None:
        return False
    weight = getattr(norm, "weight", None)
    bias = getattr(norm, "bias", None)
    if hidden != HIDDEN or not all(isinstance(t, torch.Tensor) for t in (weight, bias)):
        return False
    if weight.numel() != HIDDEN or bias.numel() != HIDDEN:
        return False
    return bool(torch.all(weight == 1).item()) and bool(torch.all(bias == 0).item())


def _broadcasts_to(t: torch.Tensor, x: torch.Tensor) -> bool:
    if t.dim() != x.dim() or t.shape[-1] != x.shape[-1]:
        return False
    return all(a == b or a == 1 for a, b in zip(t.shape[:-1], x.shape[:-1]))


def can_run(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> bool:
    """Trace-time check of the inputs: BF16 CUDA ``x`` [..., 3072] and BF16 scale / shift of the
    same shape (or [..., 1, 3072] broadcast rows) on the same device."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() >= 2 and x.shape[-1] == HIDDEN):
        return False
    for t in (scale, shift):
        if t.dtype != torch.bfloat16 or t.device != x.device or not _broadcasts_to(t, x):
            return False
    return True


def _kernel_ok(x, scale, shift, input_scale) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.shape[-1] == HIDDEN
        and scale.dtype == torch.bfloat16
        and shift.dtype == torch.bfloat16
        and scale.device == x.device
        and shift.device == x.device
        and _broadcasts_to(scale, x)
        and _broadcasts_to(shift, x)
        and input_scale.dtype == torch.float32
        and input_scale.numel() == 1
        and input_scale.device == x.device
    )


def _rows(t: torch.Tensor, x: torch.Tensor, m: int, d: int) -> torch.Tensor:
    """``t`` broadcast to ``x`` as [m, d] with a unit column stride (a view where possible)."""
    t2 = t.expand(x.shape).reshape(m, d)
    if t2.stride(1) != 1:
        t2 = t2.contiguous()
    return t2


def _stock(x, scale, shift, input_scale, eps):
    """The unfused path (eager), with the compiled block's numerics: FP32 LayerNorm (no affine),
    FP32 ``shift + (1 + scale) * norm`` with one BF16 rounding (no BF16 rounding of the
    LayerNorm output, as default Inductor fuses it), then TRT-LLM's tunable NVFP4 quantize (the
    target's ``_nvfp4_quantize`` call). Only reached on inputs the kernel does not take or if
    the kernel failed to compile / launch. Eager: PyTorch's LayerNorm reduction order, so not
    bitwise the compiled block (V1) either; the target is only routed with compiled blocks."""
    norm = F.layer_norm(x.float(), (x.shape[-1],), eps=eps)
    y = torch.addcmul(shift.float(), scale.float() + 1.0, norm).to(x.dtype)
    data, sf = torch.ops.trtllm.tunable_fp4_quantize(
        y.reshape(-1, y.shape[-1]).contiguous(), input_scale, _SF_VEC, False
    )
    return data, sf


@torch.library.custom_op(
    f"{OP_NAMESPACE}::adaln_nvfp4_quantize", mutates_args=(), device_types="cuda"
)
def adaln_nvfp4_quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    input_scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``tunable_fp4_quantize((1 + scale) * LayerNorm(x) + shift, input_scale)`` as (codes
    [M, D/2] uint8, swizzled scales [ceil128(M) * D/16] uint8), M = x.numel() / D. ``x`` BF16
    [..., 3072]; scale / shift BF16, broadcastable to ``x``; ``input_scale`` FP32 [1]."""
    if _STATE["disabled"] is not None or not _kernel_ok(x, scale, shift, input_scale):
        return _stock(x, scale, shift, input_scale, eps)
    d = x.shape[-1]
    m = x.numel() // d
    padded = _pad128(m)
    fp4 = torch.empty((m, d // 2), dtype=torch.uint8, device=x.device)
    # _kernel_ok admits D = 3072 only: D / 16 = 192 is a multiple of 4, so this is the fake's size.
    sf = torch.empty((padded * (d // _SF_VEC),), dtype=torch.uint8, device=x.device)
    if m == 0:
        return fp4, sf
    x2 = x.reshape(m, d)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    s2 = _rows(scale, x, m, d)
    h2 = _rows(shift, x, m, d)
    try:
        _adaln_nvfp4_quant_sm107_kernel[(padded,)](
            x2,
            s2,
            h2,
            input_scale,
            fp4,
            sf,
            m,
            x2.stride(0),
            s2.stride(0),
            h2.stride(0),
            EPS=float(eps),
            D=d,
            CHUNK=_CHUNK,
            num_warps=_NUM_WARPS,
            num_stages=1,
            enable_fp_fusion=False,
        )
    except Exception as exc:  # noqa: BLE001
        # A Triton compile, resource or launch-config error (synchronous) has no common
        # exception type. Nothing was written to the outputs that are returned; ``_stock``
        # runs from now on (eager, so not bitwise V1).
        _STATE["disabled"] = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "FLUX.3 sm_107 target: the Triton LayerNorm + adaLN modulate + NVFP4 quantize kernel "
            f"failed ({type(exc).__name__}: {exc}); eager LayerNorm + modulate + "
            "tunable_fp4_quantize run instead for every NVFP4 block (not bitwise V1; "
            f"{ENV_VAR}=0 at load keeps the compiled unfused steps)."
        )
        return _stock(x, scale, shift, input_scale, eps)
    if not _STATE["logged"]:
        _STATE["logged"] = True
        logger.info(
            "FLUX.3 sm_107 target: LayerNorm + adaLN modulate + NVFP4 quantize run as one Triton "
            f"kernel (_adaln_nvfp4_quant_sm107_kernel, first call M={m}, D={d}, {_NUM_WARPS} "
            f"warps, scale row stride {s2.stride(0)}, shift row stride {h2.stride(0)})."
        )
    return fp4, sf


@adaln_nvfp4_quantize.register_fake
def _adaln_nvfp4_quantize_fake(x, scale, shift, input_scale, eps):
    d = x.shape[-1]
    m = x.numel() // d
    sf_cols = (d // _SF_VEC + 3) // 4 * 4
    return (
        x.new_empty((m, d // 2), dtype=torch.uint8),
        x.new_empty((_pad128(m) * sf_cols,), dtype=torch.uint8),
    )

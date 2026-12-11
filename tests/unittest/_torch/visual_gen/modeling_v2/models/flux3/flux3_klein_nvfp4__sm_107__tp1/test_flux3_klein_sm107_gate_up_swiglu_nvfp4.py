# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the sm_107 target's fused gate_up GEMM + SwiGLU + NVFP4 quantize op
(``ops/gate_up_swiglu_nvfp4.py``, kernel ``ops/_gate_up_swiglu_nvfp4_kernel.py``).

* The epilogue's per-16-feature PTX (both reciprocal variants), run through Triton on every
  non-NaN BF16 gate value, is bitwise ``swiglu_nvfp4_quantize``.
* The fused kernel, and the custom op on its fused path, are bitwise the stock pair (the SM107
  CuTe DSL NVFP4 GEMM runner pinned to the fused kernel's tactic, then
  ``swiglu_nvfp4_quantize``) at the FLUX.3 2048 x 2048 shapes and at small M, for the E2M1
  codes and the block scales of rows < M.
* The fused kernel and the op's stock fallback are both within one band of the same
  reference (``catalog/quantization/nvfp4_reference.py``: an FP32 GEMM of the dequantized
  operands, the BF16 roundings of the stock pair, then the exact-division NVFP4 recipe). The
  activation and weight global scales are powers of two, so ``alpha`` scales exactly and the
  reference's one BF16 rounding of ``acc * alpha`` is the GEMM's ``bf16(bf16(acc) *
  bf16(alpha))``; both sides read the same quantized operands. Down's global scale (the
  quantize the band compares) is calibrated, not a power of two (see ``MAX_SF_FRAC``). The
  stock pair is also held to the band below the fused kernel's minimum M (``SMALL_M_SHAPES``).
* Output layouts: codes [M, I/2] uint8 contiguous, scales one uint8 buffer of
  ceil128(M) * ceil4(I/16) bytes (the fake's size); scale bytes of padding rows are not part
  of the contract (no output row reads them) and are not compared.
* Fallbacks: M below the 2 x 1 cluster's two M tiles, a disabled kernel and a failing kernel
  run the stock pair, bitwise ``_stock_pair``.
* ``torch.library.opcheck`` (schema and fake tensor) on the fused and the fallback path.

SM107 with CuTe DSL's Rubin kernels only (skipped on other GPUs).
"""

import math

import pytest
import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization import nvfp4_reference as nv
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
    OP_NAMESPACE,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
    gate_up_swiglu_nvfp4 as fused,
)

__extra_import_path__ = ["~/tests/unittest/_torch/visual_gen/modeling_v2"]
from _vg_nvfp4_operands import assert_nvfp4_band  # noqa: E402

try:
    import triton
    import triton.language as tl
except ImportError:  # the epilogue PTX test then fails with a message
    triton = None

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The FLUX.3-klein NVFP4 sm_107 Modeling V2 target runs on sm_107",
)

DEV = "cuda"
#: The tactic the fused kernel runs (``fused._MMA_TILER`` ...): the stock runner pinned to it.
TACTIC = ("base", (256, 256, 256), (256, 256, 128), (2, 1), False, False, "clc_dynamic", "m", 1)
#: (M, 2I, K): the single blocks (16384 image + 80 text tokens), the image blocks, then small
#: shapes (129 = the smallest M the 2 x 1 cluster takes, with a partial second M tile).
BITWISE_SHAPES = [(16464, 18432, 3072), (16384, 18432, 3072), (300, 512, 512), (129, 512, 512)]
BAND_SHAPES = [(2048, 18432, 3072), (300, 512, 512), (129, 512, 512)]
#: Below the 2 x 1 cluster's minimum M: the op runs the stock pair.
FALLBACK_SHAPE = (1, 512, 512)
#: The stock pair's band shapes below that minimum: 128 rows, and one row with a wide I (576
#: block scales, so the 2e-3 band admits one differing scale).
SMALL_M_SHAPES = [(128, 512, 512), (1, 18432, 3072)]
#: Block scales / codes allowed to differ from the reference (one step each): the GEMM's FP32
#: sum and the reference's differ in their last bits, so a BF16 h1 value, and then a scale or
#: code, moves when it sits at a rounding boundary. The SM120 catalog test's band.
#: The kernel and ``swiglu_nvfp4_quantize`` multiply by fast-math reciprocals where the
#: reference divides. With a power-of-two down global scale, BF16 values scale to short binary
#: fractions that land exactly on E2M1 / E4M3 midpoints, where the two can break the tie
#: differently (``rcp.approx`` rounding, not measured on SM107). The band test therefore uses a
#: calibrated down scale (``_down_scale(..., "calibrated")``), as a checkpoint's ``input_scale``
#: is; power-of-two scales stay only in the bitwise tests, where both sides run the same formula.
MAX_SF_FRAC = 2e-3
MAX_CODE_FRAC = 2e-3
#: A factor with a full FP32 mantissa: calibrated global scales built with it are not short
#: binary fractions, and it keeps amax * gs / 6 below 448 (the AdaLN op test's factor).
_CALIBRATION_FACTOR = 0.9137


def _op():
    return getattr(torch.ops, OP_NAMESPACE).gate_up_swiglu_nvfp4


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _pad128(rows: int) -> int:
    return (rows + 127) // 128 * 128


def _pad4(cols: int) -> int:
    return (cols + 3) // 4 * 4


def _require_rubin_dsl() -> None:
    from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE

    if not IS_CUTLASS_DSL_RUBIN_AVAILABLE:
        pytest.fail(
            "IS_CUTLASS_DSL_RUBIN_AVAILABLE is False: the target would always run the stock pair"
        )


def _pow2_global_scale(t: torch.Tensor) -> torch.Tensor:
    """The largest power of two ``gs`` with ``amax * gs / 6 <= 448`` (an exact multiplier)."""
    amax = float(t.float().abs().max().clamp_min(1e-12))
    return torch.tensor([2.0 ** math.floor(math.log2(448.0 * 6.0 / amax))], device=DEV)


def _operands(m: int, n: int, k: int, seed: int):
    """(data, scales) of a BF16 activation as the target quantizes it, gate_up's E2M1 weight
    [2I, K/2] and swizzled scales as the target stores them, and ``alpha``; power-of-two
    global scales. Every 97th activation row is zero (a SwiGLU block of zeros)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(m, k, generator=g, device=DEV).to(torch.bfloat16)
    if m > 4:
        x[::97] = 0
    w = (torch.randn(n, k, generator=g, device=DEV) * 0.05).to(torch.bfloat16)
    x_gs, w_gs = _pow2_global_scale(x), _pow2_global_scale(w)
    data, scales = torch.ops.trtllm.tunable_fp4_quantize(x, x_gs, 16, False)
    weight, weight_scale = torch.ops.trtllm.tunable_fp4_quantize(w, w_gs, 16, False)
    alpha = (1.0 / (x_gs * w_gs)).float().contiguous()
    return data, scales, _u8(weight), _u8(weight_scale).reshape(-1), alpha


def _pinned_gemm(data, scales, weight, weight_scale, alpha) -> torch.Tensor:
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import CuteDSLNVFP4RubinLinear

    runner = CuteDSLNVFP4RubinLinear(torch.bfloat16)
    inputs = [_u8(data), weight, _u8(scales).reshape(-1), weight_scale, alpha]
    return runner.forward(inputs, tactic=TACTIC)


def _down_scale(h1: torch.Tensor, kind: str = "pow2") -> torch.Tensor:
    """Down's FP32 [1] global scale for SwiGLU(h1): ``pow2`` (an exact multiplier; only where
    both sides run the same quantize formula) or ``calibrated`` (``448 * 6 / amax`` times
    ``_CALIBRATION_FACTOR``; no exact midpoint ties against the exact-division reference)."""
    inter = h1.shape[1] // 2
    gate, up = h1[:, :inter].float(), h1[:, inter:].float()
    h = torch.nn.functional.silu(gate) * up
    if kind == "pow2":
        return _pow2_global_scale(h)
    if kind != "calibrated":
        raise AssertionError(kind)
    amax = float(h.abs().max().clamp_min(1e-12))
    return torch.tensor([448.0 * 6.0 / amax * _CALIBRATION_FACTOR], device=DEV)


def _scale_rows(sf: torch.Tensor, rows: int, inter: int) -> torch.Tensor:
    """Linear [rows, I/16] block scales of a 128x4-swizzled buffer."""
    return nv.unswizzle_sf(_u8(sf).reshape(-1), rows, inter // nv.SF_VEC)


def _assert_layout(codes, sf, m: int, inter: int) -> None:
    assert codes.dtype == torch.uint8 and codes.shape == (m, inter // 2)
    assert codes.is_contiguous()
    assert sf.dtype == torch.uint8 and sf.dim() == 1 and sf.is_contiguous()
    assert sf.numel() == _pad128(m) * _pad4(inter // nv.SF_VEC)


class _Calls:
    """Counts the calls of a module function it replaces."""

    def __init__(self, fn):
        self.fn = fn
        self.count = 0

    def __call__(self, *args, **kwargs):
        self.count += 1
        return self.fn(*args, **kwargs)


@pytest.fixture
def fresh_state(monkeypatch):
    """The op as at process start (not disabled); restored afterwards."""
    monkeypatch.setitem(fused._STATE, "disabled", None)
    monkeypatch.setitem(fused._STATE, "logged", False)
    return monkeypatch


# -- the epilogue's PTX on every BF16 gate value ---------------------------------------------

if triton is not None:

    @triton.jit
    def _epilogue_math_kernel(
        h_ptr,  # [R, 2 * INTER] bf16: gate = h[:, :INTER], up = h[:, INTER:]
        gs_ptr,  # [1] fp32
        out_ptr,  # [R * INTER // 16, 3] int32: code word lo, code word hi, scale byte
        n_blocks,
        INTER: tl.constexpr,
        ASM: tl.constexpr,
        CONSTRAINTS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # One 16-feature block per element (one per thread at BLOCK = 32 * num_warps); every
        # lane runs the asm (its vote.sync needs the whole warp).
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = idx < n_blocks
        row = (idx // (INTER // 16)).to(tl.int64)
        kb = (idx % (INTER // 16)).to(tl.int64)
        gp = h_ptr + row * (2 * INTER) + kb * 16
        upp = gp + INTER
        g0 = tl.load(gp + 0, mask=ok, other=0.0).to(tl.float32)
        g1 = tl.load(gp + 1, mask=ok, other=0.0).to(tl.float32)
        g2 = tl.load(gp + 2, mask=ok, other=0.0).to(tl.float32)
        g3 = tl.load(gp + 3, mask=ok, other=0.0).to(tl.float32)
        g4 = tl.load(gp + 4, mask=ok, other=0.0).to(tl.float32)
        g5 = tl.load(gp + 5, mask=ok, other=0.0).to(tl.float32)
        g6 = tl.load(gp + 6, mask=ok, other=0.0).to(tl.float32)
        g7 = tl.load(gp + 7, mask=ok, other=0.0).to(tl.float32)
        g8 = tl.load(gp + 8, mask=ok, other=0.0).to(tl.float32)
        g9 = tl.load(gp + 9, mask=ok, other=0.0).to(tl.float32)
        g10 = tl.load(gp + 10, mask=ok, other=0.0).to(tl.float32)
        g11 = tl.load(gp + 11, mask=ok, other=0.0).to(tl.float32)
        g12 = tl.load(gp + 12, mask=ok, other=0.0).to(tl.float32)
        g13 = tl.load(gp + 13, mask=ok, other=0.0).to(tl.float32)
        g14 = tl.load(gp + 14, mask=ok, other=0.0).to(tl.float32)
        g15 = tl.load(gp + 15, mask=ok, other=0.0).to(tl.float32)
        u0 = tl.load(upp + 0, mask=ok, other=0.0).to(tl.float32)
        u1 = tl.load(upp + 1, mask=ok, other=0.0).to(tl.float32)
        u2 = tl.load(upp + 2, mask=ok, other=0.0).to(tl.float32)
        u3 = tl.load(upp + 3, mask=ok, other=0.0).to(tl.float32)
        u4 = tl.load(upp + 4, mask=ok, other=0.0).to(tl.float32)
        u5 = tl.load(upp + 5, mask=ok, other=0.0).to(tl.float32)
        u6 = tl.load(upp + 6, mask=ok, other=0.0).to(tl.float32)
        u7 = tl.load(upp + 7, mask=ok, other=0.0).to(tl.float32)
        u8 = tl.load(upp + 8, mask=ok, other=0.0).to(tl.float32)
        u9 = tl.load(upp + 9, mask=ok, other=0.0).to(tl.float32)
        u10 = tl.load(upp + 10, mask=ok, other=0.0).to(tl.float32)
        u11 = tl.load(upp + 11, mask=ok, other=0.0).to(tl.float32)
        u12 = tl.load(upp + 12, mask=ok, other=0.0).to(tl.float32)
        u13 = tl.load(upp + 13, mask=ok, other=0.0).to(tl.float32)
        u14 = tl.load(upp + 14, mask=ok, other=0.0).to(tl.float32)
        u15 = tl.load(upp + 15, mask=ok, other=0.0).to(tl.float32)
        gs = tl.load(gs_ptr + idx * 0)
        # fmt: off
        lo, hi, sf = tl.inline_asm_elementwise(
            ASM,
            CONSTRAINTS,
            [
                g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15,
                u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15,
                gs,
            ],
            dtype=(tl.int32, tl.int32, tl.int32),
            is_pure=False,
            pack=1,
        )
        # fmt: on
        out = out_ptr + idx.to(tl.int64) * 3
        tl.store(out, lo, mask=ok)
        tl.store(out + 1, hi, mask=ok)
        tl.store(out + 2, sf, mask=ok)


def _run_block_ptx(asm: str, constraints: str, h: torch.Tensor, gs: torch.Tensor, inter: int):
    """(codes [R, I/2] uint8, linear scales [R, I/16] uint8) of the block PTX."""
    rows = h.shape[0]
    n_blocks = rows * (inter // 16)
    out = torch.empty((n_blocks, 3), dtype=torch.int32, device=h.device)
    _epilogue_math_kernel[(triton.cdiv(n_blocks, 128),)](
        h, gs, out, n_blocks, INTER=inter, ASM=asm, CONSTRAINTS=constraints, BLOCK=128, num_warps=4
    )
    codes = out[:, :2].contiguous().view(torch.uint8).reshape(rows, inter // 2)
    sf = (out[:, 2] & 0xFF).to(torch.uint8).reshape(rows, inter // 16)
    return codes, sf


def _every_bf16_gate(inter: int, seed: int) -> torch.Tensor:
    """[512, 2 * inter] bf16: the gates are every non-NaN BF16 value (+-0, subnormals, +-inf),
    as 64-row sets: the fast-reciprocal range g >= -87 sorted, then shuffled, then all non-NaN
    values sorted, then shuffled, twice. The ups: rows 0-255 randn, rows 256-511 a mix of
    specials (+-0, +-1, subnormals, +-3e30) and randn * 100."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    every = torch.arange(-32768, 32768, dtype=torch.int32, device=DEV).to(torch.int16)
    every = every.view(torch.bfloat16)
    g_all = every[~torch.isnan(every)]
    g_fast = g_all[g_all.float() >= -87.0]  # 1 + expf(-g) < 2**126
    per = 64 * inter

    def fill(values, shuffle):
        if shuffle:
            values = values[torch.randperm(values.numel(), generator=g, device=DEV)]
        reps = (per + values.numel() - 1) // values.numel()
        return values.repeat(reps)[:per].reshape(64, inter)

    gates = torch.cat(
        [fill(g_fast, False), fill(g_fast, True), fill(g_all, False), fill(g_all, True)]
    )
    gates = torch.cat([gates, gates])
    up1 = torch.randn(256, inter, device=DEV, generator=g).to(torch.bfloat16)
    specials = torch.tensor(
        [0.0, -0.0, 1.0, -1.0, 1e-40, -1e-40, 3.0e30, -3.0e30, 0.5, 100.0], device=DEV
    ).to(torch.bfloat16)
    pick = torch.randint(0, specials.numel(), (256, inter), device=DEV, generator=g)
    wide = (torch.randn(256, inter, device=DEV, generator=g) * 100.0).to(torch.bfloat16)
    use_special = torch.rand(256, inter, device=DEV, generator=g) < 0.5
    up2 = torch.where(use_special, specials[pick], wide)
    return torch.cat([gates, torch.cat([up1, up2])], dim=1).contiguous()


@pytest.mark.parametrize("fast_rcp", [True, False], ids=["fast_rcp", "rcp_rn"])
@pytest.mark.parametrize("gs_value", [1.0, 0.0123, 2688.0])
def test_epilogue_ptx_is_bitwise_swiglu_nvfp4_quantize(fast_rcp, gs_value) -> None:
    """Both reciprocal variants (``_FAST_RCP`` picks the compiled one) on every BF16 gate."""
    if triton is None:
        pytest.fail("triton is not importable")
    _require_rubin_dsl()
    from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
        _gate_up_swiglu_nvfp4_kernel as kernel,
    )

    inter = 1024
    h = _every_bf16_gate(inter, seed=2026)
    rows = h.shape[0]
    gs = torch.full((1,), gs_value, device=DEV, dtype=torch.float32)
    ref_codes, ref_sf = torch.ops.trtllm.swiglu_nvfp4_quantize(h, gs)
    asm = kernel.swiglu_nvfp4_block_ptx(fast_rcp)
    codes, sf = _run_block_ptx(asm, kernel.SWIGLU_NVFP4_BLOCK_CONSTRAINTS, h, gs, inter)
    assert torch.equal(codes, _u8(ref_codes)), "E2M1 codes differ from swiglu_nvfp4_quantize"
    assert torch.equal(sf, _scale_rows(ref_sf, rows, inter)), "block scales differ"


# -- the fused kernel and the op against the pinned stock pair -------------------------------


@pytest.mark.parametrize("m,n,k", BITWISE_SHAPES, ids=lambda v: str(v))
def test_fused_is_bitwise_the_pinned_pair(m, n, k, fresh_state) -> None:
    _require_rubin_dsl()
    inter = n // 2
    data, scales, weight, weight_scale, alpha = _operands(m, n, k, seed=1234 + m + n)
    assert fused.block_supported(weight, weight_scale)
    h1 = _pinned_gemm(data, scales, weight, weight_scale, alpha)
    gs = _down_scale(h1)
    ref_codes, ref_sf = torch.ops.trtllm.swiglu_nvfp4_quantize(h1, gs)
    paired_weight, paired_weight_scale = fused.pair_gate_up_rows(weight, weight_scale)

    codes, sf = fused.run_fused(
        _u8(data), _u8(scales), paired_weight, paired_weight_scale, alpha, gs
    )
    _assert_layout(codes, sf, m, inter)
    assert torch.equal(codes, _u8(ref_codes)), "fused E2M1 codes differ from the pinned pair"
    expected_rows = _scale_rows(ref_sf, m, inter)
    assert torch.equal(_scale_rows(sf, m, inter), expected_rows), "fused block scales differ"
    # Scale bytes of padding rows (M <= r < ceil128(M)) are not compared: no output row reads
    # them, the stock pair leaves them unwritten, and the fused kernel's depend on the
    # activation's own padding scale bytes.

    stock = _Calls(fused._stock_pair)
    fresh_state.setattr(fused, "_stock_pair", stock)
    op_codes, op_sf = _op()(
        data, scales, paired_weight, paired_weight_scale, weight, weight_scale, alpha, gs
    )
    assert stock.count == 0 and fused._STATE["disabled"] is None, "the op took the stock pair"
    _assert_layout(op_codes, op_sf, m, inter)
    assert torch.equal(op_codes, codes) and torch.equal(op_sf, sf)


# -- the fused kernel and the stock pair against one reference -------------------------------


def _reference_h1(data, scales, weight, weight_scale, alpha) -> torch.Tensor:
    """BF16 h1 [M, 2I] of the reference GEMM: FP32 GEMM of the dequantized operands, then
    ``acc * alpha`` (exact power-of-two alpha) rounded to BF16."""
    a = nv.dequantize_swizzled(_u8(data), _u8(scales).reshape(-1))
    w = nv.dequantize_swizzled(weight, weight_scale)
    with true_fp32_matmul():
        acc = a @ w.t()
    del a, w
    return (acc * alpha.reshape(())).to(torch.bfloat16)


def _reference(data, scales, weight, weight_scale, alpha, gs, m: int):
    """(codes [M, I/2], swizzled scales with zero padding) of the stock pair's arithmetic."""
    return _reference_from_h1(_reference_h1(data, scales, weight, weight_scale, alpha), gs, m)


def _reference_from_h1(h1: torch.Tensor, gs, m: int):
    """The stock pair's arithmetic after the GEMM: BF16 ``h = (g * sigmoid(g)) * u`` of the
    reference h1, then the exact-division NVFP4 recipe with ``gs``."""
    inter = h1.shape[1] // 2
    gate, up = h1[:, :inter].float(), h1[:, inter:].float()
    h = ((gate * torch.sigmoid(gate)) * up).to(torch.bfloat16).float()
    codes, sf = nv.quantize(h, float(gs.item()))
    assert codes.shape == (m, inter // 2)
    return codes, nv.swizzle_sf(sf)


@pytest.mark.parametrize("m,n,k", BAND_SHAPES, ids=lambda v: str(v))
def test_fused_and_stock_pair_are_in_the_reference_band(m, n, k, fresh_state) -> None:
    _require_rubin_dsl()
    inter = n // 2
    data, scales, weight, weight_scale, alpha = _operands(m, n, k, seed=77 + m)
    gs = _down_scale(_pinned_gemm(data, scales, weight, weight_scale, alpha), "calibrated")
    ref = _reference(data, scales, weight, weight_scale, alpha, gs, m)
    paired_weight, paired_weight_scale = fused.pair_gate_up_rows(weight, weight_scale)

    codes, sf = fused.run_fused(
        _u8(data), _u8(scales), paired_weight, paired_weight_scale, alpha, gs
    )
    # Both outputs' padding scale rows are not part of the contract (see the bitwise test):
    # compare rows < M only, re-swizzled with zero padding as the reference is.
    _assert_layout(codes, sf, m, inter)
    sf = nv.swizzle_sf(_scale_rows(sf, m, inter))
    assert_nvfp4_band((codes, sf), ref, m, inter, MAX_SF_FRAC, MAX_CODE_FRAC)

    stock_codes, stock_sf = fused._stock_pair(data, scales, weight, weight_scale, alpha, gs)
    _assert_layout(stock_codes, _u8(stock_sf).reshape(-1), m, inter)
    stock_sf = nv.swizzle_sf(_scale_rows(stock_sf, m, inter))
    assert_nvfp4_band((stock_codes, stock_sf), ref, m, inter, MAX_SF_FRAC, MAX_CODE_FRAC)


@pytest.mark.parametrize("m,n,k", SMALL_M_SHAPES, ids=lambda v: str(v))
def test_small_m_stock_pair_is_in_the_reference_band(m, n, k, fresh_state) -> None:
    """Below the fused kernel's minimum M the op runs the stock pair: the same reference band."""
    inter = n // 2
    data, scales, weight, weight_scale, alpha = _operands(m, n, k, seed=91 + m)
    h1 = _reference_h1(data, scales, weight, weight_scale, alpha)
    gs = _down_scale(h1, "calibrated")
    ref = _reference_from_h1(h1, gs, m)
    del h1
    paired_weight, paired_weight_scale = fused.pair_gate_up_rows(weight, weight_scale)
    reason = fused._unsupported(data, scales, paired_weight, paired_weight_scale, alpha, gs)
    assert reason is not None and "cluster" in reason
    run = _Calls(fused.run_fused)
    fresh_state.setattr(fused, "run_fused", run)
    codes, sf = _op()(
        data, scales, paired_weight, paired_weight_scale, weight, weight_scale, alpha, gs
    )
    assert run.count == 0 and fused._STATE["disabled"] is None, "the op took the fused kernel"
    _assert_layout(codes, sf, m, inter)
    sf = nv.swizzle_sf(_scale_rows(sf, m, inter))
    assert_nvfp4_band((codes, sf), ref, m, inter, MAX_SF_FRAC, MAX_CODE_FRAC)


def test_pinned_tactic_is_the_fused_kernels() -> None:
    """``TACTIC`` (the stock runner pinned in the bitwise tests) names the fused kernel's
    constants, so the bitwise comparison stays against the tactic the kernel runs. Fields [4:]
    (no swap_ab, no prefetch, CLC dynamic, raster m, split_k 1) are literals of the op's
    ``_compiled_kernel``; the CPU test ``test_gpu_tests_pin_the_fused_kernels_tactic`` checks
    them and this tuple pre-merge."""
    assert TACTIC[0] == "base"
    assert TACTIC[1] == fused._MMA_TILER
    assert TACTIC[2] == fused._MMA_INST_SHAPE
    assert TACTIC[3] == fused._CLUSTER_SHAPE_MN


# -- fallbacks -------------------------------------------------------------------------------


def _fallback_case(m: int, n: int, k: int, seed: int):
    data, scales, weight, weight_scale, alpha = _operands(m, n, k, seed)
    paired_weight, paired_weight_scale = fused.pair_gate_up_rows(weight, weight_scale)
    gs = torch.full((1,), 32.0, device=DEV, dtype=torch.float32)
    args = (data, scales, paired_weight, paired_weight_scale, weight, weight_scale, alpha, gs)
    expected = fused._stock_pair(data, scales, weight, weight_scale, alpha, gs)
    return args, expected


def _assert_stock_result(out, expected, m: int, inter: int) -> None:
    codes, sf = out
    _assert_layout(codes, sf, m, inter)
    assert torch.equal(codes, _u8(expected[0]))
    assert torch.equal(_scale_rows(sf, m, inter), _scale_rows(expected[1], m, inter))


def test_small_m_runs_the_stock_pair(fresh_state) -> None:
    m, n, k = FALLBACK_SHAPE
    args, expected = _fallback_case(m, n, k, seed=4321)
    reason = fused._unsupported(*args[:4], args[6], args[7])
    assert reason is not None and "cluster" in reason
    run = _Calls(fused.run_fused)
    fresh_state.setattr(fused, "run_fused", run)
    out = _op()(*args)
    assert run.count == 0 and fused._STATE["disabled"] is None
    _assert_stock_result(out, expected, m, n // 2)


def test_disabled_kernel_runs_the_stock_pair(fresh_state) -> None:
    m, n, k = 300, 512, 512
    args, expected = _fallback_case(m, n, k, seed=11)
    fresh_state.setitem(fused._STATE, "disabled", "disabled by the test")
    run = _Calls(fused.run_fused)
    fresh_state.setattr(fused, "run_fused", run)
    out = _op()(*args)
    assert run.count == 0
    _assert_stock_result(out, expected, m, n // 2)


def test_failing_kernel_disables_itself_and_runs_the_stock_pair(fresh_state) -> None:
    m, n, k = 300, 512, 512
    args, expected = _fallback_case(m, n, k, seed=12)

    def broken(*_args):
        raise RuntimeError("compile failed (test)")

    fresh_state.setattr(fused, "run_fused", broken)
    out = _op()(*args)
    assert "compile failed (test)" in fused._STATE["disabled"]
    _assert_stock_result(out, expected, m, n // 2)


@pytest.mark.parametrize("m", [256, 1], ids=["fused", "stock"])
def test_opcheck(m, fresh_state) -> None:
    if m >= 129:
        _require_rubin_dsl()
    args, _ = _fallback_case(m, 512, 512, seed=7)
    torch.library.opcheck(_op().default, args, test_utils=("test_schema", "test_faketensor"))

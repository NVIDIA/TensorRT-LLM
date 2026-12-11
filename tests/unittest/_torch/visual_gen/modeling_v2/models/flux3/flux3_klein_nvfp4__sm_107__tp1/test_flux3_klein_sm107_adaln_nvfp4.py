# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests of the sm_107 target's LayerNorm + adaLN modulate + NVFP4 quantize op
(``ops/adaln_nvfp4.py``: a Triton kernel, and ``_stock`` as its fallback).

The op is not bitwise the unfused block head: its LayerNorm statistics are two FP32 passes where
the compiled block uses Inductor's looped Welford reduction. Its numerics are therefore checked
against one independent reference in a band (derived at ``MAX_SF_FRAC``), and only the part
with no reduction, the quantize, is checked bitwise.

* Reference (``_reference``): FP64 LayerNorm statistics and modulation ``(1 + scale) * v +
  shift``, rounded to BF16 once (through FP32, which differs from one rounding only where the
  FP32 value is exactly a BF16 midpoint), then ``catalog/quantization/nvfp4_reference.py``'s
  exact-division NVFP4 quantize; scales swizzled over ceil128(M) rows, padding zero.
* The Triton kernel and the fallback are both within one band of that reference at the FLUX.3
  row counts (2048 x 2048: 16464 single-block and 16384 image-block rows; 1024 x 1024: 4176
  and 4096; hidden 3072) and at small M, for the modulation layout the blocks pass, per-token
  [1, S, D] rows (each stream's row repeated, then the joint concatenation), and for [1, 1, D]
  rows, random per-row values and an expanded stride-0 view; rows include constant rows and
  rows whose variance is near the LayerNorm epsilon. The band tests use a calibrated (not
  power-of-two) global scale, as the checkpoint's is (see ``_global_scale``).
* The compiled unfused block head (``(1 + scale) * LayerNorm(x) + shift`` under
  ``torch.compile``, then TRT-LLM's C++ quantize: what the target runs without the op, with
  the quantizer an untuned process picks) is in the same reference band, and the kernel is
  within a tighter band of it (``CROSS_FRAC``).
* Quantize stage bitwise: with ``scale = -1`` the modulated value is ``fma(0, v, shift)``,
  which is ``shift`` exactly whatever the statistics, so the kernel's block scales are TRT-LLM's
  ``fp4_quantize`` of the shift rows bit for bit, and so are its codes in every block whose
  scale is not 0 (the C++ kernel selects its output scale on ``amax != 0``, the kernel on
  ``scale != 0``; a zero-scale block dequantizes to 0 either way), with a calibrated and a
  power-of-two global scale (exact ties: the same formula breaks them the same way). The
  fallback is checked the same way.
* FlashInfer's CuTe DSL quantizer (``Fp4QuantTactic.FLASHINFER_CUTE_DSL``), which the tuned
  unfused path picked at every row count in the measured runs: compared with the kernel on the
  quantize stage and on the compiled head, in the band; the fractions of block scales and
  codes that differ are reported (``record_property`` and an ``ADALN_COMPARE`` stdout line).
* Output layouts (codes [M, 1536] uint8 contiguous, scales one uint8 buffer of ceil128(M) * 192
  bytes, the fake's sizes), zero scales in the kernel's padding rows, rows independent of each
  other, the output deterministic. Every test of the kernel's values also checks that the
  kernel launched and the fallback did not run.
* Fallbacks, bitwise ``_stock`` and without a kernel launch: hidden 2048, FP16 ``x``, FP32
  ``scale``, a disabled kernel; a failing kernel disables itself and runs ``_stock``; M = 0.
* ``can_run`` takes every production layout and declines the inputs the kernel does not take.
* ``torch.compile(fullgraph=True)`` traces the op and stays bitwise the eager op;
  ``torch.library.opcheck`` (schema and fake tensor) on the kernel and the fallback path.

The bands were set without a GPU run (see their comments); tune them from the first run's
numbers. SM107 only (skipped on other GPUs).
"""

import math

import pytest
import torch

from tensorrt_llm._torch.modules.layer_norm import LayerNorm
from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.quantization import nvfp4_reference as nv
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
    OP_NAMESPACE,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.flux3.flux3_klein_nvfp4__sm_107__tp1.ops import (  # noqa: E501
    adaln_nvfp4 as ad,
)

__extra_import_path__ = ["~/tests/unittest/_torch/visual_gen/modeling_v2"]
from _vg_nvfp4_operands import assert_nvfp4_band, nvfp4  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="The FLUX.3-klein NVFP4 sm_107 Modeling V2 target runs on sm_107",
)

DEV = "cuda"
D = 3072
SF_COLS = D // nv.SF_VEC
#: The blocks' LayerNorm epsilon (FLUX.3 pre_norm).
EPS = 1e-6
#: Rows per stream of each test row count: the single blocks (image + 80 text tokens) and the
#: image blocks at 2048 x 2048 and 1024 x 1024; small counts (partial 128-row tiles) as one
#: stream.
STREAMS = {16464: (16384, 80), 16384: (16384,), 4176: (4096, 80), 4096: (4096,)}
#: Rows of the reference band test: the FLUX.3 row counts, then partial 128-row tiles.
BAND_ROWS = [16464, 16384, 4176, 4096, 300, 129]
#: Modulation layouts: ``per_token`` [1, S, D] (each stream's row repeated, then concatenated:
#: what the blocks pass), ``row`` [1, 1, D], ``random`` [1, S, D] values, ``expanded`` a
#: stride-0 [1, S, D] view of one row.
LAYOUTS = ("per_token", "row", "random", "expanded")
#: Kernel or fallback vs the FP64 + exact-division reference. Both differences sit at rounding
#: boundaries only:
#: 1. LayerNorm statistics. The kernel sums the 3072 FP32 terms of a row as a tree (two
#:    passes), the fallback in PyTorch's order, the reference in FP64. Mean and rstd agree to a
#:    few FP32 ulps (about 12 roundings per tree sum, rsqrt.approx within 2 ulps), so the FP32
#:    modulated value is within about 1e-6 of the exact one, relatively [estimate]. Its BF16
#:    rounding (ulp 2^-8 relative) then differs on at most about 2e-6 / 2^-8 = 5e-4 of the
#:    elements, by one ulp. A one-ulp move changes the element's E2M1 code only next to a code
#:    midpoint (it moves the scaled value by at most 6 * 2^-8 = 0.023; midpoints are at least
#:    0.5 apart: at most about 5% of those elements), and the block's E4M3 scale only where the
#:    element is the block maximum next to an E4M3 midpoint.
#: 2. Quantize formula. The kernel and TRT-LLM's quantizers multiply by fast-math reciprocals
#:    (``rcp.approx``) where the reference divides; they can round the other way only where the
#:    scaled value is within a few FP32 ulps of an E2M1 or E4M3 midpoint. With BF16 values and
#:    a power-of-two global scale those values are short binary fractions and land EXACTLY on
#:    midpoints often (about 6% of the block maxima on an E4M3 midpoint [estimate, FP32
#:    emulation]); the outcome there depends on whether ``rcp.approx`` returns the correctly
#:    rounded reciprocal of 6 and of each E4M3 mantissa, which was not measured on SM107. The
#:    band tests therefore use a calibrated global scale (``_global_scale``: 448 * 6 / amax
#:    times a factor with a full FP32 mantissa, as a checkpoint's ``input_scale`` is), with
#:    which a scaled value is within a few ulps of a midpoint only by chance (about 1e-6 of the
#:    values [estimate]). Power-of-two scales are used only against the same fast-math formula
#:    (the bitwise quantize-stage test), where ties break the same way. The sm_120 catalog
#:    gate_up_swiglu_nvfp4 test and the FLUX.3 family's adaln_nvfp4 test hold the same recipe
#:    to 2e-3 with non-power-of-two scales too.
#: Each differing scale or code must be one step from the reference's (``assert_nvfp4_band``).
MAX_SF_FRAC = 2e-3
MAX_CODE_FRAC = 2e-3
#: Kernel vs the compiled unfused head: the same quantize formula, so only source 1 is left
#: (at most about 5e-4 of the BF16 values [estimate], of which a small part moves a code or a
#: scale).
CROSS_FRAC = 1e-3
#: A factor with a full FP32 mantissa: calibrated global scales built with it are not short
#: binary fractions (see MAX_SF_FRAC), and it keeps amax * gs / 6 below 448.
_CALIBRATION_FACTOR = 0.9137


def _op():
    return getattr(torch.ops, OP_NAMESPACE).adaln_nvfp4_quantize


def _gen(seed: int) -> torch.Generator:
    return torch.Generator(device=DEV).manual_seed(seed)


def _pad128(rows: int) -> int:
    return (rows + 127) // 128 * 128


class _Calls:
    """Counts the calls of a module function it replaces."""

    def __init__(self, fn):
        self.fn = fn
        self.count = 0

    def __call__(self, *args, **kwargs):
        self.count += 1
        return self.fn(*args, **kwargs)


class _KernelSpy:
    """Counts the launches of the Triton kernel it replaces (``kernel[grid](...)``)."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.launches = 0

    def __getitem__(self, grid):
        self.launches += 1
        return self.kernel[grid]


@pytest.fixture
def fresh_state(monkeypatch):
    """The op as at process start (not disabled); restored afterwards."""
    monkeypatch.setitem(ad._STATE, "disabled", None)
    monkeypatch.setitem(ad._STATE, "logged", False)
    return monkeypatch


def _watch(fresh_state):
    """(kernel launch counter, fallback call counter) on the op (``fresh_state`` restores both)."""
    spy = _KernelSpy(ad._adaln_nvfp4_quant_sm107_kernel)
    stock = _Calls(ad._stock)
    fresh_state.setattr(ad, "_adaln_nvfp4_quant_sm107_kernel", spy)
    fresh_state.setattr(ad, "_stock", stock)
    return spy, stock


def _assert_kernel_ran(spy: "_KernelSpy", stock: "_Calls", launches: int) -> None:
    assert spy.launches == launches, f"{spy.launches} kernel launches, expected {launches}"
    assert stock.count == 0, "the op took its fallback"
    assert ad._STATE["disabled"] is None, ad._STATE


def _hidden_states(m: int, seed: int, hidden: int = D) -> torch.Tensor:
    """BF16 [1, m, hidden] rows with per-row offsets and spreads, a few outlier channels, some
    constant rows (variance 0) and some rows whose variance is near the LayerNorm epsilon
    (about 1e-6 and 1e-4, zero mean: rstd depends on eps there, so a wrong eps moves most of
    their codes)."""
    g = _gen(seed)
    spread = torch.exp(torch.randn(1, m, 1, generator=g, device=DEV)) * 2.0
    offset = torch.randn(1, m, 1, generator=g, device=DEV) * 2.0
    x = torch.randn(1, m, hidden, generator=g, device=DEV) * spread + offset
    x[..., ::97] *= 20.0
    if m > 3:
        x[:, 3::211] = x[:, 3::211, :1]
    for first, step, sigma in ((5, 223, 1e-3), (7, 227, 1e-2)):
        if m > first:
            rows = x[:, first::step].shape[1]
            x[:, first::step] = sigma * torch.randn(1, rows, hidden, generator=g, device=DEV)
    return x.to(torch.bfloat16)


def _streams(m: int) -> tuple:
    return STREAMS.get(m, (m,))


def _modulation(m: int, layout: str, seed: int):
    """(scale, shift) BF16, broadcastable to [1, m, D], in ``layout``."""
    g = _gen(seed)

    def rows(n: int) -> torch.Tensor:
        return (0.3 * torch.randn(1, n, D, generator=g, device=DEV)).to(torch.bfloat16)

    out = []
    for _ in range(2):
        if layout == "row":
            out.append(rows(1))
        elif layout == "expanded":
            out.append(rows(1).expand(1, m, D))
        elif layout == "random":
            out.append(rows(m))
        elif layout == "per_token":
            table = rows(len(_streams(m)))
            parts = [table[:, i : i + 1].expand(1, n, D) for i, n in enumerate(_streams(m))]
            out.append(torch.cat(parts, dim=1))
        else:
            raise AssertionError(layout)
    return tuple(out)


def _modulated_reference(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor):
    """FP64 LayerNorm (no affine) and modulate of ``x`` [1, M, D], rounded to BF16 once:
    [M, D] float32 holding BF16 values."""
    m = x.numel() // D
    xd = x.reshape(m, D).double()
    mean = xd.mean(-1, keepdim=True)
    centered = xd - mean
    var = centered.square().mean(-1, keepdim=True)
    v = centered / torch.sqrt(var + EPS)
    del xd, centered
    sc = scale.expand(x.shape).reshape(m, D).double()
    sh = shift.expand(x.shape).reshape(m, D).double()
    y = torch.addcmul(sh, 1.0 + sc, v)
    del sc, sh, v
    return y.float().to(torch.bfloat16).float()


def _global_scale(y: torch.Tensor, kind: str) -> torch.Tensor:
    """FP32 [1] quantize multiplier with ``amax * gs / 6 <= 448``. ``calibrated``: the
    checkpoint recipe's ``448 * 6 / amax`` times ``_CALIBRATION_FACTOR`` (a full FP32 mantissa,
    as a checkpoint's scale, calibrated on other data, has; no exact midpoint ties). ``pow2``:
    a power of two (exact products, so exact ties; only against the same fast-math formula)."""
    amax = float(y.abs().max().clamp_min(1e-12))
    if kind == "pow2":
        value = 2.0 ** math.floor(math.log2(448.0 * 6.0 / amax))
    elif kind == "calibrated":
        value = 448.0 * 6.0 / amax * _CALIBRATION_FACTOR
    else:
        raise AssertionError(kind)
    return torch.tensor([value], dtype=torch.float32, device=DEV)


def _reference(y: torch.Tensor, gs: torch.Tensor):
    """(codes [M, D/2], swizzled scales, padding zero) of the exact-division NVFP4 recipe."""
    codes, sf = nv.quantize(y, float(gs.item()))
    return codes, nv.swizzle_sf(sf)


def _case(m: int, layout: str, seed: int, gs_kind: str = "calibrated"):
    x = _hidden_states(m, seed)
    scale, shift = _modulation(m, layout, seed + 1)
    y = _modulated_reference(x, scale, shift)
    gs = _global_scale(y, gs_kind)
    return x, scale, shift, gs, _reference(y, gs)


def _assert_layout(codes: torch.Tensor, sf: torch.Tensor, m: int) -> None:
    assert codes.dtype == torch.uint8 and codes.shape == (m, D // 2) and codes.is_contiguous()
    assert sf.dtype == torch.uint8 and sf.dim() == 1 and sf.is_contiguous()
    assert sf.numel() == _pad128(m) * SF_COLS


def _real_rows(sf: torch.Tensor, m: int) -> torch.Tensor:
    """A swizzled scale buffer with its padding rows zeroed (re-swizzled real rows), for outputs
    whose padding rows are not part of the contract (TRT-LLM's quantizers)."""
    return nv.swizzle_sf(nv.unswizzle_sf(sf.view(torch.uint8).reshape(-1), m, SF_COLS))


def _padding_is_zero(sf: torch.Tensor, m: int) -> bool:
    index = nv.swizzled_sf_index(m, SF_COLS, sf.device).reshape(-1)
    pad = torch.ones(sf.numel(), dtype=torch.bool, device=sf.device)
    pad[index] = False
    return not bool(sf[pad].any())


def _u8(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


def _differing(out, other, m: int) -> tuple:
    """(fraction of the real block scales that differ, fraction of the codes that differ in the
    blocks whose scales agree and are not 0) between two (codes, swizzled scales) pairs."""
    lin = nv.unswizzle_sf(_u8(out[1]).reshape(-1), m, SF_COLS)
    other_lin = nv.unswizzle_sf(_u8(other[1]).reshape(-1), m, SF_COLS)
    sf_diff = lin != other_lin
    same = (~sf_diff & (other_lin != 0)).repeat_interleave(nv.SF_VEC, dim=1)
    codes, other_codes = nv.unpack_codes(_u8(out[0])), nv.unpack_codes(_u8(other[0]))
    code_diff = (codes != other_codes) & same
    return sf_diff.float().mean().item(), code_diff.float().mean().item()


def _cute_dsl_quantize():
    """TRT-LLM's dispatch of FlashInfer's CuTe DSL NVFP4 quantizer
    (``Fp4QuantTactic.FLASHINFER_CUTE_DSL``, the tuned unfused path's pick in the measured
    runs), ``(y [M, D] BF16, gs) -> (codes, swizzled scales)``; None where the autotuner could
    not pick it (``Fp4QuantKernelRunner.get_valid_tactics``' conditions)."""
    from tensorrt_llm._torch.custom_ops import torch_custom_ops as tco

    if not (tco.IS_FLASHINFER_AVAILABLE and tco.IS_CUTLASS_DSL_AVAILABLE and tco.is_sm_100f()):
        return None

    def quantize(y2d: torch.Tensor, gs: torch.Tensor):
        return tco._fp4_quantize_dispatch(
            y2d, gs, nv.SF_VEC, False, True, tco.Fp4QuantTactic.FLASHINFER_CUTE_DSL
        )

    return quantize


def _report(record_property, what: str, m: int, fractions: tuple) -> None:
    """Records the differing fractions (junit properties and one stdout line)."""
    sf_frac, code_frac = fractions
    record_property(f"{what}_M{m}_sf_frac", sf_frac)
    record_property(f"{what}_M{m}_code_frac", code_frac)
    print(
        f"ADALN_COMPARE {what} M={m}: block scales differ {sf_frac:.3e}, "
        f"codes differ {code_frac:.3e}"
    )


# -- the kernel and the fallback against one reference ----------------------------------------


@pytest.mark.parametrize("layout", ["per_token", "row"])
@pytest.mark.parametrize("m", BAND_ROWS, ids=lambda v: f"M{v}")
@torch.inference_mode()
def test_kernel_and_fallback_are_in_the_reference_band(m, layout, fresh_state) -> None:
    x, scale, shift, gs, ref = _case(m, layout, seed=m)
    fallback = ad._stock
    spy, stock = _watch(fresh_state)
    codes, sf = _op()(x, scale, shift, gs, EPS)
    _assert_kernel_ran(spy, stock, 1)
    _assert_layout(codes, sf, m)
    assert _padding_is_zero(sf, m), "the kernel's padding scale rows must be zero"
    assert_nvfp4_band((codes, sf), ref, m, D, MAX_SF_FRAC, MAX_CODE_FRAC)

    fb_codes, fb_sf = fallback(x, scale, shift, gs, EPS)
    _assert_layout(_u8(fb_codes), _u8(fb_sf).reshape(-1), m)
    fb = (_u8(fb_codes), _real_rows(fb_sf, m))
    assert_nvfp4_band(fb, ref, m, D, MAX_SF_FRAC, MAX_CODE_FRAC)


@pytest.mark.parametrize(
    "m,layout",
    [
        (4176, "random"),
        (4176, "expanded"),
        (16464, "random"),
    ],
    ids=lambda v: str(v),
)
@torch.inference_mode()
def test_other_layouts_are_in_the_reference_band(m, layout, fresh_state):
    x, scale, shift, gs, ref = _case(m, layout, seed=7 * m + len(layout))
    fallback = ad._stock
    spy, stock = _watch(fresh_state)
    codes, sf = _op()(x, scale, shift, gs, EPS)
    _assert_kernel_ran(spy, stock, 1)
    _assert_layout(codes, sf, m)
    assert_nvfp4_band((codes, sf), ref, m, D, MAX_SF_FRAC, MAX_CODE_FRAC)
    fb_codes, fb_sf = fallback(x, scale, shift, gs, EPS)
    fb = (_u8(fb_codes), _real_rows(fb_sf, m))
    assert_nvfp4_band(fb, ref, m, D, MAX_SF_FRAC, MAX_CODE_FRAC)


@pytest.fixture(scope="module")
def compiled_head():
    """The target's unfused NVFP4 block head, compiled: ``(1 + scale) * LayerNorm(x) + shift``
    with the blocks' LayerNorm (FP32, no affine), as ``_Block._update`` writes it."""
    norm = LayerNorm(
        hidden_size=D, eps=EPS, has_weights=False, has_bias=False, dtype=torch.bfloat16
    ).to(DEV)

    def head(x, scale, shift):
        return (1 + scale) * norm(x) + shift

    return torch.compile(head, dynamic=True)


@pytest.mark.parametrize("quantizer", ["trtllm", "cute_dsl"])
@pytest.mark.parametrize("m,layout", [(16464, "per_token"), (4096, "row")], ids=str)
@torch.inference_mode()
def test_kernel_and_the_compiled_unfused_head_are_in_one_band(
    m, layout, quantizer, compiled_head, fresh_state, record_property
):
    """The fused AdaLN kernel's difference itself: the kernel against what the block computes
    without it (Inductor's LayerNorm + modulate, then the shared quantize).

    ``trtllm``: TRT-LLM's C++ quantizer (what an untuned process runs), the kernel's formula, so
    only the LayerNorm statistics are left: the kernel is within ``CROSS_FRAC`` of it.
    ``cute_dsl``: FlashInfer's CuTe DSL quantizer, the tuned unfused path's pick in the measured
    runs: the head is in the reference band, the kernel in the reference band of the head, and
    the differing fractions are reported."""
    if quantizer == "cute_dsl":
        quantize = _cute_dsl_quantize()
        if quantize is None:
            pytest.skip("FlashInfer's CuTe DSL NVFP4 quantizer is not available here")
    else:
        quantize = nvfp4
    x, scale, shift, gs, ref = _case(m, layout, seed=31 + m)
    y = compiled_head(x, scale, shift)
    assert y.dtype == torch.bfloat16 and y.shape == x.shape
    data, sf = quantize(y.reshape(-1, D).contiguous(), gs)
    head = (_u8(data), _real_rows(sf, m))
    assert_nvfp4_band(head, ref, m, D, MAX_SF_FRAC, MAX_CODE_FRAC)
    spy, stock = _watch(fresh_state)
    out = _op()(x, scale, shift, gs, EPS)
    _assert_kernel_ran(spy, stock, 1)
    _report(record_property, f"kernel_vs_compiled_head_{quantizer}", m, _differing(out, head, m))
    band = CROSS_FRAC if quantizer == "trtllm" else MAX_SF_FRAC
    assert_nvfp4_band(out, head, m, D, band, band)


# -- the quantize stage, bitwise ----------------------------------------------------------------


def _shift_only(m: int, layout: str, seed: int, gs_kind: str = "calibrated"):
    """(x, scale = -1, shift without -0 and with all-zero 16-element groups, gs): the modulated
    value is ``shift`` exactly."""
    x = _hidden_states(m, seed)
    _, shift = _modulation(m, layout, seed + 1)
    shift = torch.where(shift == 0, torch.zeros_like(shift), shift)
    if layout == "row":
        shift = shift.clone()
        shift[..., 32:48] = 0
    else:
        shift = shift.contiguous()
        shift[:, ::5, 64:80] = 0
    scale = torch.full_like(shift, -1.0)
    gs = _global_scale(shift.float(), gs_kind)
    return x, scale, shift, gs


@pytest.mark.parametrize("gs_kind", ["calibrated", "pow2"])
@pytest.mark.parametrize("layout", ["per_token", "row"])
@pytest.mark.parametrize("m", [16464, 4176, 129, 1], ids=lambda v: f"M{v}")
@torch.inference_mode()
def test_quantize_stage_is_bitwise_trtllm_fp4_quantize(m, layout, gs_kind, fresh_state) -> None:
    x, scale, shift, gs = _shift_only(m, layout, seed=100 + m, gs_kind=gs_kind)
    y = shift.expand(1, m, D).reshape(m, D).contiguous()
    ref_codes, ref_sf = nvfp4(y, gs)
    ref_lin = nv.unswizzle_sf(ref_sf, m, SF_COLS)
    nonzero = (ref_lin != 0).repeat_interleave(nv.SF_VEC, dim=1)
    ref_values = nv.unpack_codes(ref_codes)[nonzero]

    fallback = ad._stock
    spy, stock = _watch(fresh_state)
    codes, sf = _op()(x, scale, shift, gs, EPS)
    _assert_kernel_ran(spy, stock, 1)
    _assert_layout(codes, sf, m)
    assert _padding_is_zero(sf, m)
    assert torch.equal(nv.unswizzle_sf(sf, m, SF_COLS), ref_lin), "block scales differ"
    assert torch.equal(nv.unpack_codes(codes)[nonzero], ref_values), "E2M1 codes differ"

    fb_codes, fb_sf = fallback(x, scale, shift, gs, EPS)
    assert torch.equal(nv.unswizzle_sf(_u8(fb_sf), m, SF_COLS), ref_lin)
    assert torch.equal(nv.unpack_codes(_u8(fb_codes))[nonzero], ref_values)


@pytest.mark.parametrize("gs_kind", ["calibrated", "pow2"])
@pytest.mark.parametrize("m", [16464, 16384], ids=lambda v: f"M{v}")
@torch.inference_mode()
def test_quantize_stage_against_flashinfer_cute_dsl(m, gs_kind, fresh_state, record_property):
    """In the measured runs the tuned unfused path quantized with FlashInfer's CuTe DSL
    quantizer (tactic 2) at every row count. On the shift-only rows (no LayerNorm statistics
    involved) the kernel and that quantizer are compared and the differing fractions reported:
    0 / 0 with both scales says the formulas agree (the power-of-two scale puts many values
    exactly on midpoints, where formulas that differ round differently). With the calibrated
    scale the two must be in the reference band; with the power-of-two scale only each
    difference's size (one step) is checked."""
    quantize = _cute_dsl_quantize()
    if quantize is None:
        pytest.skip("FlashInfer's CuTe DSL NVFP4 quantizer is not available here")
    x, scale, shift, gs = _shift_only(m, "per_token", seed=300 + m, gs_kind=gs_kind)
    y = shift.expand(1, m, D).reshape(m, D).contiguous()
    fi_codes, fi_sf = quantize(y, gs)
    fi = (_u8(fi_codes), _real_rows(fi_sf, m))
    spy, stock = _watch(fresh_state)
    out = _op()(x, scale, shift, gs, EPS)
    _assert_kernel_ran(spy, stock, 1)
    _report(record_property, f"quantize_stage_{gs_kind}", m, _differing(out, fi, m))
    band = MAX_SF_FRAC if gs_kind == "calibrated" else 1.0
    assert_nvfp4_band(out, fi, m, D, band, band)


# -- rows, determinism ------------------------------------------------------------------------


@torch.inference_mode()
def test_rows_are_independent_and_the_output_deterministic(fresh_state) -> None:
    """The first 4224 rows (33 whole 128-row scale tiles) of a 16464-row call equal the call on
    those rows; a second call returns the same bytes."""
    m, n = 16464, 4224
    x = _hidden_states(m, seed=5)
    scale, shift = _modulation(m, "random", seed=6)
    gs = _global_scale(_modulated_reference(x, scale, shift), "pow2")
    spy, stock = _watch(fresh_state)
    full = _op()(x, scale, shift, gs, EPS)
    again = _op()(x, scale, shift, gs, EPS)
    assert torch.equal(full[0], again[0]) and torch.equal(full[1], again[1])
    part = _op()(
        x[:, :n].contiguous(), scale[:, :n].contiguous(), shift[:, :n].contiguous(), gs, EPS
    )
    _assert_kernel_ran(spy, stock, 3)
    assert torch.equal(part[0], full[0][:n])
    assert torch.equal(part[1], full[1][: n * SF_COLS])


# -- routing predicate and fallbacks ----------------------------------------------------------


def test_can_run_takes_the_production_layouts_only() -> None:
    m = 300
    x = _hidden_states(m, seed=8)
    for layout in LAYOUTS:
        scale, shift = _modulation(m, layout, seed=9)
        assert ad.can_run(x, scale, shift), layout
    scale, shift = _modulation(m, "row", seed=9)
    declined = {
        "fp16 x": (x.half(), scale, shift),
        "fp32 x": (x.float(), scale, shift),
        "hidden 2048": (_hidden_states(m, 8, hidden=2048), scale[..., :2048], shift[..., :2048]),
        "1-D x": (x[0, 0], scale[0, 0], shift[0, 0]),
        "cpu x": (x.cpu(), scale.cpu(), shift.cpu()),
        "fp32 scale": (x, scale.float(), shift),
        "fp16 shift": (x, scale, shift.half()),
        "cpu scale": (x, scale.cpu(), shift),
        "rows that do not broadcast": (x, scale.expand(1, 2, D), shift),
        "rank differs": (x, scale[0], shift),
    }
    for what, args in declined.items():
        assert not ad.can_run(*args), what


def _fallback(x, scale, shift, gs, fresh_state, m: int):
    """The op's result, checked bitwise ``_stock`` and launched without the kernel."""
    spy = _KernelSpy(ad._adaln_nvfp4_quant_sm107_kernel)
    fresh_state.setattr(ad, "_adaln_nvfp4_quant_sm107_kernel", spy)
    expected = ad._stock(x, scale, shift, gs, EPS)
    out = _op()(x, scale, shift, gs, EPS)
    assert spy.launches == 0, "the kernel launched"
    assert torch.equal(_u8(out[0]), _u8(expected[0]))
    assert torch.equal(_u8(out[1]).reshape(-1), _u8(expected[1]).reshape(-1))
    return out


@pytest.mark.parametrize("what", ["hidden 2048", "fp16 x", "fp32 scale"])
@torch.inference_mode()
def test_inputs_the_kernel_does_not_take_run_the_fallback(what, fresh_state) -> None:
    m = 300
    hidden = 2048 if what == "hidden 2048" else D
    x = _hidden_states(m, seed=12, hidden=hidden)
    g = _gen(13)
    scale = (0.3 * torch.randn(1, 1, hidden, generator=g, device=DEV)).to(torch.bfloat16)
    shift = (0.3 * torch.randn(1, 1, hidden, generator=g, device=DEV)).to(torch.bfloat16)
    if what == "fp16 x":
        x = x.half()
    if what == "fp32 scale":
        scale = scale.float()
    gs = torch.tensor([64.0], device=DEV)
    _fallback(x, scale, shift, gs, fresh_state, m)
    assert ad._STATE["disabled"] is None


@torch.inference_mode()
def test_disabled_kernel_runs_the_fallback(fresh_state) -> None:
    x, scale, shift, gs, _ = _case(300, "per_token", seed=14)
    fresh_state.setitem(ad._STATE, "disabled", "disabled by the test")
    _fallback(x, scale, shift, gs, fresh_state, 300)


class _Broken:
    def __getitem__(self, grid):
        def launch(*_args, **_kwargs):
            raise RuntimeError("compile failed (test)")

        return launch


@torch.inference_mode()
def test_failing_kernel_disables_itself_and_runs_the_fallback(fresh_state) -> None:
    x, scale, shift, gs, _ = _case(300, "per_token", seed=15)
    expected = ad._stock(x, scale, shift, gs, EPS)
    fresh_state.setattr(ad, "_adaln_nvfp4_quant_sm107_kernel", _Broken())
    out = _op()(x, scale, shift, gs, EPS)
    assert "compile failed (test)" in ad._STATE["disabled"]
    assert torch.equal(_u8(out[0]), _u8(expected[0]))
    assert torch.equal(_u8(out[1]).reshape(-1), _u8(expected[1]).reshape(-1))
    # A block prepared from now on keeps the unfused steps.
    norm = LayerNorm(hidden_size=D, eps=EPS, has_weights=False, has_bias=False)
    assert not ad.block_supported(D, norm)


@torch.inference_mode()
def test_zero_rows(fresh_state) -> None:
    x = torch.empty(1, 0, D, dtype=torch.bfloat16, device=DEV)
    scale = torch.zeros(1, 1, D, dtype=torch.bfloat16, device=DEV)
    spy = _KernelSpy(ad._adaln_nvfp4_quant_sm107_kernel)
    fresh_state.setattr(ad, "_adaln_nvfp4_quant_sm107_kernel", spy)
    codes, sf = _op()(x, scale, scale, torch.ones(1, device=DEV), EPS)
    assert spy.launches == 0
    assert codes.shape == (0, D // 2) and sf.numel() == 0


# -- torch.compile and opcheck ------------------------------------------------------------------


@torch.inference_mode()
def test_compiled_call_is_bitwise_the_eager_op(fresh_state) -> None:
    def head(x, scale, shift, gs):
        return _op()(x, scale, shift, gs, EPS)

    compiled = torch.compile(head, fullgraph=True, dynamic=True)
    spy, stock = _watch(fresh_state)
    for m, layout in ((4176, "per_token"), (300, "row")):
        x = _hidden_states(m, seed=m)
        scale, shift = _modulation(m, layout, seed=m + 1)
        gs = torch.tensor([128.0], device=DEV)
        expected = _op()(x, scale, shift, gs, EPS)
        out = compiled(x, scale, shift, gs)
        assert torch.equal(out[0], expected[0]) and torch.equal(out[1], expected[1]), m
    # Eager and compiled, both row counts: the compiled graph calls the op's kernel at run
    # time (tracing uses the fake).
    _assert_kernel_ran(spy, stock, 4)


@pytest.mark.parametrize("path", ["kernel", "fallback"])
def test_opcheck(path, fresh_state) -> None:
    hidden = D if path == "kernel" else 2048
    x = _hidden_states(256, seed=16, hidden=hidden)
    g = _gen(17)
    scale = (0.3 * torch.randn(1, 1, hidden, generator=g, device=DEV)).to(torch.bfloat16)
    shift = (0.3 * torch.randn(1, 256, hidden, generator=g, device=DEV)).to(torch.bfloat16)
    gs = torch.tensor([64.0], device=DEV)
    torch.library.opcheck(
        _op().default, (x, scale, shift, gs, EPS), test_utils=("test_schema", "test_faketensor")
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerical coverage for Step-5 CUTLASS experts, including deterministic finalize."""

import contextlib
import zlib

import pytest
import torch

from tensorrt_llm._torch.autotuner import AutoTuner
from tensorrt_llm._torch.custom_ops.torch_custom_ops import MoERunner
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.step5.step5_preview_nvfp4__sm_103__unified.ops.moe.fused_moe import (
    fused_moe,
)

__extra_import_path__ = ["../../../.."]
from _validating import ULP, assert_within_ulp, certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="Step-5 CUTLASS experts require SM10x",
)
DEV = "cuda"


def _compare(out: torch.Tensor, ref: torch.Tensor) -> None:
    """Small routing-only cases tolerate eight row-scale ulps and four RMS ulps."""
    assert out.dtype == ref.dtype, (out.dtype, ref.dtype)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    ulp = ULP[ref.dtype]
    row_scale = ref.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    torch.testing.assert_close(
        out.float() / row_scale, ref.float() / row_scale, rtol=0.0, atol=8 * ulp
    )
    rel_rms = (
        (out.float() - ref.float()).pow(2).mean().sqrt()
        / ref.float().pow(2).mean().sqrt().clamp_min(1e-9)
    ).item()
    assert rel_rms <= 4 * ulp, f"relative RMS {rel_rms:.3e} > {4 * ulp:.3e}"


def _make(num_tokens, hidden, inter, num_experts, top_k, seed=0, dtype=torch.bfloat16):
    """Build small expert stacks for shape-independent routing cases."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(num_tokens, hidden, device=DEV, generator=g).to(dtype)
    w31 = (torch.randn(num_experts, 2 * inter, hidden, device=DEV, generator=g) / hidden**0.5).to(
        dtype
    )
    w2 = (torch.randn(num_experts, hidden, inter, device=DEV, generator=g) / inter**0.5).to(dtype)
    logits = torch.randn(num_tokens, num_experts, device=DEV, generator=g)
    vals, ids = torch.topk(logits, top_k, dim=-1)
    return x, ids.to(torch.int32), torch.softmax(vals, dim=-1), w31, w2


# Step-5-Preview's routed experts: hidden 4096, top-8 over 352 global experts,
# the post-SiLU SwiGLU clamp at 7.0 on every expert. Real weights are not
# needed for the claims a cell makes; what the synthetic ones must reproduce is
# the regime the clamp acts in.
S5_H, S5_K, S5_E_GLOBAL = 4096, 8, 352
S5_LIMIT = 7.0
#: FC1 output standard deviation the weights are scaled to. At 4 the 7.0 clamp
#: bites: |up| > 7 on about 8% of the intermediate and silu(gate) > 7 on about
#: 4%, so a reference that dropped either clamp is measurably wrong.
S5_FC1_STD = 4.0
#: The activation's standard deviation the FC2 weights are scaled against, so
#: the layer output has unit scale.
S5_ACT_STD = 5.0
#: Standard deviation of a dequantized random NVFP4 weight: e2m1 codes drawn
#: uniformly (mean square 8.56) under block scales 1/4, 1/2 or 1 (mean square
#: 0.4375). Dividing by a global scale of `E2M1_UNIT_STD / target_std` gives a
#: weight of the target standard deviation.
E2M1_UNIT_STD = (8.5625 * 0.4375) ** 0.5
SV = 16  # NVFP4 block size


def _compare_step5(out: torch.Tensor, ref: torch.Tensor) -> None:
    """8 ulp element-wise against the row scale, 2 ulp of relative RMS.

    The reference reads the same packed operands and models every rounding
    the op performs -- the FC1 output and the activation stored in bf16, and
    on the NVFP4 path the activation requantized under `fc2_act_global` --
    so the two differ only in GEMM accumulation order, in an intermediate
    landing on the other side of a rounding boundary, and in the combine:
    the op adds each of the eight expert rows into the bf16 output, the
    reference sums them in fp32 and rounds once.

    This band covers default and tuned GEMMs. The sensitivity checks require a
    missing clamp, swapped gate or shifted scale to produce over ten RMS ulps.
    """
    assert_within_ulp(out, ref, element_ulp=8.0, rms_ulp=2.0, ulp=ULP[torch.bfloat16])


def _swizzle_sf(sf: torch.Tensor) -> torch.Tensor:
    """Per-expert 128x4 swizzle of `[E, M, C]` uint8 block scales, as int32 `[E, M, C/4]`.

    Flat destination of scale `(e, m, c)` is
    `e*M*C + (m//128)*512*(C//4) + (c//4)*512 + (m%32)*16 + ((m%128)//32)*4 + (c%4)`.
    `test_scale_swizzle_matches_block_scale_interleave` pins it to the
    engine's own `block_scale_interleave`, which is what a target's weight
    loader runs.
    """
    e, m, c = sf.shape
    v = sf.reshape(e, m // 128, 4, 32, c // 4, 4).permute(0, 1, 4, 3, 2, 5)
    return v.reshape(e, m, c).contiguous().view(torch.int32)


def _nvfp4_stack(e: int, n: int, k: int, gen: torch.Generator):
    """Random `[e, n, k]` NVFP4 weights: `(packed uint8 [e, n, k/2], scales uint8 [e, n, k/16])`.

    Codes and power-of-two e4m3 scales are drawn directly, so every weight
    value is exact and no quantizer is modelled on the weight side.
    """
    packed = torch.empty(e, n, k // 2, dtype=torch.uint8, device=DEV)
    sf = torch.empty(e, n, k // SV, dtype=torch.uint8, device=DEV)
    for lo in range(0, e, 8):
        hi = min(lo + 8, e)
        codes = torch.randint(0, 16, (hi - lo, n, k), dtype=torch.uint8, device=DEV, generator=gen)
        packed[lo:hi] = codes[..., 0::2] | (codes[..., 1::2] << 4)
        exps = torch.randint(-2, 1, (hi - lo, n, k // SV), device=DEV, generator=gen).float()
        sf[lo:hi] = torch.exp2(exps).to(torch.float8_e4m3fn).view(torch.uint8)
    return packed, sf


def _make_step5_weights(quant: str, num_experts: int, inter: int, hidden: int, seed: int) -> dict:
    """One rank's routed-expert stack, `[up | gate]` FC1 and FC2, at unit output scale.

    bf16: plain `[E, 2I, H]` / `[E, H, I]`. nvfp4: int64-packed codes, the
    swizzled int32 block scales, and a per-expert weight global scale per GEMM
    (spread over a factor of two, so an expert-index slip in `fc1_global` or
    `fc2_global` is a visible error). `raw` keeps the unswizzled pieces.
    """
    gen = torch.Generator(device=DEV).manual_seed(seed)
    if quant == "bf16":
        w31 = torch.empty(num_experts, 2 * inter, hidden, dtype=torch.bfloat16, device=DEV)
        w2 = torch.empty(num_experts, hidden, inter, dtype=torch.bfloat16, device=DEV)
        for lo in range(0, num_experts, 8):
            hi = min(lo + 8, num_experts)
            w31[lo:hi] = (
                torch.randn(hi - lo, 2 * inter, hidden, device=DEV, generator=gen)
                * (S5_FC1_STD / hidden**0.5)
            ).to(torch.bfloat16)
            w2[lo:hi] = (
                torch.randn(hi - lo, hidden, inter, device=DEV, generator=gen)
                / (S5_ACT_STD * inter**0.5)
            ).to(torch.bfloat16)
        return dict(quant=quant, w1=w31, w2=w2)
    p1, s1 = _nvfp4_stack(num_experts, 2 * inter, hidden, gen)
    p2, s2 = _nvfp4_stack(num_experts, hidden, inter, gen)
    spread1 = torch.exp2(torch.rand(num_experts, device=DEV, generator=gen) - 0.5)
    spread2 = torch.exp2(torch.rand(num_experts, device=DEV, generator=gen) - 0.5)
    return dict(
        quant=quant,
        w1=p1.view(torch.int64),
        w2=p2.view(torch.int64),
        sf1=_swizzle_sf(s1),
        sf2=_swizzle_sf(s2),
        gw1=E2M1_UNIT_STD * hidden**0.5 / S5_FC1_STD * spread1,
        gw2=E2M1_UNIT_STD * S5_ACT_STD * inter**0.5 * spread2,
        raw=(p1, s1, p2, s2),
    )


def _step5_call(
    weights: dict,
    num_tokens: int,
    num_global: int,
    seed: int,
    *,
    limit: float = S5_LIMIT,
    clamp_after_silu: bool = True,
    tp_size: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
    top_k: int = S5_K,
):
    """`(args, kwargs)` for one call, built the way a Step-5 target makes it.

    Routing is noaux_tc-shaped: top-k distinct global ids, sigmoid weights
    normalized and scaled by 3.0, fp32. On the NVFP4 path the input is
    quantized by the `fp4_quantize` entry under its own `448*6/amax` scale
    into the swizzled layout, and the FC2-input global scale is
    `448*6/limit**2` -- the clamp bounds the activation by `limit**2`, so that
    is the calibrated value.
    """
    gen = torch.Generator(device=DEV).manual_seed(seed)
    w1, w2 = weights["w1"], weights["w2"]
    num_local = w1.shape[0]
    hidden = w2.shape[1]
    x = torch.randn(num_tokens, hidden, device=DEV, generator=gen).to(torch.bfloat16)
    logits = torch.randn(num_tokens, num_global, device=DEV, generator=gen)
    vals, ids = torch.topk(logits, top_k, dim=-1)
    w = torch.sigmoid(vals)
    scales = (w / w.sum(dim=-1, keepdim=True) * 3.0).float().contiguous()
    ids = ids.to(torch.int32).contiguous()
    kwargs = dict(
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        swiglu_limit=torch.full((num_local,), limit, dtype=torch.float32, device=DEV),
        swiglu_clamp_after_silu=clamp_after_silu,
    )
    if weights["quant"] == "bf16":
        return (x, ids, scales, w1, None, w2, None, torch.bfloat16, []), kwargs
    gs_in = 448.0 * 6.0 / x.abs().max().float()
    xq, xsf = fp4_quantize(x, gs_in.reshape(1), SV, False, True)
    g2 = torch.tensor(448.0 * 6.0 / limit**2, dtype=torch.float32, device=DEV)
    quant_scales = [
        gs_in.reshape(()).contiguous(),
        weights["sf1"],
        (1.0 / (gs_in * weights["gw1"])).float().contiguous(),
        g2,
        weights["sf2"],
        (1.0 / (g2 * weights["gw2"])).float().contiguous(),
    ]
    kwargs.update(input_sf=xsf, swizzled_input_sf=True)
    return (xq, ids, scales, w1, None, w2, None, torch.bfloat16, quant_scales), kwargs


def _step5_cell_call(spec: dict, weights: dict, seed: int):
    return _step5_call(
        weights,
        spec["num_tokens"],
        spec["experts_local"] * spec["ep_size"],
        seed,
        limit=spec["swiglu_limit"],
        clamp_after_silu=spec["clamp_after_silu"],
        tp_size=spec["tp_size"],
        tp_rank=spec["tp_rank"],
        ep_size=spec["ep_size"],
        ep_rank=spec["ep_rank"],
    )


def _step5_weights_for(spec: dict) -> dict:
    key = f"{spec['quant']}:{spec['experts_local']}:{spec['inter']}"
    return _make_step5_weights(
        spec["quant"],
        spec["experts_local"],
        spec["inter"],
        spec["hidden"],
        seed=zlib.crc32(key.encode()) % 2**31,
    )


# The C++ runner binds finalize mode during construction. Keep each mode's
# runners separate to model deployments that choose the mode once at load.
_UNFUSED_RUNNERS: dict = {}


@contextlib.contextmanager
def _runners_for(fused: bool):
    """Route the op's runner cache to the one built for this `use_fused_finalize`."""
    if fused:
        yield
        return
    held = MoERunner.runner_dict
    MoERunner.runner_dict = _UNFUSED_RUNNERS
    try:
        yield
    finally:
        MoERunner.runner_dict = held


@pytest.fixture(scope="module")
def _weights():
    """Keep one geometry in memory at a time. The largest stack needs 6.6 GB."""
    held = {}

    def get(spec):
        key = (spec["quant"], spec["experts_local"], spec["inter"])
        if key not in held:
            held.clear()
            held[key] = _step5_weights_for(spec)
        return held[key]

    yield get
    held.clear()


def _check_out_of_range_expert_ids_are_dropped() -> None:
    # Ids outside this rank's slot range are silently skipped, not clamped.
    x, ids, scales, w31, w2 = _make(32, 256, 128, 8, 4, seed=29)
    for bad_id in [8, 100, -1]:
        bad = ids.clone()
        bad[:, 1] = bad_id
        y = fused_moe(x, bad, scales, w31, None, w2, None, torch.bfloat16, [])[0]
        kept = torch.zeros_like(bad, dtype=torch.bool)
        kept[:, 0] = True
        kept[:, 2:] = True
        dropped_scales = scales * kept
        _compare(
            y, fused_moe.reference(x, bad, dropped_scales, w31, None, w2, None, torch.bfloat16, [])
        )


def _check_repeated_expert_ids() -> None:
    # A row may name the same expert twice; each slot is combined separately.
    # This holds only for num_tokens <= 256, which is what this case drives --
    # past that the op takes a different expert-map path and reads out of
    # bounds on a repeated id.
    x, ids, scales, w31, w2 = _make(32, 256, 128, 8, 4, seed=30)
    dup = ids.clone()
    dup[:, 1] = dup[:, 0]
    y = fused_moe(x, dup, scales, w31, None, w2, None, torch.bfloat16, [])[0]
    _compare(y, fused_moe.reference(x, dup, scales, w31, None, w2, None, torch.bfloat16, []))


def _check_inputs_untouched_and_deterministic() -> None:
    x, ids, scales, w31, w2 = _make(256, 512, 256, 32, 4, seed=31)
    snap = [t.clone() for t in (x, ids, scales, w31, w2)]
    y_a = fused_moe(x, ids, scales, w31, None, w2, None, torch.bfloat16, [])[0]
    y_b = fused_moe(x, ids, scales, w31, None, w2, None, torch.bfloat16, [])[0]
    for t, s in zip((x, ids, scales, w31, w2), snap):
        assert torch.equal(t, s), "an input tensor was mutated"
    assert y_a.data_ptr() != y_b.data_ptr(), "two calls shared an output buffer"
    assert torch.equal(y_a, y_b), "two identical calls disagreed"


def _check_output_dtype():
    x, ids, scales, w31, w2 = _make(8, 128, 64, 8, 2, seed=41)
    for bad in (torch.float16, torch.float32):
        with pytest.raises(AssertionError, match="output_dtype"):
            fused_moe.is_valid(x, ids, scales, w31, None, w2, None, bad, [])
    y = fused_moe(x, ids, scales, w31, None, w2, None, torch.bfloat16, [])[0]
    _compare(y, fused_moe.reference(x, ids, scales, w31, None, w2, None, torch.bfloat16, []))


def _dev(y: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    """(worst element deviation against the row scale, relative RMS), in bf16 ulp."""
    o, r = y.float(), ref.float()
    row = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-9)
    elt = ((o - r).abs() / row).max().item() / ULP[torch.bfloat16]
    rms = (o - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-9)
    return round(elt, 2), round(rms.item() / ULP[torch.bfloat16], 3)


def _check_reference_sensitivity(spec, weights, args, kwargs, out, right):
    """Keep the comparison sensitive to swapped halves, omitted clamps and wrong scales."""
    inter = spec["inter"]
    if spec["quant"] == "bf16":
        w1 = weights["w1"]
        swapped = args[:3] + (torch.cat([w1[:, inter:], w1[:, :inter]], dim=1),) + args[4:]
    else:
        p1, s1 = weights["raw"][:2]
        swapped_qs = list(args[8])
        swapped_qs[1] = _swizzle_sf(torch.cat([s1[:, inter:], s1[:, :inter]], dim=1))
        swapped = (
            args[:3]
            + (torch.cat([p1[:, inter:], p1[:, :inter]], dim=1).view(torch.int64),)
            + args[4:8]
            + (swapped_qs,)
        )
    wrong = {
        "no clamp": fused_moe.reference(
            *args, **dict(kwargs, swiglu_limit=None, swiglu_clamp_after_silu=False)
        ),
        "gate/up halves swapped": fused_moe.reference(*swapped, **kwargs),
    }
    if spec["quant"] == "nvfp4":
        rolled = list(args[8])
        rolled[2] = rolled[2].roll(1)
        wrong["fc1_global one expert off"] = fused_moe.reference(*args[:8], rolled, **kwargs)
        rolled = list(args[8])
        rolled[5] = rolled[5].roll(1)
        wrong["fc2_global one expert off"] = fused_moe.reference(*args[:8], rolled, **kwargs)
    for name, ref in wrong.items():
        assert _dev(out, ref)[1] > 10.0, name
    pre = fused_moe.reference(*args, **dict(kwargs, swiglu_clamp_after_silu=False))
    assert _dev(out, right)[1] < _dev(out, pre)[1]


def _check_step5_clamp_order_at_a_small_limit(quant: str) -> None:
    # At limit 0.5 the two clamp orders are far apart (min(silu(g), 0.5) is
    # 0.5 for a large gate where silu(min(g, 0.5)) is 0.31), so this pins
    # which one `swiglu_clamp_after_silu` selects, which the limit-7 cells
    # cannot. Small geometry: the claim is about the activation, not shape.
    weights = _make_step5_weights(quant, num_experts=8, inter=128, hidden=256, seed=71)
    for after in (True, False):
        args, kwargs = _step5_call(
            weights, 64, 8, seed=72, limit=0.5, clamp_after_silu=after, top_k=4
        )
        out = fused_moe(*args, **kwargs)[0]
        _compare_step5(out, fused_moe.reference(*args, **kwargs))
        other = fused_moe.reference(*args, **dict(kwargs, swiglu_clamp_after_silu=not after))
        elt, rms = _dev(out, other)
        print(f"  {quant} clamp_after_silu={after} vs the other order: {elt:.1f} / {rms:.1f} ulp")
        assert rms > 10.0, f"the two clamp orders are only {rms:.2f} rms ulp apart"


def test_scale_swizzle_matches_block_scale_interleave() -> None:
    # The cells build the weights' block-scale layout in torch; a target's
    # loader builds it with the engine's `block_scale_interleave`. The two must
    # be the same bytes, or the cells certify a layout no target hands the op.
    gen = torch.Generator(device=DEV).manual_seed(81)
    for e, m, k in ((3, 768, 4096), (2, 4096, 1536), (2, 256, 256)):
        _, sf = _nvfp4_stack(e, m, k, gen)
        mine = _swizzle_sf(sf).view(torch.uint8).reshape(-1)
        engine = torch.ops.trtllm.block_scale_interleave(sf)
        assert torch.equal(mine, engine.reshape(-1)), (e, m, k)
        # and per expert, the way the loader calls it
        one = torch.ops.trtllm.block_scale_interleave(sf[1].contiguous())
        assert torch.equal(_swizzle_sf(sf[1:2]).view(torch.uint8).reshape(-1), one.reshape(-1))


_SWEEP = (
    "step5 nvfp4 tp4 352xI384 T=128",
    "step5 nvfp4 ep4 r0 88xI1536 T=8192",
    "step5 bf16 tp4 352xI384 T=128",
    "step5 unfused nvfp4 tp4 352xI384 T=128",
    "step5 unfused nvfp4 ep2 r1 176xI1536 T=8192",
    "step5 unfused nvfp4 ep4 r0 88xI1536 T=8192",
    "step5 unfused bf16 tp4 352xI384 T=1",
    "step5 unfused bf16 ep2 r1 176xI1536 T=8192",
)


def _check_tactics(args, kwargs, ref, fused):
    """Check each GEMM's warm tactics against the same reference as its default."""
    with _runners_for(fused):
        with AutoTuner.get().capture() as cap:
            fused_moe(*args, **kwargs)
        combos = list(cap)
        assert combos
        # Cartesian order varies the second GEMM fastest. Vary one GEMM at a time.
        n2 = next((i for i, c in enumerate(combos) if c[0][1] != combos[0][0][1]), len(combos))
        for sweep in (combos[:n2], combos[::n2]):
            first = None
            for cfg in sweep:
                with AutoTuner.get().replay(cfg):
                    result = fused_moe(*args, **kwargs)[0]
                    repeat = fused_moe(*args, **kwargs)[0]
                _compare_step5(result, ref)
                _compare_step5(repeat, ref)
                if not fused:
                    if first is None:
                        first = result
                    assert torch.equal(result, repeat) and torch.equal(result, first)


@pytest.mark.parametrize("cell", fused_moe.CELLS, ids=lambda cell: cell.why)
def test_certified_cells(cell, certifying, _weights) -> None:  # noqa: F811
    """Compare every Step-5 input configuration with its independent torch reference."""
    certifying(fused_moe)
    spec = cell.spec
    if spec.get("check") == "routing":
        _check_out_of_range_expert_ids_are_dropped()
        _check_repeated_expert_ids()
        _check_inputs_untouched_and_deterministic()
        _check_output_dtype()
        return
    if spec.get("check") == "clamp":
        _check_step5_clamp_order_at_a_small_limit(spec["quant"])
        return

    weights = _weights(spec)
    args, kwargs = _step5_cell_call(spec, weights, seed=zlib.crc32(cell.why.encode()) % 2**31)
    ref = fused_moe.reference(*args, **kwargs)
    fused = spec.get("use_fused_finalize", True)
    options = dict(kwargs, use_fused_finalize=fused)
    with _runners_for(fused):
        out = fused_moe(*args, **options)[0]
        if not fused:
            again = fused_moe(*args, **options)[0]
            assert out.data_ptr() != again.data_ptr() and torch.equal(out, again)
    _compare_step5(out, ref)
    if cell.why.startswith(_SWEEP):
        _check_tactics(args, kwargs, ref, fused=True)
        if not fused:
            _check_tactics(args, options, ref, fused=False)
    if fused and spec["num_tokens"] == 128:
        if spec["tp_size"] == 4:
            _check_reference_sensitivity(spec, weights, args, kwargs, out, ref)
            if spec["quant"] == "nvfp4":
                # The first activation is already quantized, so its global scale is inert.
                for factor in (2.0, 0.25):
                    qs = list(args[8])
                    qs[0] = qs[0] * factor
                    assert torch.equal(fused_moe(*args[:8], qs, **kwargs)[0], out)
        elif spec["ep_size"] == 4 and spec["ep_rank"] == 0:
            shifted = fused_moe.reference(*args, **dict(kwargs, ep_rank=1))
            assert _dev(out, shifted)[1] > 10.0

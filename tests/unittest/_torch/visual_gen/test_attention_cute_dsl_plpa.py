# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""NVFP4 attention with exact keys or paired blocks: the CuTe DSL kernel against an FP32 model
of its arithmetic."""

import math

import pytest
import torch

from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl.fmha_plpa import (
    SF_UNIT,
    TILE,
    V8_SCALE,
    PlpaQuantized,
    cute_dsl_fmha_plpa_fwd,
    nvfp4_pack,
    nvfp4_pack_pair_left,
    nvfp4_unpack,
    plpa_pack,
    plpa_pack_v3,
    plpa_prepare,
    plpa_produce,
    plpa_quantize,
)
from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.attention.fmha_plpa import (
    EXACT_LOGIT_CAP,
    P8_SCALE,
    ROW_REFERENCE_MARGIN,
    ROW_REFERENCE_MARGIN_FP8,
)

# A score gap below this (relative to the score magnitude) lets the kernel and the model pick
# different exact keys; such rows are only held to the FP64 bound.
_TIE_GAP = 1e-4


def _require_blackwell() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CuTe DSL kernels.")
    major, minor = torch.cuda.get_device_capability()
    if f"sm_{major}{minor}a" not in ("sm_100a", "sm_103a"):
        pytest.skip("The PLPA attention kernel requires a Blackwell GPU.")


def _reference(reference: torch.Tensor, tile_max: torch.Tensor, pv_fp8: bool) -> torch.Tensor:
    """The row reference after a tile whose largest score left in P is `tile_max`."""
    margin = ROW_REFERENCE_MARGIN_FP8 if pv_fp8 else ROW_REFERENCE_MARGIN
    return torch.where(tile_max > reference, tile_max + margin, reference)


def _model(
    quantized: PlpaQuantized, exact_keys: int, exact_score_only: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernel's arithmetic in FP32 from the logical operands.

    Returns the (B, S_q, H_q, D) result and a (B, S_q, H_q) mask of rows where the choice of
    exact keys hinges on a near tie.
    """
    group = quantized.q.shape[2] // quantized.k.shape[2]
    q = quantized.q.float().transpose(1, 2)
    k = quantized.k.float().transpose(1, 2).repeat_interleave(group, 1)
    v_unit = quantized.v_unit.float().transpose(1, 2).repeat_interleave(group, 1)
    qh = nvfp4_unpack(quantized.q_code, quantized.q_sf).transpose(1, 2)
    kh = nvfp4_unpack(quantized.k_code, quantized.k_sf).transpose(1, 2).repeat_interleave(group, 1)
    if quantized.pv_fp8:
        # (B, H_q, D, S_k), the layout of the unpacked NVFP4 values
        vh = (quantized.v_code / V8_SCALE).permute(0, 2, 3, 1).repeat_interleave(group, 1)
    else:
        vh = nvfp4_unpack(quantized.v_code, quantized.v_sf).repeat_interleave(group, 1)
    # Units of the PV accumulator per unit of probability times scaled value.
    pv_unit = P8_SCALE * V8_SCALE if quantized.pv_fp8 else SF_UNIT**2
    q_mult = quantized.q_mult.transpose(1, 2)[..., None]
    q_shift = quantized.q_shift.transpose(1, 2)[..., None]
    v_scale = quantized.v_scale.repeat_interleave(group, 1)[:, :, None]

    den = q.new_zeros((*q.shape[:3], 1))
    out = torch.zeros_like(q)
    maximum = torch.full_like(den, -torch.inf)
    ambiguous = torch.zeros_like(den, dtype=torch.bool)
    for start in range(0, k.shape[2], TILE):
        keys = slice(start, start + TILE)
        scores = (qh @ kh[:, :, keys].transpose(-1, -2)) * q_mult
        scores = scores + quantized.k_bias[:, :, None, keys]
        chosen = []
        for _ in range(min(exact_keys, scores.shape[-1])):
            best, index = scores.max(-1, keepdim=True)
            scores = scores.scatter(-1, index, -torch.inf)
            runner_up = scores.amax(-1, keepdim=True)
            ambiguous |= (best - runner_up) < _TIE_GAP * (1 + best.abs())
            chosen.append(index)
        if exact_score_only:
            # The exact key stays among the scores with its exact value.
            (index,) = chosen
            k_row = k[:, :, keys].gather(2, index.expand(-1, -1, -1, k.shape[-1]))
            exact = (q * k_row).sum(-1, keepdim=True) * quantized.scale - q_shift
            scores = scores.scatter(-1, index, exact)
            chosen = []
        newmax = _reference(maximum, scores.amax(-1, keepdim=True), quantized.pv_fp8)
        newmax = newmax.masked_fill(newmax == -torch.inf, 0.0)
        carry = (maximum - newmax).exp()
        den = carry * den
        out = carry * out
        for index in chosen:
            k_row = k[:, :, keys].gather(2, index.expand(-1, -1, -1, k.shape[-1]))
            v_row = v_unit[:, :, keys].gather(2, index.expand(-1, -1, -1, v_unit.shape[-1]))
            exact = (q * k_row).sum(-1, keepdim=True) * quantized.scale - q_shift
            weight = (exact - newmax).clamp_max(EXACT_LOGIT_CAP).exp()
            # Rounded to BF16 in units of the PV accumulator, as the kernel holds it.
            weight = (weight * pv_unit).bfloat16().float() / pv_unit
            den = den + weight
            out = out + weight * v_row
        prob = (scores - newmax).exp()
        den = den + prob.sum(-1, keepdim=True)
        if quantized.pv_fp8:
            packed = (prob * P8_SCALE).to(torch.float8_e4m3fn).float() / P8_SCALE
        else:
            packed = nvfp4_unpack(*nvfp4_pack(prob))
        out = out + packed @ vh[..., keys].transpose(-1, -2)
        maximum = newmax
    return (out / den * v_scale).transpose(1, 2), ambiguous.squeeze(-1).transpose(1, 2)


def _model_pair(quantized: PlpaQuantized) -> torch.Tensor:
    """The paired kernel's arithmetic in FP32 from the logical operands: (B, S_q, H_q, D)."""
    group = quantized.q.shape[2] // quantized.k.shape[2]
    qh = nvfp4_unpack(quantized.q_code, quantized.q_sf).transpose(1, 2)
    kh = nvfp4_unpack(quantized.k_code, quantized.k_sf).transpose(1, 2).repeat_interleave(group, 1)
    if quantized.pv_fp8:
        # (B, H_q, S_k, D)
        v8 = quantized.v_code.transpose(1, 2).repeat_interleave(group, 1) / V8_SCALE
        tiles, width = -(-v8.shape[2] // TILE), v8.shape[-1]
    else:
        # (B, H_q, tiles, both blocks of the tile's keys, D)
        vh = nvfp4_unpack(quantized.v_code, quantized.v_sf).repeat_interleave(group, 1)
        vh = vh.permute(0, 1, 3, 4, 2)
        tiles, width = vh.shape[2], vh.shape[-1]
    q_mult = quantized.q_mult.transpose(1, 2)[..., None]
    v_scale = quantized.v_scale.repeat_interleave(group, 1)[:, :, None]

    den = qh.new_zeros((*qh.shape[:3], 1))
    out = qh.new_zeros((*qh.shape[:3], width))
    maximum = torch.full_like(den, -torch.inf)
    for tile in range(tiles):
        keys = slice(tile * TILE, (tile + 1) * TILE)
        scores = (qh @ kh[:, :, keys].transpose(-1, -2)) * q_mult
        scores = scores + quantized.k_bias[:, :, None, keys]
        newmax = _reference(maximum, scores.amax(-1, keepdim=True), quantized.pv_fp8)
        carry = (maximum - newmax).exp()
        prob = (scores - newmax).exp()
        if not quantized.pv_fp8:
            den = carry * den + prob.sum(-1, keepdim=True)
        if quantized.pv_fp8:
            # No exponential: 2^floor(u) * (1 + frac(u)) with u = log2(256 p) rounded to
            # eighths, i.e. the code 8 * (u + 15) holds the exponent and the top three
            # mantissa bits of an FP16 value. The row sum adds those values as FP16, per 16
            # keys and separately for the even and the odd keys, and then in FP32.
            code = torch.round((scores - newmax) * (8.0 / math.log(2.0)) + 8.0 * 23.0)
            code = torch.nn.functional.pad(code.clamp_min(0.0), (0, TILE - code.shape[-1]))
            exponent = torch.floor(code / 8.0)
            fraction = (code - 8.0 * exponent) / 8.0
            value = torch.where(
                exponent >= 1.0, torch.exp2(exponent - 15.0) * (1.0 + fraction), fraction * 2.0**-14
            )
            halves = value.half().unflatten(-1, (TILE // 16, 8, 2))
            block = halves[..., 0, :]
            for pair in range(1, 8):
                block = block + halves[..., pair, :]
            den = carry * den + block.float().sum((-1, -2))[..., None] / P8_SCALE
            p8 = value.to(torch.float8_e4m3fn).float()[..., : scores.shape[-1]] / P8_SCALE
            out = carry * out + p8 @ v8[:, :, keys]
        else:
            prob = torch.nn.functional.pad(prob, (0, TILE - prob.shape[-1]))
            code, sf, _ = nvfp4_pack_pair_left(prob)
            out = carry * out + nvfp4_unpack(code, sf) @ vh[:, :, tile]
        maximum = newmax
    return (out / den * v_scale).transpose(1, 2)


def _attention_fp64(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    group = q.shape[2] // k.shape[2]
    qd = q.double().transpose(1, 2)
    kd = k.double().transpose(1, 2).repeat_interleave(group, 1)
    vd = v.double().transpose(1, 2).repeat_interleave(group, 1)
    weights = (qd @ kd.transpose(-1, -2) * q.shape[-1] ** -0.5).softmax(-1)
    return (weights @ vd).transpose(1, 2)


def _inputs(kind: str, batch: int, queries: int, keys: int, heads_q: int, heads_k: int, seed: int):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    q = randn(batch, queries, heads_q, 128)
    k = randn(batch, keys, heads_k, 128)
    v = randn(batch, keys, heads_k, 128)
    if kind == "peaked":
        q = q * 3
    elif kind == "outliers":
        for x in (q, k, v):
            x[randn(*x.shape) > 2.5] *= 30
    elif kind == "dynamic_range":
        q = q * (2 * randn(batch, queries, heads_q, 1)).exp()
        k = k * (1.5 * randn(batch, keys, heads_k, 1)).exp()
        v = v * (3 * randn(batch, 1, heads_k, 128)).exp() * (2 * randn(batch, keys, 1, 1)).exp()
    elif kind == "zero_rows":
        q[:, ::3] = 0
        k[:, 1::4] = 0
        v[:, ::5] = 0
        v[..., 7] = 0
        q[..., :16] = 0
    elif kind == "offset":
        q = q + 2 * randn(batch, 1, heads_q, 128)
        k = k + 2 * randn(batch, 1, heads_k, 128)
    elif kind != "gaussian":
        raise ValueError(kind)
    return q.bfloat16(), k.bfloat16(), v.bfloat16()


def _row_error(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-20)


def _total_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-20)).item()


def _run(
    quantized: PlpaQuantized, exact_keys: int, dtype: torch.dtype, exact_score_only: bool = False
) -> torch.Tensor:
    """Kernel output for the quantized operands (the paired kernel when they are paired, its
    second version when they have unit scores)."""
    out = torch.full(quantized.q.shape, torch.nan, dtype=dtype, device=quantized.q.device)
    cute_dsl_fmha_plpa_fwd(
        plpa_pack(quantized),
        out,
        exact_keys=exact_keys,
        exact_score_only=exact_score_only,
        v2=quantized.unit_scores,
    )
    torch.cuda.synchronize()
    return out


def compare(
    kind, shape, exact_keys, seed=0, pair=False, pv_fp8=False, exact_score_only=False, v2=False
):
    """Run one case; returns the statistics the tests assert on."""
    torch.backends.cuda.matmul.allow_tf32 = False
    q, k, v = _inputs(kind, *shape, seed)
    quantized = plpa_quantize(q, k, v, pair, pv_fp8, unit_scores=v2)
    got = _run(quantized, exact_keys, torch.float32, exact_score_only)
    assert torch.isfinite(got).all()
    if pair:
        model = _model_pair(quantized)
        ambiguous = torch.zeros(model.shape[:3], dtype=torch.bool, device=model.device)
    else:
        model, ambiguous = _model(quantized, exact_keys, exact_score_only)
    exact = _attention_fp64(q, k, v)
    row_error = _row_error(got, model)
    settled = ~ambiguous
    return dict(
        rows=row_error.numel(),
        ambiguous=int(ambiguous.sum()),
        median=row_error[settled].median().item(),
        beyond_1e3=int((row_error[settled] > 1e-3).sum()),
        worst=row_error[settled].max().item(),
        total=_total_error(got[settled], model[settled]),
        kernel_vs_fp64=_total_error(got.double(), exact),
        model_vs_fp64=_total_error(model.double(), exact),
    )


SHAPES = [
    # batch, queries, keys, query heads, KV heads
    (1, 128, 128, 1, 1),
    (1, 256, 256, 1, 1),
    (1, 1, 1, 1, 1),
    (1, 5, 3, 2, 1),
    (1, 300, 200, 1, 1),
    (2, 130, 257, 4, 2),
    (1, 77, 640, 2, 2),
    (3, 257, 129, 6, 2),
    (1, 512, 1024, 4, 1),
    (2, 384, 16, 3, 3),
]
KINDS = ["gaussian", "peaked", "outliers", "dynamic_range", "zero_rows", "offset"]


@pytest.mark.parametrize("exact_keys", [0, 1, 2])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_kernel_matches_model_shapes(shape, exact_keys) -> None:
    _require_blackwell()
    _assert_matches("gaussian", shape, exact_keys)


@pytest.mark.parametrize("exact_keys", [0, 1, 2])
@pytest.mark.parametrize("kind", KINDS[1:])
def test_kernel_matches_model_inputs(kind, exact_keys) -> None:
    _require_blackwell()
    _assert_matches(kind, (2, 200, 330, 4, 2), exact_keys)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_paired_kernel_matches_model_shapes(shape) -> None:
    _require_blackwell()
    _assert_matches("gaussian", shape, 0, pair=True)


@pytest.mark.parametrize("kind", KINDS[1:])
def test_paired_kernel_matches_model_inputs(kind) -> None:
    _require_blackwell()
    _assert_matches(kind, (2, 200, 330, 4, 2), 0, pair=True)


@pytest.mark.parametrize("exact_keys", [0, 1])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_fp8_pv_kernel_matches_model_shapes(shape, exact_keys) -> None:
    _require_blackwell()
    _assert_matches("gaussian", shape, exact_keys, pv_fp8=True)


@pytest.mark.parametrize("exact_keys", [0, 1])
@pytest.mark.parametrize("kind", KINDS[1:])
def test_fp8_pv_kernel_matches_model_inputs(kind, exact_keys) -> None:
    _require_blackwell()
    _assert_matches(kind, (2, 200, 330, 4, 2), exact_keys, pv_fp8=True)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_paired_fp8_pv_kernel_matches_model_shapes(shape) -> None:
    _require_blackwell()
    _assert_matches("gaussian", shape, 0, pair=True, pv_fp8=True)


@pytest.mark.parametrize("kind", KINDS[1:])
def test_paired_fp8_pv_kernel_matches_model_inputs(kind) -> None:
    _require_blackwell()
    _assert_matches(kind, (2, 200, 330, 4, 2), 0, pair=True, pv_fp8=True)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_second_version_matches_model_shapes(shape) -> None:
    _require_blackwell()
    _assert_matches("gaussian", shape, 0, pair=True, pv_fp8=True, v2=True)


@pytest.mark.parametrize("kind", KINDS[1:])
def test_second_version_matches_model_inputs(kind) -> None:
    _require_blackwell()
    _assert_matches(kind, (2, 200, 330, 4, 2), 0, pair=True, pv_fp8=True, v2=True)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_exact_score_only_kernel_matches_model_shapes(shape) -> None:
    _require_blackwell()
    _assert_matches("gaussian", shape, 1, pv_fp8=True, exact_score_only=True)


@pytest.mark.parametrize("kind", KINDS[1:])
def test_exact_score_only_kernel_matches_model_inputs(kind) -> None:
    _require_blackwell()
    _assert_matches(kind, (2, 200, 330, 4, 2), 1, pv_fp8=True, exact_score_only=True)


def _assert_matches(
    kind, shape, exact_keys, pair=False, pv_fp8=False, exact_score_only=False, v2=False
) -> None:
    stats = compare(
        kind,
        shape,
        exact_keys,
        pair=pair,
        pv_fp8=pv_fp8,
        exact_score_only=exact_score_only,
        v2=v2,
    )
    # The kernel takes its probabilities in FP16 with an approximate exp2, which the FP32
    # model does not reproduce code for code: a row differs from the model by code steps of
    # single keys, and is as close to exact attention as the model.
    assert stats["median"] < 2e-2, stats
    assert stats["worst"] < 0.25, stats
    assert stats["ambiguous"] <= 0.02 * stats["rows"] + 1, stats
    assert stats["kernel_vs_fp64"] < 1.02 * stats["model_vs_fp64"] + 1e-3, stats


@pytest.mark.parametrize("exact_keys", [0, 1])
def test_bf16_output_is_rounded_fp32_output(exact_keys) -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 2, 300, 200, 4, 2, seed=1)
    quantized = plpa_quantize(q, k, v)
    wide = _run(quantized, exact_keys, torch.float32)
    narrow = _run(quantized, exact_keys, torch.bfloat16)
    assert torch.equal(narrow, wide.bfloat16())


def test_paired_bf16_output_is_rounded_fp32_output() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 2, 300, 200, 4, 2, seed=1)
    quantized = plpa_quantize(q, k, v, pair=True)
    wide = _run(quantized, 0, torch.float32)
    narrow = _run(quantized, 0, torch.bfloat16)
    assert torch.equal(narrow, wide.bfloat16())


def test_pairing_reduces_error() -> None:
    _require_blackwell()
    shape = (1, 256, 512, 2, 1)
    single = compare("peaked", shape, 0)["kernel_vs_fp64"]
    paired = compare("peaked", shape, 0, pair=True)["kernel_vs_fp64"]
    assert paired < 0.6 * single, (single, paired)


def test_paired_kernel_rejects_exact_keys() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 1, 1, seed=2)
    inputs = plpa_pack(plpa_quantize(q, k, v, pair=True))
    out = torch.empty_like(q)
    with pytest.raises(ValueError):
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=1)


def test_exact_keys_reduce_error() -> None:
    _require_blackwell()
    errors = [compare("peaked", (1, 256, 512, 2, 1), n)["kernel_vs_fp64"] for n in (0, 1, 2)]
    assert errors[0] > errors[1] > errors[2], errors


@pytest.mark.parametrize(
    "pair, pv_fp8, exact_keys, exact_score_only",
    [
        (False, False, 0, False),
        (False, True, 0, False),
        (True, True, 0, False),
        (False, False, 1, False),
        (False, True, 1, False),
        (False, True, 1, True),
    ],
)
def test_repeated_launches_give_identical_output(
    pair, pv_fp8, exact_keys, exact_score_only
) -> None:
    """Enough work tiles (query heads times 256-row blocks, the last one partial) that every
    CTA of the persistent kernel runs several of them, with a different KV head each time."""
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 1100, 200, 64, 8, seed=3)
    inputs = plpa_pack(plpa_quantize(q, k, v, pair=pair, pv_fp8=pv_fp8))
    outputs = []
    for _ in range(3):
        out = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(
            inputs, out, exact_keys=exact_keys, exact_score_only=exact_score_only
        )
        torch.cuda.synchronize()
        outputs.append(out)
    assert torch.equal(outputs[0], outputs[1]) and torch.equal(outputs[0], outputs[2])


@pytest.mark.parametrize("shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1)])
def test_second_version_is_as_accurate_as_the_first(shape) -> None:
    _require_blackwell()
    batch, queries, keys, heads_q, heads_k = shape
    q, k, v = _inputs("gaussian", batch, queries, keys, heads_q, heads_k, seed=4)
    exact = _attention_fp64(q, k, v)
    first = _run(plpa_quantize(q, k, v, pair=True, pv_fp8=True), 0, torch.bfloat16)
    unit = plpa_quantize(q, k, v, pair=True, pv_fp8=True, unit_scores=True)
    second = _run(unit, 0, torch.bfloat16)
    assert torch.equal(second, _run(unit, 0, torch.bfloat16))
    first_error = _total_error(first.double(), exact)
    assert _total_error(second.double(), exact) < 1.05 * first_error + 1e-3
    assert _total_error(second.double(), first.double()) < 2.0 * first_error + 1e-3


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 257, 129, 6, 2), (1, 5, 3, 2, 1)]
)
@pytest.mark.parametrize("kind,slack", [("gaussian", 1.15), ("peaked", 1.15), ("offset", 1.6)])
def test_key_bias_in_values_is_as_accurate(shape, kind, slack) -> None:
    """Without the bias product the kernel is about as close to FP64 attention as with it.

    The queries are then centered per group of query heads, not per head: with the "offset"
    inputs, whose query heads each have a mean of their own, the error grows by up to half."""
    _require_blackwell()
    batch, queries, keys, heads_q, heads_k = shape
    q, k, v = _inputs(kind, batch, queries, keys, heads_q, heads_k, seed=7)
    exact = _attention_fp64(q, k, v)
    outputs = []
    for bias_in_values in (False, True):
        inputs = plpa_produce(q, k, v, True, True, unit_scores=True, bias_in_values=bias_in_values)
        out = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True)
        torch.cuda.synchronize()
        again = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(inputs, again, exact_keys=0, v2=True)
        torch.cuda.synchronize()
        assert torch.equal(out, again)
        outputs.append(out)
    assert torch.isfinite(outputs[1].float()).all()
    with_product = _total_error(outputs[0].double(), exact)
    assert _total_error(outputs[1].double(), exact) < slack * with_product + 1e-3


@pytest.mark.parametrize("shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 257, 129, 6, 2)])
def test_key_bias_in_values_keeps_every_key_with_a_wide_key_bias(shape) -> None:
    """With the "dynamic_range" inputs the bias of a KV head's keys would span hundreds of
    units of the exponent: the queries are centered less, every key keeps a weight factor
    whose first digit is a normal E4M3 number, and the output is finite and no further from
    FP64 attention than with the bias product."""
    _require_blackwell()
    batch, queries, keys, heads_q, heads_k = shape
    q, k, v = _inputs("dynamic_range", batch, queries, keys, heads_q, heads_k, seed=7)
    exact = _attention_fp64(q, k, v)
    quantized = plpa_quantize(q, k, v, True, True, unit_scores=True, bias_in_values=True)
    assert quantized.key_digits[..., 0].min().item() >= 2.0**-6
    errors = []
    for inputs in (plpa_produce(q, k, v, True, True, unit_scores=True), plpa_pack(quantized)):
        out = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True)
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all()
        errors.append(_total_error(out.double(), exact))
    assert errors[1] < errors[0]


# Odd numbers of 256-row query tiles times query heads per KV head run the third version without
# sharing K/V tiles between the two CTAs of a cluster; (1, 1100, 200, 63, 21) gives several
# work tiles per CTA that way.
THIRD_VERSION_SHAPES = SHAPES + [(1, 1100, 200, 64, 8), (1, 1100, 200, 63, 21), (2, 600, 300, 9, 3)]


def _second_and_third(kind, shape, seed):
    """FP64 attention and the FP32 outputs of the second and third versions on the same
    operands (balanced, key bias in the values), the third launched twice."""
    torch.backends.cuda.matmul.allow_tf32 = False
    q, k, v = _inputs(kind, *shape, seed)
    inputs = plpa_pack_v3(
        plpa_produce(q, k, v, True, True, unit_scores=True, bias_in_values=True, balanced=True)
    )
    outputs = []
    for v3 in (False, True, True):
        out = torch.full(q.shape, torch.nan, dtype=torch.float32, device=q.device)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True, v3=v3)
        torch.cuda.synchronize()
        outputs.append(out)
    return _attention_fp64(q, k, v), *outputs


@pytest.mark.parametrize("shape", THIRD_VERSION_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_third_version_is_as_accurate_as_the_second_shapes(shape) -> None:
    """The third version rounds the weights to their codes differently and drops weights far
    below the row's largest: about as close to FP64 attention, close to the second version."""
    _require_blackwell()
    exact, second, third, again = _second_and_third("gaussian", shape, seed=8)
    assert torch.isfinite(third).all()
    assert torch.equal(third, again)
    second_error = _total_error(second.double(), exact)
    assert _total_error(third.double(), exact) < 1.05 * second_error + 1e-3
    # The two versions round the weights differently: their outputs differ by less than
    # either's error.
    assert _total_error(third, second) < 0.85 * second_error + 1e-3


@pytest.mark.parametrize("kind", KINDS[1:])
def test_third_version_is_as_accurate_as_the_second_inputs(kind) -> None:
    _require_blackwell()
    exact, second, third, again = _second_and_third(kind, (2, 300, 520, 4, 2), seed=9)
    assert torch.isfinite(third).all()
    assert torch.equal(third, again)
    second_error = _total_error(second.double(), exact)
    assert _total_error(third.double(), exact) < 1.05 * second_error + 1e-3


@pytest.mark.parametrize("keys", [512, 8192])
def test_third_version_preserves_weight_after_an_early_score_peak(keys) -> None:
    """A zero query attends uniformly even when group centering gives the first tile high scores."""
    _require_blackwell()
    q = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    q[:, :, 1] = 2.0
    k = q.new_zeros((1, keys, 1, 128))
    k[:, :TILE] = -2.0
    v = torch.ones_like(k)
    v[:, :TILE] = 0.0

    inputs = plpa_prepare(q, k, v, bias_in_values=True, v3=True)
    out = torch.empty_like(q)
    cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True, v3=True)

    # For the zero query the exact output is the fraction of values equal to one.
    expected = 1 - TILE / keys
    uniform_head = out[:, :, 0]
    torch.testing.assert_close(
        uniform_head, torch.full_like(uniform_head, expected), atol=0.01, rtol=0
    )


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)]
)
def test_third_version_on_prepared_inputs(shape) -> None:
    """The GPU preparation with `v3` gives the operands of the Torch producer repacked: the
    third version's output on them is as close as the second version's."""
    _require_blackwell()
    q, k, v = _inputs("gaussian", *shape, seed=10)
    got = plpa_prepare(q, k, v, bias_in_values=True, v3=True)
    want = plpa_pack_v3(
        plpa_produce(q, k, v, True, True, unit_scores=True, bias_in_values=True, balanced=True)
    )
    torch.cuda.synchronize()
    outputs = []
    for inputs in (got, want):
        out = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True, v3=True)
        torch.cuda.synchronize()
        outputs.append(out.float())
    assert torch.isfinite(outputs[0]).all()
    assert _differing(outputs[0], outputs[1]) < 2e-2
    assert (outputs[0] - outputs[1]).abs().max().item() <= 0.05 * outputs[1].abs().max().item()


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (3, 257, 129, 6, 2)]
)
def test_third_version_bf16_output_is_rounded_fp32_output(shape) -> None:
    """The BF16 output goes through a shared-memory stage of the output rows; every row,
    including those of a partial last query tile, is the FP32 output rounded to BF16, and no
    row past the last query is written."""
    _require_blackwell()
    q, k, v = _inputs("gaussian", *shape, seed=11)
    inputs = plpa_pack_v3(
        plpa_produce(q, k, v, True, True, unit_scores=True, bias_in_values=True, balanced=True)
    )
    wide = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    cute_dsl_fmha_plpa_fwd(inputs, wide, exact_keys=0, v2=True, v3=True)
    batch, queries = q.shape[:2]
    # One batch: rows behind the output in the same buffer must keep their value.
    rows = queries + (300 if batch == 1 else 0)
    buffer = torch.full((batch, rows, *q.shape[2:]), 7.0, dtype=q.dtype, device=q.device)
    narrow = buffer[:, :queries]
    cute_dsl_fmha_plpa_fwd(inputs, narrow, exact_keys=0, v2=True, v3=True)
    torch.cuda.synchronize()
    assert torch.equal(narrow, wide.bfloat16())
    assert (buffer[:, queries:] == 7.0).all()


def test_third_version_needs_repacked_inputs() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 2, 1, seed=2)
    out = torch.empty_like(q)
    inputs = plpa_produce(q, k, v, True, True, unit_scores=True, bias_in_values=True)
    with pytest.raises(ValueError):
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True, v3=True)
    with pytest.raises(ValueError):
        plpa_pack_v3(plpa_produce(q, k, v, True, True, unit_scores=True))
    with pytest.raises(ValueError):
        plpa_pack_v3(inputs)
    with pytest.raises(ValueError):
        plpa_prepare(q, k, v, v3=True)
    # The third version's preparation is always the balanced one.
    assert plpa_prepare(q, k, v, True, v3=True, balanced=False).balanced


def test_key_bias_in_values_needs_the_second_version() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 2, 1, seed=2)
    with pytest.raises(ValueError):
        plpa_quantize(q, k, v, pair=True, pv_fp8=True, bias_in_values=True)
    with pytest.raises(ValueError):
        plpa_quantize(q, k, v, pair=True, unit_scores=True, bias_in_values=True)


def test_versions_reject_each_others_inputs() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 1, 1, seed=2)
    out = torch.empty_like(q)
    for unit_scores in (False, True):
        inputs = plpa_pack(plpa_quantize(q, k, v, pair=True, pv_fp8=True, unit_scores=unit_scores))
        with pytest.raises(ValueError):
            cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=not unit_scores)


_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _code_values(packed: torch.Tensor) -> torch.Tensor:
    """E2M1 values of packed codes; a zero has one value whatever its sign bit."""
    values = packed.new_tensor(_E2M1_VALUES, dtype=torch.float32)
    return torch.stack((values[(packed & 15).long()], values[(packed >> 4).long()]), -1)


def _differing(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.reshape(-1) != b.reshape(-1)).float().mean().item()


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)]
)
def test_prepare_kernels_match_the_torch_producer(shape) -> None:
    """The kernels differ from the Torch producer only through the order in which the means
    are summed, which moves a few values across a rounding boundary."""
    _require_blackwell()
    batch, queries, keys, heads_q, heads_k = shape
    q, k, v = _inputs("gaussian", batch, queries, keys, heads_q, heads_k, seed=5)
    want = plpa_produce(q, k, v, True, True, unit_scores=True)
    got = plpa_prepare(q, k, v)
    torch.cuda.synchronize()
    assert got.pair and got.pv_fp8 and got.unit_scores
    assert _differing(_code_values(got.q4), _code_values(want.q4)) < 1e-3
    assert _differing(_code_values(got.k4), _code_values(want.k4)) < 1e-3
    assert _differing(got.q_sf, want.q_sf) < 1e-3
    assert _differing(got.k_sf, want.k_sf) < 1e-3
    assert _differing(got.v4, want.v4) < 1e-3
    assert _differing(got.q_mult, want.q_mult) < 1e-2
    assert (got.q_mult - want.q_mult).abs().max().item() <= 0.02 * want.q_mult.abs().max().item()
    torch.testing.assert_close(got.v_scale, want.v_scale, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(
        got.q_seed.float()[..., 0] + got.q_seed.float()[..., 2],
        want.q_seed.float()[..., 0] + want.q_seed.float()[..., 2],
        rtol=2e-2,
        atol=0.0,
    )
    bias, want_bias = (x.k_bias16.float()[..., 0] + x.k_bias16.float()[..., 1] for x in (got, want))
    torch.testing.assert_close(bias[:, :, :keys], want_bias[:, :, :keys], rtol=0.0, atol=1e-5)
    assert torch.equal(
        got.k_bias16[:, :, keys:].view(torch.int16), want.k_bias16[:, :, keys:].view(torch.int16)
    )
    outputs = []
    for inputs in (got, want):
        out = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True)
        torch.cuda.synchronize()
        outputs.append(out.float())
    assert torch.isfinite(outputs[0]).all()
    assert _differing(outputs[0], outputs[1]) < 2e-2
    assert (outputs[0] - outputs[1]).abs().max().item() <= 0.05 * outputs[1].abs().max().item()


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)]
)
@pytest.mark.parametrize("kind", ["gaussian", "dynamic_range"])
@pytest.mark.parametrize("balanced", [False, True])
def test_prepare_kernels_with_key_bias_in_values_match_the_torch_producer(
    shape, kind, balanced
) -> None:
    """Same as above for the operands that carry the key bias in the values; the value scale
    also differs in its last bits through the exponential of the key bias. With the
    "dynamic_range" inputs the queries are centered less to bound the span of the key bias.
    With `balanced` the pair transforms also differ in their last bits."""
    _require_blackwell()
    batch, queries, keys, heads_q, heads_k = shape
    q, k, v = _inputs(kind, batch, queries, keys, heads_q, heads_k, seed=5)
    want = plpa_produce(
        q, k, v, True, True, unit_scores=True, bias_in_values=True, balanced=balanced
    )
    got = plpa_prepare(q, k, v, bias_in_values=True, balanced=balanced)
    torch.cuda.synchronize()
    assert got.pair and got.pv_fp8 and got.unit_scores and got.bias_in_values
    assert got.v4.shape == want.v4.shape
    assert _differing(_code_values(got.q4), _code_values(want.q4)) < 1e-3
    assert _differing(got.q_sf, want.q_sf) < 1e-3
    if keys > 1:
        # A single key is its own mean: what is left of it is rounding noise in both.
        assert _differing(_code_values(got.k4), _code_values(want.k4)) < 1e-3
        assert _differing(got.k_sf, want.k_sf) < 1e-3
    assert _differing(got.v4, want.v4) < 1e-3
    assert _differing(got.q_mult, want.q_mult) < 1e-2
    assert (got.q_mult - want.q_mult).abs().max().item() <= 0.02 * want.q_mult.abs().max().item()
    # The centers come from rotated statistics with about 16 bits per rotation coefficient,
    # and the value scale goes through the exponential of the key bias they set.
    torch.testing.assert_close(got.v_scale, want.v_scale, rtol=1e-4, atol=0.0)
    outputs = []
    for inputs in (got, want):
        out = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True)
        torch.cuda.synchronize()
        outputs.append(out.float())
    assert torch.isfinite(outputs[0]).all()
    assert _differing(outputs[0], outputs[1]) < 2e-2
    assert (outputs[0] - outputs[1]).abs().max().item() <= 0.05 * outputs[1].abs().max().item()


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)]
)
@pytest.mark.parametrize("kind,slack", [("gaussian", 1.1), ("peaked", 1.1), ("offset", 1.1)])
def test_balanced_operands_are_about_as_accurate(shape, kind, slack) -> None:
    """Balancing the channel pairs, reordering the channels and fitting the query scales keep
    the third version about as close to FP64 attention as the second version on the stock
    operands, on random inputs (balancing is meant for real activations, whose adjacent
    channels differ in spread)."""
    _require_blackwell()
    q, k, v = _inputs(kind, *shape, seed=12)
    exact = _attention_fp64(q, k, v)
    errors = []
    for v3 in (False, True):
        inputs = plpa_prepare(q, k, v, bias_in_values=True, v3=v3)
        assert inputs.balanced == v3
        out = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True, v3=v3)
        torch.cuda.synchronize()
        assert torch.isfinite(out.float()).all()
        errors.append(_total_error(out.double(), exact))
    assert errors[1] < slack * errors[0] + 1e-3


def test_balanced_operands_need_the_key_bias_in_the_values() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 2, 1, seed=2)
    with pytest.raises(ValueError):
        plpa_quantize(q, k, v, True, True, unit_scores=True, balanced=True)
    with pytest.raises(ValueError):
        plpa_prepare(q, k, v, balanced=True)


def test_prepare_kernels_with_key_bias_in_values_are_repeatable() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 1100, 200, 64, 8, seed=6)
    first, second = (plpa_prepare(q, k, v, bias_in_values=True) for _ in range(2))
    torch.cuda.synchronize()
    for name in ("q4", "q_sf", "k4", "k_sf", "v4", "q_mult", "v_scale"):
        assert torch.equal(getattr(first, name), getattr(second, name)), name


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1100, 200, 64, 8),
        (2, 300, 520, 4, 2),
        (1, 70, 1, 2, 1),
        (1, 257, 129, 6, 2),
        (1, 384, 2048, 8, 8),
    ],
)
@pytest.mark.parametrize("kind", ["gaussian", "dynamic_range"])
def test_prepare_writes_the_slots_of_the_third_version(shape, kind) -> None:
    """With `v3` the preparation writes K and V straight into the slots of the third version:
    the bytes that repacking the balanced operands gives."""
    _require_blackwell()
    q, k, v = _inputs(kind, *shape, seed=13)
    want = plpa_pack_v3(plpa_prepare(q, k, v, bias_in_values=True, balanced=True))
    got = plpa_prepare(q, k, v, bias_in_values=True, v3=True)
    torch.cuda.synchronize()
    for name in ("q4", "q_sf", "q_mult", "v_scale", "packed_kv", "kv_bound"):
        assert torch.equal(getattr(got, name), getattr(want, name)), name
    for name in ("k4", "k_sf", "v4"):
        assert getattr(got, name).numel() == 1, name
    out = torch.empty_like(q)
    with pytest.raises(ValueError):
        cute_dsl_fmha_plpa_fwd(got, out, exact_keys=0, v2=True)


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)]
)
def test_prepare_packs_queries_on_tensor_cores(shape, monkeypatch) -> None:
    """Large problems pack the queries with the rotation on the tensor cores, whose
    coefficients are rounded to two BF16 values each: the same operands as from the kernel
    that rotates on the CUDA cores, up to rare changes of a code or a scale."""
    _require_blackwell()
    from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import fmha_plpa

    q, k, v = _inputs("gaussian", *shape, seed=12)
    want = plpa_prepare(q, k, v, bias_in_values=True, v3=True)
    torch.cuda.synchronize()
    monkeypatch.setattr(fmha_plpa, "QUERY_PACK_MIN_TILES", 0)
    got, again = (plpa_prepare(q, k, v, bias_in_values=True, v3=True) for _ in range(2))
    torch.cuda.synchronize()
    for name in ("q4", "q_sf", "q_mult"):
        assert torch.equal(getattr(got, name), getattr(again, name)), name
    for name in ("v_scale", "packed_kv", "kv_bound"):
        assert torch.equal(getattr(got, name), getattr(want, name)), name
    assert _differing(_code_values(got.q4), _code_values(want.q4)) < 1e-3
    queries = shape[1]
    tiles = -(-queries // 128)
    # The scales of the rows of each head, tile by tile; rows past the last one are zero.
    assert _differing(got.q_sf, want.q_sf) < 1e-3
    assert got.q_sf.view(shape[0], shape[3], tiles, -1).shape[-1] == 2048
    assert _differing(got.q_mult, want.q_mult) < 1e-2
    outputs = []
    for inputs in (got, want):
        out = torch.empty_like(q)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True, v3=True)
        torch.cuda.synchronize()
        outputs.append(out.float())
    assert torch.isfinite(outputs[0]).all()
    assert _differing(outputs[0], outputs[1]) < 2e-2


@pytest.mark.parametrize(
    "shape",
    [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)],
    ids=lambda s: "x".join(map(str, s)),
)
@pytest.mark.parametrize("producer", ["prepare", "pack"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_wide_score_product_gives_identical_output(shape, producer, dtype, monkeypatch) -> None:
    """On sm_103 large problems run the third version with the 96-channel score product on
    K codes stored as 128-byte swizzled rows: the same output, bit for bit."""
    _require_blackwell()
    from tensorrt_llm._torch.visual_gen.attention.backends.cute_dsl import fmha_plpa

    if fmha_plpa._get_gpu_arch(torch.device("cuda")) != fmha_plpa.WIDE_QK_ARCH:
        pytest.skip("The 96-channel score product requires sm_103.")
    q, k, v = _inputs("gaussian", *shape, seed=14)

    def run():
        if producer == "prepare":
            inputs = plpa_prepare(q, k, v, bias_in_values=True, v3=True)
        else:
            inputs = plpa_pack_v3(
                plpa_produce(
                    q, k, v, True, True, unit_scores=True, bias_in_values=True, balanced=True
                )
            )
        out = torch.full(q.shape, torch.nan, dtype=dtype, device=q.device)
        cute_dsl_fmha_plpa_fwd(inputs, out, exact_keys=0, v2=True, v3=True)
        torch.cuda.synchronize()
        return inputs, out

    narrow_inputs, narrow = run()
    monkeypatch.setattr(fmha_plpa, "WIDE_QK_MIN_WORK", 0.0)
    wide_inputs, wide = run()
    assert not narrow_inputs.wide_qk and wide_inputs.wide_qk
    assert torch.equal(wide_inputs.kv_bound, narrow_inputs.kv_bound)
    assert torch.isfinite(wide.float()).all()
    assert torch.equal(wide, narrow)


def test_prepare_kernels_are_repeatable() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 1100, 200, 64, 8, seed=6)
    first, second = plpa_prepare(q, k, v), plpa_prepare(q, k, v)
    torch.cuda.synchronize()
    for name in ("q4", "q_sf", "k4", "k_sf", "v4", "q_mult", "v_scale"):
        assert torch.equal(getattr(first, name), getattr(second, name)), name
    assert torch.equal(first.q_seed.view(torch.int16), second.q_seed.view(torch.int16))
    assert torch.equal(first.k_bias16.view(torch.int16), second.k_bias16.view(torch.int16))


def test_prepare_rejects_other_inputs() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 2, 1, seed=2)
    with pytest.raises(ValueError):
        plpa_prepare(q.float(), k, v)
    with pytest.raises(ValueError):
        plpa_prepare(q, k, v[:, :60])
    with pytest.raises(ValueError):
        plpa_prepare(q[:, :, :1], k.repeat(1, 1, 2, 1), v.repeat(1, 1, 2, 1))


def test_unit_scores_need_pairing() -> None:
    q, k, v = _inputs("gaussian", 1, 130, 70, 1, 1, seed=2)
    with pytest.raises(ValueError):
        plpa_quantize(q, k, v, pv_fp8=True, unit_scores=True)


def test_output_rows_beyond_the_problem_are_untouched() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 1, 1, seed=2)
    inputs = plpa_pack(plpa_quantize(q, k, v))
    guard = torch.full((3, 130, 1, 128), -7.0, dtype=torch.bfloat16, device="cuda")
    cute_dsl_fmha_plpa_fwd(inputs, guard[1:2], exact_keys=1)
    torch.cuda.synchronize()
    assert (guard[0] == -7).all() and (guard[2] == -7).all()
    assert torch.isfinite(guard[1].float()).all()

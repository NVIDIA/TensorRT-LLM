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
"""PLP attention on NVFP4 queries and keys: the CuTe DSL kernels against FP32 attention on the
same BF16 operands, and on operands from the GPU preparation and from its Torch reference."""

import math

import pytest
import torch

from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp.nvfp4 import (
    TILE,
    cute_dsl_fmha_plp_fwd,
    cute_dsl_fmha_plp_nvfp4_fwd,
    plp_prepare,
    plp_produce,
    plp_repack,
)


def _require_blackwell() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CuTe DSL kernels.")
    major, minor = torch.cuda.get_device_capability()
    if f"sm_{major}{minor}a" not in ("sm_100a", "sm_103a"):
        pytest.skip("The PLP attention kernel requires a Blackwell GPU.")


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


# Odd numbers of 256-row query tiles times query heads per KV head run the kernel without
# sharing K/V tiles between the two CTAs of a cluster; (1, 1100, 200, 63, 21) gives several
# work tiles per CTA that way.
KERNEL_SHAPES = SHAPES + [(1, 1100, 200, 64, 8), (1, 1100, 200, 63, 21), (2, 600, 300, 9, 3)]


def _error(kind: str, shape: tuple[int, int, int, int, int], seed: int = 5) -> float:
    """Relative L2 error of the BF16 output of the kernel against FP32 attention on the same
    BF16 operands; infinite when an output value is not finite."""
    torch.backends.cuda.matmul.allow_tf32 = False
    q, k, v = _inputs(kind, *shape, seed=seed)
    out = torch.empty_like(q)
    cute_dsl_fmha_plp_nvfp4_fwd(q, k, v, out)
    torch.cuda.synchronize()
    group = q.shape[2] // k.shape[2]
    keys = k.float().transpose(1, 2).repeat_interleave(group, 1)
    values = v.float().transpose(1, 2).repeat_interleave(group, 1)
    scores = q.float().transpose(1, 2) @ keys.transpose(-1, -2) / math.sqrt(q.shape[-1])
    want = (scores.softmax(-1) @ values).transpose(1, 2)
    got = out.float()
    if not torch.isfinite(got).all():
        return math.inf
    return ((got - want).norm() / want.norm().clamp_min(1e-20)).item()


# Largest relative L2 error of the whole output against FP32 attention.
ERROR_BOUNDS = {
    "gaussian": 0.07,
    "peaked": 0.1,
    "outliers": 0.16,
    "dynamic_range": 0.33,
    "zero_rows": 0.065,
    "offset": 0.08,
}


# A batch of more than one entry needs queries x query heads to be a multiple of four:
# (3, 257, 129, 6, 2) runs here as one batch entry.
ACCURACY_SHAPES = [
    (1, *shape[1:]) if shape == (3, 257, 129, 6, 2) else shape for shape in KERNEL_SHAPES
]


@pytest.mark.parametrize("shape", ACCURACY_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_kernel_matches_fp32_shapes(shape) -> None:
    _require_blackwell()
    assert _error("gaussian", shape) <= ERROR_BOUNDS["gaussian"]


@pytest.mark.parametrize("kind", KINDS[1:])
def test_kernel_matches_fp32_inputs(kind) -> None:
    _require_blackwell()
    assert _error(kind, (2, 300, 520, 4, 2)) <= ERROR_BOUNDS[kind]


@pytest.mark.parametrize("shape", [(3, 257, 129, 6, 2), (2, 255, 129, 2, 1), (2, 130, 129, 3, 1)])
def test_refuses_a_batch_of_rows_not_a_multiple_of_four(shape) -> None:
    """A batch of more than one entry whose queries x query heads is not a multiple of 4 raises
    and names the numbers; one batch entry of the same rows runs."""
    _require_blackwell()
    q, k, v = _inputs("gaussian", *shape, seed=5)
    out = torch.empty_like(q)
    message = f"batch of {shape[0]} needs .* multiple of 4, got {shape[1]} x {shape[3]}"
    with pytest.raises(NotImplementedError, match=message):
        cute_dsl_fmha_plp_nvfp4_fwd(q, k, v, out)
    cute_dsl_fmha_plp_nvfp4_fwd(q[:1], k[:1], v[:1], out[:1])
    torch.cuda.synchronize()
    assert torch.isfinite(out[:1].float()).all()


def _launch_twice(kind, shape, seed):
    """The FP32 outputs of two launches of the kernel on the operands of the Torch producer."""
    torch.backends.cuda.matmul.allow_tf32 = False
    q, k, v = _inputs(kind, *shape, seed)
    inputs = plp_repack(plp_produce(q, k, v))
    outputs = []
    for _ in range(2):
        out = torch.full(q.shape, torch.nan, dtype=torch.float32, device=q.device)
        cute_dsl_fmha_plp_fwd(inputs, out)
        torch.cuda.synchronize()
        outputs.append(out)
    return outputs


@pytest.mark.parametrize("shape", KERNEL_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_output_is_finite_and_repeatable_shapes(shape) -> None:
    """Every output value is finite, and a second launch gives the same bits."""
    _require_blackwell()
    first, again = _launch_twice("gaussian", shape, seed=8)
    assert torch.isfinite(first).all()
    assert torch.equal(first, again)


@pytest.mark.parametrize("kind", KINDS[1:])
def test_output_is_finite_and_repeatable_inputs(kind) -> None:
    _require_blackwell()
    first, again = _launch_twice(kind, (2, 300, 520, 4, 2), seed=9)
    assert torch.isfinite(first).all()
    assert torch.equal(first, again)


@pytest.mark.parametrize("keys", [512, 8192])
def test_kernel_preserves_probability_after_an_early_score_peak(keys) -> None:
    """A zero query attends uniformly even when group centering gives the first tile high scores."""
    _require_blackwell()
    q = torch.zeros((1, 128, 2, 128), device="cuda", dtype=torch.bfloat16)
    q[:, :, 1] = 2.0
    k = q.new_zeros((1, keys, 1, 128))
    k[:, :TILE] = -2.0
    v = torch.ones_like(k)
    v[:, :TILE] = 0.0

    inputs = plp_prepare(q, k, v)
    out = torch.empty_like(q)
    cute_dsl_fmha_plp_fwd(inputs, out)

    # For the zero query the exact output is the fraction of values equal to one.
    expected = 1 - TILE / keys
    uniform_head = out[:, :, 0]
    torch.testing.assert_close(
        uniform_head, torch.full_like(uniform_head, expected), atol=0.01, rtol=0
    )


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)]
)
def test_kernel_on_prepared_inputs(shape) -> None:
    """The GPU preparation gives the operands of the Torch producer repacked: the outputs of
    the kernel on the two differ in few values, and by little."""
    _require_blackwell()
    q, k, v = _inputs("gaussian", *shape, seed=10)
    got = plp_prepare(q, k, v)
    want = plp_repack(plp_produce(q, k, v))
    torch.cuda.synchronize()
    outputs = []
    for inputs in (got, want):
        out = torch.empty_like(q)
        cute_dsl_fmha_plp_fwd(inputs, out)
        torch.cuda.synchronize()
        outputs.append(out.float())
    assert torch.isfinite(outputs[0]).all()
    assert _differing(outputs[0], outputs[1]) < 2e-2
    assert (outputs[0] - outputs[1]).abs().max().item() <= 0.05 * outputs[1].abs().max().item()


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (3, 257, 129, 6, 2)]
)
def test_bf16_output_is_rounded_fp32_output(shape) -> None:
    """The BF16 output goes through a shared-memory stage of the output rows; every row,
    including those of a partial last query tile, is the FP32 output rounded to BF16, and no
    row past the last query is written."""
    _require_blackwell()
    q, k, v = _inputs("gaussian", *shape, seed=11)
    inputs = plp_repack(plp_produce(q, k, v))
    wide = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    cute_dsl_fmha_plp_fwd(inputs, wide)
    batch, queries = q.shape[:2]
    # One batch: rows behind the output in the same buffer must keep their value.
    rows = queries + (300 if batch == 1 else 0)
    buffer = torch.full((batch, rows, *q.shape[2:]), 7.0, dtype=q.dtype, device=q.device)
    narrow = buffer[:, :queries]
    cute_dsl_fmha_plp_fwd(inputs, narrow)
    torch.cuda.synchronize()
    assert torch.equal(narrow, wide.bfloat16())
    assert (buffer[:, queries:] == 7.0).all()


def test_kernel_needs_repacked_inputs() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 2, 1, seed=2)
    out = torch.empty_like(q)
    with pytest.raises(ValueError):
        cute_dsl_fmha_plp_fwd(plp_produce(q, k, v), out)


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
@pytest.mark.parametrize("kind", ["gaussian", "dynamic_range"])
def test_prepare_kernels_match_the_torch_producer(shape, kind) -> None:
    """The kernels differ from the Torch producer only through the order in which the
    statistics are summed, which moves a few values across a rounding boundary; the pair
    transforms differ in their last bits, and so does the value scale, through the exponential
    of the key bias. With the "dynamic_range" inputs the queries are centered less to bound the
    span of the key bias."""
    _require_blackwell()
    batch, queries, keys, heads_q, heads_k = shape
    q, k, v = _inputs(kind, batch, queries, keys, heads_q, heads_k, seed=5)
    want = plp_produce(q, k, v)
    got = plp_prepare(q, k, v, packed=False)
    torch.cuda.synchronize()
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


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)]
)
@pytest.mark.parametrize("kind", ["gaussian", "peaked", "offset"])
def test_prepared_inputs_give_finite_output(shape, kind) -> None:
    """The output of the kernel on the operands of the GPU preparation is finite."""
    _require_blackwell()
    q, k, v = _inputs(kind, *shape, seed=12)
    inputs = plp_prepare(q, k, v)
    out = torch.empty_like(q)
    cute_dsl_fmha_plp_fwd(inputs, out)
    torch.cuda.synchronize()
    assert torch.isfinite(out.float()).all()


def test_prepare_kernels_are_repeatable() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 1100, 200, 64, 8, seed=6)
    first, second = (plp_prepare(q, k, v, packed=False) for _ in range(2))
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
def test_prepare_writes_the_slots(shape, kind) -> None:
    """The preparation writes K and V straight into the slots of the kernel: the bytes that
    repacking the operands it writes with `packed=False` gives."""
    _require_blackwell()
    q, k, v = _inputs(kind, *shape, seed=13)
    want = plp_repack(plp_prepare(q, k, v, packed=False))
    got = plp_prepare(q, k, v)
    torch.cuda.synchronize()
    for name in ("q4", "q_sf", "q_mult", "v_scale", "packed_kv", "kv_bound"):
        assert torch.equal(getattr(got, name), getattr(want, name)), name
    for name in ("k4", "k_sf", "v4"):
        assert getattr(got, name).numel() == 1, name


@pytest.mark.parametrize(
    "shape", [(1, 1100, 200, 64, 8), (2, 300, 520, 4, 2), (1, 70, 1, 2, 1), (1, 257, 129, 6, 2)]
)
def test_prepare_packs_queries_on_tensor_cores(shape, monkeypatch) -> None:
    """Large problems pack the queries with the rotation on the tensor cores, whose
    coefficients are rounded to two BF16 values each: the same operands as from the kernel
    that rotates on the CUDA cores, up to rare changes of a code or a scale."""
    _require_blackwell()
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp import nvfp4

    q, k, v = _inputs("gaussian", *shape, seed=12)
    want = plp_prepare(q, k, v)
    torch.cuda.synchronize()
    monkeypatch.setattr(nvfp4, "QUERY_PACK_MIN_TILES", 0)
    got, again = (plp_prepare(q, k, v) for _ in range(2))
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
        cute_dsl_fmha_plp_fwd(inputs, out)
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
    """On sm_103 large problems run the kernel with the 96-channel score product on K codes
    stored as 128-byte swizzled rows: the same output, bit for bit."""
    _require_blackwell()
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.plp import nvfp4

    if nvfp4.plp_gpu_arch(torch.device("cuda")) != nvfp4.WIDE_QK_ARCH:
        pytest.skip("The 96-channel score product requires sm_103.")
    q, k, v = _inputs("gaussian", *shape, seed=14)

    def run():
        if producer == "prepare":
            inputs = plp_prepare(q, k, v)
        else:
            inputs = plp_repack(plp_produce(q, k, v))
        out = torch.full(q.shape, torch.nan, dtype=dtype, device=q.device)
        cute_dsl_fmha_plp_fwd(inputs, out)
        torch.cuda.synchronize()
        return inputs, out

    narrow_inputs, narrow = run()
    monkeypatch.setattr(nvfp4, "WIDE_QK_MIN_WORK", 0.0)
    wide_inputs, wide = run()
    assert not narrow_inputs.wide_qk and wide_inputs.wide_qk
    assert torch.equal(wide_inputs.kv_bound, narrow_inputs.kv_bound)
    assert torch.isfinite(wide.float()).all()
    assert torch.equal(wide, narrow)


def test_prepare_rejects_other_inputs() -> None:
    _require_blackwell()
    q, k, v = _inputs("gaussian", 1, 130, 70, 2, 1, seed=2)
    with pytest.raises(ValueError):
        plp_prepare(q.float(), k, v)
    with pytest.raises(ValueError):
        plp_prepare(q, k, v[:, :60])
    with pytest.raises(ValueError):
        plp_prepare(q[:, :, :1], k.repeat(1, 1, 2, 1), v.repeat(1, 1, 2, 1))

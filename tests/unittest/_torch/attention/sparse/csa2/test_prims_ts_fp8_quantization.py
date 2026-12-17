# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent unit-scale Q8 checks for the packed native FP8 PrimTS adapter."""

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.csa2._prims_ts_quantization import UnitScaleQuery
from tensorrt_llm._torch.attention.backends.sparse.csa2.params import SwaCacheFormat

from ._utils import (
    _assert_allocation_free,
    _precompile_csa2_plans,
    _prims_ts_precompile_worker_budget,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="packed PrimTS FP8 requires SM100, SM103 or SM107",
)


@pytest.fixture(scope="module", autouse=True)
def _precompile_quantization_prims_ts_kernels(request: pytest.FixtureRequest) -> None:
    if _prims_ts_precompile_worker_budget() < 2:
        return
    selected = {
        getattr(item, "originalname", item.name)
        for item in request.session.items
        if item.module is request.module
    }
    plans: list[tuple[int, int, dict[str, object], bool]] = []
    if "test_packed_fp8_persistent_formats_have_distinct_plans" in selected:
        for fmt in ("swa", "swa_fp8"):
            plans.append((1, 3, dict(swa_cache_format=fmt, valid_prefix=True), False))
    if "test_packed_fp8_quantization_waits_for_query" in selected:
        for fmt in ("swa", "swa_fp8"):
            plans.append((1, 1, dict(swa_cache_format=fmt, valid_prefix=True), False))
    _precompile_csa2_plans(plans)


def _query(rows: int = 3, heads: int = 3) -> torch.Tensor:
    device = torch.device("cuda", torch.cuda.current_device())
    values = torch.linspace(-1, 1, rows * heads * 512, device=device)
    # Span E4M3 subnormals, normals and saturating magnitudes in every row.
    magnitudes = torch.tensor([2.0**-12, 2.0**-7, 1.0, 96.0, 900.0], device=device)
    values = values * magnitudes[torch.arange(values.numel(), device=device) % magnitudes.numel()]
    return values.bfloat16().view(rows, 1, heads, 512)


def _expected(q: torch.Tensor) -> torch.Tensor:
    """RN/satfinite E4M3 at unit scale, independently of the PTX converter."""
    return q.float().clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


def _plan(q: torch.Tensor) -> tuple[UnitScaleQuery, torch.Tensor]:
    q8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    return UnitScaleQuery.plan(q.device, q.shape[0], q.shape[2], q8), q8


@pytest.mark.parametrize(
    "fill", [None, 0.0, 448.0, 450.0, -450.0, 2.0**-12, 2.0**120, 3.3895313892515355e38]
)
@torch.inference_mode()
def test_unit_scale_query_bytes(fill: float | None) -> None:
    q = _query()
    if fill is not None:
        q.fill_(fill)
    plan, q8 = _plan(q)
    plan.run(q, q8)
    torch.testing.assert_close(q8.view(torch.uint8), _expected(q), atol=0, rtol=0)
    # Saturation keeps every converted value finite.
    assert torch.isfinite(q8.float()).all()


@torch.inference_mode()
def test_unit_scale_query_saturates_infinities() -> None:
    q = _query(1, 1)
    q[0, 0, 0, :2] = torch.tensor([float("inf"), float("-inf")], device=q.device)
    plan, q8 = _plan(q)
    plan.run(q, q8)
    torch.testing.assert_close(q8.view(torch.uint8), _expected(q), atol=0, rtol=0)
    assert q8[0, 0, 0, :2].float().tolist() == [448.0, -448.0]


@torch.inference_mode()
def test_unit_scale_query_plans_share_kernels_across_rows() -> None:
    q = _query()
    plans = []
    for rows in (1, 2, 3):
        plan, q8 = _plan(q[:rows])
        plan.run(q[:rows], q8)
        torch.testing.assert_close(q8.view(torch.uint8), _expected(q[:rows]), atol=0, rtol=0)
        plans.append(plan)
    assert all(plan.kernel is plans[0].kernel for plan in plans)


@torch.inference_mode()
def test_unit_scale_query_graph_live_and_allocation_free() -> None:
    q = _query()
    plan, q8 = _plan(q)
    plan.run(q, q8)
    _assert_allocation_free(lambda: plan.run(q, q8))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan.run(q, q8)
    addresses = (q.data_ptr(), q8.data_ptr())
    q.mul_(-3)
    graph.replay()
    torch.testing.assert_close(q8.view(torch.uint8), _expected(q), atol=0, rtol=0)
    q.zero_()
    graph.replay()
    assert torch.count_nonzero(q8.view(torch.uint8)) == 0
    assert (q.data_ptr(), q8.data_ptr()) == addresses


@torch.inference_mode()
def test_packed_fp8_persistent_formats_have_distinct_plans() -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata
    from tensorrt_llm._torch.attention.backends.sparse.csa2.prims_ts import CSA2PrimsTS

    from .test_backend import _backend

    q = torch.zeros((1, 3, 512), device="cuda", dtype=torch.bfloat16)
    metadata = CSA2TrtllmMetadata.for_query_tile(q, 0, kv_input_mode="packed")
    helper = CSA2PrimsTS(_backend(3, compute_backend="prims_ts"))
    legacy = helper._get_plan(q.flatten(1), metadata)
    ordinary = helper._get_plan(q.flatten(1), metadata, "swa_fp8")
    assert helper._get_plan(q.flatten(1), metadata, "swa") is legacy
    assert helper._get_plan(q.flatten(1), metadata, "swa_fp8") is ordinary
    assert len(metadata.fmha_plan_caches["csa2_prims_ts"]) == 2
    assert len(metadata.fmha_plan_caches["csa2_prims_ts_arenas"]) == 2
    assert legacy["arena"] is not ordinary["arena"]
    legacy_state, ordinary_state = legacy["wrapper"]._state, ordinary["wrapper"]._state
    assert legacy_state is not None and ordinary_state is not None
    assert legacy_state.swa_cache_format == "swa"
    assert ordinary_state.swa_cache_format == "swa_fp8"
    assert legacy_state.compiled is not ordinary_state.compiled
    # Q staging does not depend on the SWA format.
    assert legacy_state.query.kernel is ordinary_state.query.kernel
    assert legacy["wrapper"].workspace_size_bytes == ordinary["wrapper"].workspace_size_bytes

    # Equal workspace size does not make the two raw-pool ABIs interchangeable.
    query = q.view(1, 1, 3, 512)
    output = torch.empty_like(query)
    for record, expected_width, wrong_width in ((legacy, 528, 512), (ordinary, 512, 528)):
        pool = torch.zeros((1, wrong_width), device=q.device, dtype=torch.uint8)
        prepared = record["metadata"]
        with pytest.raises(ValueError, match=rf"UINT8\[N,{expected_width}\]"):
            record["wrapper"].run(
                query,
                pool,
                prepared.indices,
                prepared.lengths,
                softmax_scale=512**-0.5,
                sinks=torch.zeros((3,), device=q.device),
                out=output,
            )


@pytest.mark.parametrize("swa_cache_format", ["swa", "swa_fp8"])
@torch.inference_mode()
def test_packed_fp8_quantization_waits_for_query(
    monkeypatch: pytest.MonkeyPatch, swa_cache_format: SwaCacheFormat
) -> None:
    from types import SimpleNamespace

    from tensorrt_llm._torch.attention.backends.sparse.csa2.metadata import CSA2TrtllmMetadata

    from .test_backend import _backend, _helper_forward
    from .test_backend import _inputs as backend_inputs

    q = torch.zeros((1, 1, 512), device="cuda", dtype=torch.bfloat16)
    swa = torch.ones((1, 4, 512), device=q.device, dtype=q.dtype)
    sinks = torch.zeros((1,), device=q.device)
    valid = torch.ones((1, 4), device=q.device, dtype=torch.bool)
    args = backend_inputs(q, swa, None, valid, None, sinks, swa_cache_format=swa_cache_format)
    args.output = torch.empty_like(q).flatten(1)
    ready = False

    def wait() -> None:
        nonlocal ready
        ready = True
        q.fill_(450)

    def checked_run(self, *arguments) -> None:
        assert ready, "Q quantization ran before query_ready.wait()"
        original_run(self, *arguments)

    original_run = UnitScaleQuery.run
    monkeypatch.setattr(UnitScaleQuery, "run", checked_run)
    args.sparse_backend_args.query_ready = SimpleNamespace(wait=wait)
    metadata = CSA2TrtllmMetadata.for_query_tile(q, 0, kv_input_mode="packed")
    attention = _backend(
        1,
        compute_backend="prims_ts",
        kv_cache_dtype="fp8" if swa_cache_format == "swa_fp8" else "auto",
    )
    _helper_forward(attention, q.flatten(1), metadata, args)
    record = next(iter(metadata.fmha_plan_caches["csa2_prims_ts"].values()))
    state = record["wrapper"]._state
    assert state.swa_cache_format == swa_cache_format
    # The Q written in the wait is the one quantized, saturated at unit scale.
    assert (state.buffers["q8"].float() == 448).all()


@pytest.mark.parametrize("rows", [1, 6, 16, 24])
@pytest.mark.parametrize("heads", [8, 16, 64])
@torch.inference_mode()
def test_small_m_rope_e4m3_query_matches_rope_then_staging(rows: int, heads: int) -> None:
    """One launch writes the bytes of the query RoPE followed by PrimTS's query staging."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        SMALL_M_ROWS,
        gptj_rope_e4m3_small_m,
        gptj_rope_small_m,
    )

    def rope(q, positions, cos_sin):
        # The module's RoPE of a decode step: the small-M kernel up to 16 rows, else the CUDA one.
        if q.shape[0] <= SMALL_M_ROWS:
            gptj_rope_small_m(q, positions, cos_sin)
        else:
            torch.ops.trtllm.mla_rope_inplace(
                q, positions, cos_sin, q.shape[1], 448, 64, False, False
            )

    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(rows * 97 + heads)
    q = (torch.randn(rows, heads, 512, device=device, generator=g) * 64).bfloat16()
    # Saturating, subnormal and signed-zero magnitudes in the rotated channels too.
    q[0, 0, -8:] = torch.tensor([900.0, -900.0, 2.0**-12, -(2.0**-12), 0.0, -0.0, 448.0, 1.0])
    positions = torch.randint(0, 4096, (rows,), device=device, generator=g, dtype=torch.int32)
    angle = torch.rand(4096, 32, device=device, generator=g) * 6.2831853
    cos_sin = torch.cat((angle.cos(), angle.sin()), 1).view(4096, 2, 32).contiguous()
    roped = q.clone()
    rope(roped, positions, cos_sin)
    plan, expected = _plan(roped.view(rows, 1, heads, 512))
    plan.run(roped.view(rows, 1, heads, 512), expected)
    q8 = torch.empty(rows, heads * 512, device=device, dtype=torch.float8_e4m3fn)
    before = q.clone()
    gptj_rope_e4m3_small_m(q, positions, cos_sin, q8)
    assert torch.equal(q8.view(torch.uint8), expected.view(rows, -1).view(torch.uint8))
    # The BF16 query stays as projected.
    assert torch.equal(q.view(torch.int16), before.view(torch.int16))
    # It replays in a CUDA Graph over new inputs.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gptj_rope_e4m3_small_m(q, positions, cos_sin, q8)
    q.copy_(roped)
    roped2 = q.clone()
    rope(roped2, positions, cos_sin)
    plan.run(roped2.view(rows, 1, heads, 512), expected)
    graph.replay()
    assert torch.equal(q8.view(torch.uint8), expected.view(rows, -1).view(torch.uint8))


@pytest.mark.parametrize("exponent", [-3, 2])
@torch.inference_mode()
def test_scaled_query_bytes(exponent: int) -> None:
    """A Q scale of 2**e rounds E4M3(q / 2**e): the power-of-two scale moves the saturation
    point to 448 * 2**e and is exact for every other value."""
    q = _query()
    q8 = torch.empty_like(q, dtype=torch.float8_e4m3fn)
    plan = UnitScaleQuery.plan(q.device, q.shape[0], q.shape[2], q8, scale_exponent=exponent)
    plan.run(q, q8)
    expected = (q.float() * 2.0**-exponent).clamp(-448, 448).to(torch.float8_e4m3fn)
    assert torch.equal(q8.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("exponent", [-2, 3])
@torch.inference_mode()
def test_small_m_rope_e4m3_query_at_a_q_scale(exponent: int) -> None:
    """The small-step RoPE writes the bytes of the RoPE followed by staging at the Q scale."""
    from tensorrt_llm._torch.attention.backends.sparse.csa2.projection import (
        gptj_rope_e4m3_small_m,
        gptj_rope_small_m,
    )

    rows, heads = 6, 16
    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(4107)
    q = (torch.randn(rows, heads, 512, device=device, generator=g) * 64 * 2.0**exponent).bfloat16()
    q[0, 0, -4:] = torch.tensor([2000.0, -2000.0, 2.0**-12, 0.0])
    positions = torch.randint(0, 4096, (rows,), device=device, generator=g, dtype=torch.int32)
    angle = torch.rand(4096, 32, device=device, generator=g) * 6.2831853
    cos_sin = torch.cat((angle.cos(), angle.sin()), 1).view(4096, 2, 32).contiguous()
    roped = q.clone()
    gptj_rope_small_m(roped, positions, cos_sin)
    expected = torch.empty_like(roped.view(rows, 1, heads, 512), dtype=torch.float8_e4m3fn)
    UnitScaleQuery.plan(device, rows, heads, expected, scale_exponent=exponent).run(
        roped.view(rows, 1, heads, 512), expected
    )
    q8 = torch.empty(rows, heads * 512, device=device, dtype=torch.float8_e4m3fn)
    gptj_rope_e4m3_small_m(q, positions, cos_sin, q8, scale_exponent=exponent)
    assert torch.equal(q8.view(torch.uint8), expected.view(rows, -1).view(torch.uint8))

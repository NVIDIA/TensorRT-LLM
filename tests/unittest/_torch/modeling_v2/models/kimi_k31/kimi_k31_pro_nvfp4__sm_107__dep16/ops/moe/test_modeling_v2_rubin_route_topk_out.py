# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The rubin_route_topk_out entry: its cells write noaux_tc_op's bits (or adaptive EPLB slot ids)
into the caller's rows across 1..2048 tokens on SM107, and nothing past them."""

import inspect
import zlib
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.adaptive_eplb import (
    RouteSlotMap,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kimi_k31_pro_nvfp4__sm_107__dep16.ops.moe.rubin_route_topk_out import (  # noqa: E501
    RubinRouteTopkOut,
    rubin_route_topk_out,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.moe._rubin_moe_common import TOP_K
from tensorrt_llm._torch.moe.kernels.adaptive_route_host import K_EXPERT, K_RANK, K_TOKEN, slots_of

__extra_import_path__ = ["../../../../..", "../../../kernels/moe", "../../.."]
from _k31_utils import cpu_or_sm, on_sm, sample_cells
from _rubin_route_tail_inputs import request_logits  # noqa: E402 — needs the path declared above
from _validating import certifying  # noqa: E402,F401 -- path above; fixture by name

pytestmark = cpu_or_sm(107)
gpu = on_sm(107)

STALE_ID = -7


def _aligned(t: torch.Tensor) -> torch.Tensor:
    if t.data_ptr() % 16 == 0:
        return t
    raw = torch.empty(t.numel() * t.element_size() + 16, dtype=torch.uint8, device=t.device)
    off = (-raw.data_ptr()) % 16
    out = raw[off : off + t.numel() * t.element_size()].view(t.dtype).reshape(t.shape)
    out.copy_(t)
    return out


def _outputs(out_rows, device):
    return (
        _aligned(torch.full((out_rows, TOP_K), STALE_ID, dtype=torch.int32, device=device)),
        _aligned(torch.full((out_rows, TOP_K), float("nan"), device=device)),
    )


def _route_table(seed):
    """A planned layout of 896 experts on 960 slots (EP16, 64 replica slots) with random shares."""
    import numpy as np

    from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import policy

    rng = np.random.default_rng(seed)
    geo = policy.ExpertGeometry(num_experts=896, num_slots=960, ep_size=16)
    homes = geo.home_layout()
    load = rng.pareto(1.2, 896) * 50
    layout = policy.plan_layout(load, geo, homes, homes, policy.active_slots(geo)).layout
    shares = [float(rng.random()) if e >= 0 else 0.0 for e in layout]
    return policy.build_route_tables(layout, shares, 896, 960).packed()


def _slot_map(
    m, device, *, real=None, requests=None, recording=1, first=True, rank=3, num_slots=960
):
    real = m if real is None else real
    requests = m if requests is None else requests
    packed = _route_table(m)
    return (
        RouteSlotMap(
            tables=torch.tensor(packed, dtype=torch.int32, device=device),
            stats=torch.zeros(896, dtype=torch.float32, device=device),
            forwards=torch.zeros(1, dtype=torch.int64, device=device),
            stats_enabled=torch.tensor([recording], dtype=torch.int32, device=device),
            live_word=torch.tensor([(requests << 16) | real], dtype=torch.int32, device=device),
            stats_tokens=m,
            stats_first=first,
            ep_rank=rank,
            num_slots=num_slots,
        ),
        packed,
    )


def _check_today(m, logits, bias, scale, ids, weights):
    """noaux_tc_op's bits in rows [0, m), the stale values past them."""
    import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers noaux_tc_op

    want_w, want_ids = torch.ops.trtllm.noaux_tc_op(logits, bias, 1, 1, TOP_K, scale)
    assert torch.equal(ids[:m], want_ids.to(torch.int32)), "experts differ from noaux_tc_op"
    assert torch.equal(weights[:m].view(torch.int32), want_w.float().view(torch.int32)), (
        "weights differ from noaux_tc_op"
    )
    assert bool((ids[m:] == STALE_ID).all()) and bool(weights[m:].isnan().all()), (
        "rows past the logits were written"
    )


@pytest.mark.cpu_only
def test_signatures_and_cpu_reference_with_slot_map():
    import numpy as np

    params = lambda fn: list(inspect.signature(fn).parameters.values())  # noqa: E731
    assert params(RubinRouteTopkOut.__call__) == params(RubinRouteTopkOut.reference)

    if IS_CUTLASS_DSL_AVAILABLE:
        from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.communication.nvlink_domain.adaptive_route import (
            AdaptiveRouteMixin,
        )

        assert (
            AdaptiveRouteMixin.adaptive_expert_multiplier,
            AdaptiveRouteMixin.adaptive_rank_multiplier,
            AdaptiveRouteMixin.adaptive_token_multiplier,
        ) == (K_EXPERT, K_RANK, K_TOKEN)

    m = 32
    gen = torch.Generator().manual_seed(m)
    logits = _aligned(torch.randn(m, 896, generator=gen) * 2)
    bias = _aligned(torch.zeros(896))
    ids, weights = _outputs(m + 8, "cpu")
    slot_map, packed = _slot_map(m, "cpu", rank=3)
    rubin_route_topk_out.is_valid(logits, bias, 2.5, ids, weights)
    rubin_route_topk_out.is_valid(logits, bias, 2.5, ids, weights, slot_map=slot_map)
    raw_ids, raw_w = rubin_route_topk_out.reference(logits, bias, 2.5, ids, weights)
    mapped_ids, mapped_w = rubin_route_topk_out.reference(
        logits, bias, 2.5, ids, weights, slot_map=slot_map
    )
    assert mapped_ids.dtype == torch.int32 and torch.equal(mapped_w, raw_w)
    assert mapped_ids.tolist() == slots_of(raw_ids.tolist(), 3, packed, 896, 960)
    assert mapped_ids.tolist() == slots_of(
        raw_ids.numpy(), 3, np.asarray(packed, dtype=np.int32), 896, 960
    )
    assert not torch.equal(mapped_ids, raw_ids)
    other_rank, _ = _slot_map(m, "cpu", rank=4)
    other_ids, _ = rubin_route_topk_out.reference(
        logits, bias, 2.5, ids, weights, slot_map=other_rank
    )
    assert not torch.equal(mapped_ids, other_ids)

    edge_ids = torch.tensor([[-1, 0, 895, 896]], dtype=torch.int32)
    malformed = list(packed)
    malformed[0] = 0
    assert slots_of(edge_ids, 3, malformed, 896, 960).tolist() == slots_of(
        edge_ids.tolist(), 3, malformed, 896, 960
    )

    bad_slots = slot_map._replace(num_slots=512)
    with pytest.raises(AssertionError, match="num_slots"):
        rubin_route_topk_out.is_valid(logits, bias, 2.5, ids, weights, slot_map=bad_slots)
    bad_tables = slot_map._replace(tables=slot_map.tables[:-1])
    with pytest.raises(AssertionError, match="slot_map.tables"):
        rubin_route_topk_out.is_valid(logits, bias, 2.5, ids, weights, slot_map=bad_tables)


@pytest.mark.cpu_only
def test_precompile_k3_route_slot_map_covers_runtime_keys(monkeypatch):
    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("needs the CuTe DSL kernel module")
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import rubin_route_tail as tail

    precompiled, launched, target = set(), set(), [None]
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a, **kw: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(
        tail, "_compiled_tail", lambda *key: (target[0].add(("tail", *key)), lambda *a: None)[1]
    )
    monkeypatch.setattr(
        tail, "_compiled_wide", lambda *key: (target[0].add(("wide", *key)), lambda *a: None)[1]
    )
    target[0] = precompiled
    tail.precompile_k3_route_slot_map(960)

    target[0] = launched
    slot_map, _ = _slot_map(8, "cpu", num_slots=960)
    bias = torch.zeros(896)
    for sm in (None, slot_map):
        for m in (1, 16, 32, 33, 64, 65, 128, 256):
            logits = torch.zeros(m, 896)
            ids, weights = _outputs(m, "cpu")
            for local_experts in (56, 896):
                tail.run_k3_route_tail(
                    logits, bias, 1.0, ids, weights, None, 0, local_experts, slot_map=sm
                )
        for m in (257, 510, 2048):
            logits = torch.zeros(m, 896)
            ids, weights = _outputs(m, "cpu")
            tail.run_k3_route_wide(logits, bias, 1.0, ids, weights, slot_map=sm)
    assert launched == precompiled


@pytest.mark.cpu_only
def test_compiled_route_entries_avoid_arg_rectification_and_none_lookups(monkeypatch):
    """Compiled ``rubin_route_tail`` runtime entries must bind exact positional arity with zero
    argument rectifications and zero ``None`` adapter lookups, while direct ``__call__`` preserves
    operand names, order, defaults, and cross-spelling bindings."""
    if not IS_CUTLASS_DSL_AVAILABLE:
        pytest.skip("needs the CuTe DSL kernel module")
    import cuda.bindings.driver as cuda
    import numpy as np
    from cutlass import Int32, Int64
    from cutlass.base_dsl.dsl import BaseDSL
    from cutlass.base_dsl.jit_executor import ExecutionArgs
    from cutlass.base_dsl.runtime.jit_arg_adapters import JitArgAdapterRegistry

    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.moe import rubin_route_tail as tail

    def bind_stats(entry, compile_args, launch_args, compile_kwargs=None, launch_kwargs=None):
        compile_kwargs = compile_kwargs or {}
        launch_kwargs = launch_kwargs or {}
        if inspect.ismethod(entry):
            bound_self, fn = entry.__self__, entry.__func__
        else:
            bound_self, fn = entry, entry.__call__.__func__
        while hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__
        BaseDSL._lazy_initialize_dsl(fn)
        setup = fn._dsl_object._prepare_compilation(
            fn, bound_self, *compile_args, **compile_kwargs, compile_only=True, no_cache=True
        )
        rt_sig = setup.sig.replace(parameters=list(setup.sig.parameters.values())[1:])
        ea = ExecutionArgs(
            rt_sig, getattr(entry, "__name__", type(entry).__name__), adapter_scope="cutlass"
        )
        ea.record_arg_specs_from_compile_args(compile_args, compile_kwargs)
        counts = {"rectifications": 0, "none_lookups": 0}
        orig_rectify = ea.get_rectified_args
        orig_lookup = JitArgAdapterRegistry.get_registered_adapter

        def spy_rectify(args, kwargs):
            counts["rectifications"] += 1
            return orig_rectify(args, kwargs)

        @classmethod
        def spy_lookup(cls, arg):
            if arg is None:
                counts["none_lookups"] += 1
            return orig_lookup(arg)

        with monkeypatch.context() as mp:
            mp.setattr(ea, "get_rectified_args", spy_rectify)
            mp.setattr(JitArgAdapterRegistry, "get_registered_adapter", spy_lookup)
            ea.generate_execution_args(launch_args, launch_kwargs)
        bound = ea.bound_call_arguments(launch_args, launch_kwargs)
        return (ea._meta.arg_count, counts["rectifications"], counts["none_lookups"]), bound

    dummy = Int64(1 << 20)
    direct_tail_plain_args = (
        Int32(64),
        *([dummy] * 10),
        Int32(0),
        Int32(224),
        Int64(0),
        cuda.CUstream(0),
    )
    direct_tail_adaptive_args = (*direct_tail_plain_args, *tail._adaptive_compile_args(960))
    direct_wide_plain_args = (
        Int32(384),
        *([dummy] * 4),
        Int64(0),
        cuda.CUstream(0),
    )
    direct_wide_adaptive_args = (*direct_wide_plain_args, *tail._adaptive_compile_args(960))

    class _SubTail(tail.K3RouteTailKernel):
        pass

    class _SubWide(tail.K3RouteWideKernel):
        pass

    # Runtime compilation and launch paths must bind exact positional arity with zero overhead.
    records = []

    def fake_compile(entry, *compile_args, **compile_kwargs):
        assert not compile_kwargs
        rec = {"entry": entry, "compile_args": compile_args, "launches": []}
        records.append(rec)
        return lambda *launch_args: rec["launches"].append(launch_args)

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda *a, **kw: SimpleNamespace(cuda_stream=0)
    )
    monkeypatch.setattr(tail.cute, "compile", fake_compile)
    tail._compiled_tail.cache_clear()
    tail._compiled_wide.cache_clear()
    try:
        bias = torch.zeros(896)
        logits_64 = torch.zeros(64, 896)
        ids_64, weights_64 = _outputs(64, "cpu")
        sort_outs = tuple(torch.zeros(1, dtype=torch.int32) for _ in range(6))
        sm_64, _ = _slot_map(64, "cpu", num_slots=960)

        tail.run_k3_route_tail(
            logits_64, bias, 1.0, ids_64, weights_64, sort_outs, 0, 224, route_tail_bands="helix8"
        )
        tail.run_k3_route_tail(logits_64, bias, 1.0, ids_64, weights_64, None, 0, 896)
        tail.run_k3_route_tail(
            logits_64, bias, 1.0, ids_64, weights_64, None, 0, 896, slot_map=sm_64
        )

        logits_384 = torch.zeros(384, 896)
        ids_384, weights_384 = _outputs(384, "cpu")
        sm_384, _ = _slot_map(384, "cpu", num_slots=960)
        tail.run_k3_route_wide(logits_384, bias, 1.0, ids_384, weights_384)
        tail.run_k3_route_wide(logits_384, bias, 1.0, ids_384, weights_384, slot_map=sm_384)
    finally:
        tail._compiled_tail.cache_clear()
        tail._compiled_wide.cache_clear()

    expected_arities = (15, 15, 23, 7, 15)
    assert len(records) == len(expected_arities)
    for rec, expected_arity in zip(records, expected_arities):
        assert len(rec["launches"]) == 1
        stats, _ = bind_stats(rec["entry"], rec["compile_args"], rec["launches"][0])
        assert stats == (expected_arity, 0, 0), (
            f"{rec['entry']} triggered CuTe DSL arg rectification or None adapter lookups: {stats}"
        )

    # Direct positional adaptive calls (int, np.int64, subclasses): exact arity, zero overhead.
    for entry, args, expected_arity in (
        (tail.K3RouteTailKernel(8, 8, 1, False, 224, num_slots=960), direct_tail_adaptive_args, 23),
        (
            tail.K3RouteTailKernel(8, 8, 1, False, 224, num_slots=np.int64(960)),
            direct_tail_adaptive_args,
            23,
        ),
        (_SubTail(8, 8, 1, False, 224, num_slots=960), direct_tail_adaptive_args, 23),
        (tail.K3RouteWideKernel(960), direct_wide_adaptive_args, 15),
        (tail.K3RouteWideKernel(np.int64(960)), direct_wide_adaptive_args, 15),
        (_SubWide(960), direct_wide_adaptive_args, 15),
    ):
        stats, _ = bind_stats(entry, args, args)
        assert stats == (expected_arity, 0, 0), (
            f"{entry} did not bind with exact arity {expected_arity} and zero overhead: {stats}"
        )

    # Cross-spelling adaptive controls: compile kwargs in reversed order -> positional launch,
    # and positional compile -> keyword launch, preserving field names and positions.
    adapt_kw_reversed = {
        "tables": dummy,
        "stats": dummy,
        "forwards": dummy,
        "stats_enabled": dummy,
        "live_word": dummy,
        "stats_tokens": Int32(64),
        "ep_rank": Int32(3),
        "stats_first": Int32(1),
    }
    adapt_pos_tail = (
        *direct_tail_plain_args,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        Int32(64),
        Int32(1),
        Int32(3),
    )
    adapt_pos_wide = (
        *direct_wide_plain_args,
        dummy,
        dummy,
        dummy,
        dummy,
        dummy,
        Int32(384),
        Int32(1),
        Int32(3),
    )
    for kernel, plain_args, pos_args in (
        (
            tail.K3RouteTailKernel(8, 8, 1, False, 224, num_slots=960),
            direct_tail_plain_args,
            adapt_pos_tail,
        ),
        (tail.K3RouteWideKernel(960), direct_wide_plain_args, adapt_pos_wide),
    ):
        _, bound_pos = bind_stats(kernel, plain_args, pos_args, compile_kwargs=adapt_kw_reversed)
        assert bound_pos["stats_first"] == Int32(1) and bound_pos["ep_rank"] == Int32(3)
        _, bound_kw = bind_stats(
            kernel, pos_args, pos_args[:-1], launch_kwargs={"ep_rank": Int32(3)}
        )
        assert bound_kw["stats_first"] == Int32(1) and bound_kw["ep_rank"] == Int32(3)

    # Cross-spelling non-adaptive controls on __call__: omitted operands and explicit None /
    # tables=None remain interchangeable between compile and launch.
    for kernel, plain_args in (
        (tail.K3RouteTailKernel(8, 8, 1, True, 224, num_slots=0), direct_tail_plain_args),
        (tail.K3RouteWideKernel(0), direct_wide_plain_args),
    ):
        _, b1 = bind_stats(kernel, (*plain_args, *([None] * 8)), plain_args)
        assert b1["tables"] is None and b1["ep_rank"] is None
        _, b2 = bind_stats(kernel, plain_args, plain_args, launch_kwargs={"tables": None})
        assert b2["tables"] is None and b2["ep_rank"] is None
        _, b3 = bind_stats(kernel, plain_args, plain_args, compile_kwargs={"tables": None})
        assert b3["tables"] is None and b3["ep_rank"] is None


CELLS = sample_cells(rubin_route_topk_out.CELLS, size_key="rows", group_keys=("slot_map",))


@gpu
@pytest.mark.parametrize("cell", CELLS, ids=[c.why[:48] for c in CELLS])
def test_certified_cells(cell, certifying):  # noqa: F811 -- fixture resolved by name
    certifying(rubin_route_topk_out)
    spec = cell.spec
    m, scale = spec["rows"], spec.get("scale", 1.0)
    logits, bias = request_logits(
        m, zlib.crc32(cell.why.encode()), spec.get("mode", "realistic"), "cuda"
    )
    ids, weights = _outputs(spec["out_rows"], "cuda")
    slot_map = _slot_map(m, "cuda")[0] if spec.get("slot_map") else None
    rubin_route_topk_out(logits, bias, scale, ids, weights, slot_map=slot_map)
    torch.cuda.synchronize()
    if slot_map is None:
        _check_today(m, logits, bias, scale, ids, weights)
    else:
        assert bool((ids[m:] == STALE_ID).all()) and bool(weights[m:].isnan().all())
    ref_ids, ref_weights = rubin_route_topk_out.reference(
        logits, bias, scale, ids, weights, slot_map=slot_map
    )
    assert torch.equal(ids[:m], ref_ids), "selected picks differ from the reference"
    # The reference's FP32 sum of the 16 picks may take another order: two ulp at most.
    torch.testing.assert_close(weights[:m], ref_weights, rtol=2**-22, atol=0)


@gpu
@pytest.mark.parametrize(
    "m, real, requests, recording, first, rank",
    [
        (1, 1, 1, 1, True, 0),
        (32, 8, 8, 1, True, 5),
        (64, 48, 64, 1, True, 9),
        (96, 12, 16, 1, False, 2),
        (256, 256, 256, 0, True, 15),
        (257, 0, 0, 1, True, 7),
        (384, 384, 384, 0, True, 15),
        (510, 100, 102, 1, False, 3),
    ],
    ids=[
        "one-row",
        "2-warp-team",
        "8-warp-cluster",
        "cluster-padding",
        "cluster-max-off",
        "wide-empty",
        "wide-recording-off",
        "wide-b102",
    ],
)
def test_a_slot_map_writes_the_dispatch_routers_slots_and_counts_its_picks(
    m,
    real,
    requests,
    recording,
    first,
    rank,
    certifying,  # noqa: F811
):
    """Across both the cluster kernel (1..256 rows, dual- and single-warp teams) and the multi-CTA
    grid (257..2048 rows), ``slot_map`` writes the dispatch router's slots and counts its picks."""
    certifying(rubin_route_topk_out)
    gen = torch.Generator(device="cuda").manual_seed(m)
    logits = torch.randn(m, 896, device="cuda", generator=gen) * 2
    bias = torch.zeros(896, device="cuda")
    ids, weights = _outputs(m, "cuda")
    rubin_route_topk_out(logits, bias, 2.5, ids, weights)
    slot_map, packed = _slot_map(
        m, "cuda", real=real, requests=requests, recording=recording, first=first, rank=rank
    )
    slots, slot_weights = _outputs(m, "cuda")
    rubin_route_topk_out(logits, bias, 2.5, slots, slot_weights, slot_map=slot_map)
    torch.cuda.synchronize()
    ref_ids, _ = rubin_route_topk_out.reference(
        logits, bias, 2.5, slots, slot_weights, slot_map=slot_map
    )
    assert torch.equal(slots, ref_ids)
    assert slots.tolist() == slots_of(ids.tolist(), rank, packed, 896, 960)
    assert torch.equal(slot_weights.view(torch.int32), weights.view(torch.int32))
    counted = m
    if requests == 0:
        counted = 0
    elif real < requests and m % requests == 0:
        counted = m // requests * real
    if not recording:
        counted = 0
    want = torch.bincount(ids[:counted].reshape(-1).long(), minlength=896).float()
    assert torch.equal(slot_map.stats, want)
    assert int(slot_map.forwards.item()) == (1 if recording and first else 0)

    # Replace the table in place, then restore it without changing the logits.
    for calls, table in enumerate((_route_table(m + 1), packed), start=2):
        slot_map.tables.copy_(torch.tensor(table, dtype=torch.int32, device="cuda"))
        rubin_route_topk_out(logits, bias, 2.5, slots, slot_weights, slot_map=slot_map)
        assert slots.tolist() == slots_of(ids.tolist(), rank, table, 896, 960)
        assert torch.equal(slot_weights.view(torch.int32), weights.view(torch.int32))
        assert torch.equal(slot_map.stats, want * calls)
        assert int(slot_map.forwards.item()) == (calls if recording and first else 0)

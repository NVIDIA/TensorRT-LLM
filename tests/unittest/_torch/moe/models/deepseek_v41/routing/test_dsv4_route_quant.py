# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 routing fused with NVFP4 input quantization against the unfused launches."""

from typing import Any

import pytest
import torch
from utils.quantized_activation import assert_mxfp8_close, assert_nvfp4_close

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE
from tensorrt_llm._torch.moe.fused_moe.routing import DeepSeekV4MoeRoutingMethod

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (10, 0)
    or not IS_CUTLASS_DSL_AVAILABLE,
    reason="Requires Blackwell or newer and the CuTe DSL",
)

# DeepSeek-V4.1-Flash: 384 experts, top-6, hidden 5120, routed scaling 2.5.
NUM_EXPERTS, TOP_K, HIDDEN, SCALING = 384, 6, 5120, 2.5


def _routing(bias):
    return DeepSeekV4MoeRoutingMethod(
        top_k=TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=SCALING,
        callable_e_score_correction_bias=lambda: bias,
        callable_tid2eid=lambda: None,
        is_hashed=False,
    )


def _inputs(num_tokens, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    logits = torch.randn(num_tokens, NUM_EXPERTS, device="cuda", generator=generator) * 4
    bias = torch.randn(NUM_EXPERTS, device="cuda", generator=generator) * 0.5
    x = (torch.randn(num_tokens, HIDDEN, device="cuda", generator=generator) * 3).bfloat16()
    global_scale = torch.tensor([448.0 * 6.0 / 20.0], device="cuda")
    return logits, bias, x, global_scale


def _unfused(routing, logits, x, global_scale, weights_dtype):
    ids, weights = routing.apply(logits)
    x_fp4, x_sf = torch.ops.trtllm.fp4_quantize(x, global_scale, 16, False, False)
    return ids, weights.to(weights_dtype), x_fp4.view(torch.uint8), x_sf.view(x.shape[0], -1)


def _fused(routing, logits, x, global_scale, weights_dtype):
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

    ids, weights, x_fp4, x_sf, tables = dsv4_route_nvfp4_quant(
        logits,
        routing.e_score_correction_bias,
        x,
        global_scale,
        routing.top_k,
        routing.routed_scaling_factor,
        weights_dtype,
    )
    assert tables is None
    return ids, weights, x_fp4, x_sf


def _assert_equal(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert got.dtype == want.dtype and got.shape == want.shape
        torch.testing.assert_close(got, want, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize(
    ("num_tokens", "use_partials", "with_mx", "pdl", "expect_native"),
    [
        (768, True, True, True, False),
        (768, False, True, True, False),
        (1024, True, False, False, False),
        (1280, True, False, False, False),
        (1280, True, True, True, False),
        (1280, False, True, True, False),
        (1281, True, False, False, True),
        (1536, False, True, True, True),
    ],
)
@torch.inference_mode()
def test_sm103_high_m_route_quant_v4_accuracy_and_graph(
    num_tokens: int,
    use_partials: bool,
    with_mx: bool,
    pdl: bool,
    expect_native: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check opt-in dispatch, CuTe fallback and numerical accuracy after CUDA Graph replay."""
    from tensorrt_llm._torch.custom_ops.router_logit_partials import (
        RouterLogitPartials,
        router_logit_partials,
    )
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_route_quant as rq

    if not decode_moe.sm103_lowm_moe_supported():
        pytest.skip("Requires GB300 with native SM103 MoE kernels")
    monkeypatch.setattr(rq, "TRTLLM_ENABLE_PDL", pdl)

    logits, bias, x, scale = _inputs(num_tokens, seed=17)
    logits[0].zero_()
    logits[1, 0], logits[1, 128:136] = float("nan"), float("inf")
    bias[::64] = 20
    x[0].zero_()
    x[3, :32], x[4, :16] = 2.0**-130, float("nan")
    generator = torch.Generator(device=x.device).manual_seed(19)
    gate = torch.randn(NUM_EXPERTS, HIDDEN, device=x.device, dtype=x.dtype, generator=generator)
    bucket = num_tokens + 33
    mx_scale_bytes = ((num_tokens + 127) // 128) * 128 * HIDDEN // 32
    word = torch.tensor([(num_tokens << 16) | (num_tokens - 1)], device=x.device, dtype=torch.int32)
    present = torch.ones(1, device=x.device, dtype=torch.int32)
    bound = torch.tensor([num_tokens], device=x.device, dtype=torch.int32)
    experts = torch.arange(NUM_EXPERTS, device=x.device, dtype=torch.int32)
    replicas = torch.cat(
        ((2 << 16) | (experts * 2), torch.stack((experts, experts + NUM_EXPERTS), dim=1).flatten())
    )
    count_rows = (torch.arange(num_tokens + 1, device=x.device) % 2).to(torch.int8)

    def run(
        native: bool, override: torch.Tensor | RouterLogitPartials | None = None
    ) -> tuple[torch.Tensor, ...]:
        staged = (
            torch.full((bucket, TOP_K), 9, dtype=torch.int64, device=x.device),
            torch.full((bucket, TOP_K), -1.0, dtype=torch.float32, device=x.device),
            torch.empty((bucket, HIDDEN // 2), dtype=torch.uint8, device=x.device),
            torch.empty((bucket, HIDDEN // 16), dtype=torch.uint8, device=x.device),
        )
        mx = None
        if with_mx:
            mx = (
                torch.empty_like(x, dtype=torch.float8_e4m3fn),
                torch.full((mx_scale_bytes,), 255, dtype=torch.uint8, device=x.device),
            )
        hist = torch.zeros(NUM_EXPERTS, dtype=torch.int32, device=x.device)
        if override is None:
            override = router_logit_partials(x, gate) if use_partials else logits
        result = rq.dsv4_route_nvfp4_quant(
            override,
            bias,
            x,
            scale,
            TOP_K,
            SCALING,
            torch.float32,
            staged=staged,
            mxfp8=mx,
            counters=(hist, present, bound, count_rows, 1),
            slot_of_expert=replicas,
            replicas=True,
            live_row_word=word,
            native_sm103=native,
        )
        routed_weights = staged[1].flatten()[:NUM_EXPERTS].view(1, NUM_EXPERTS)
        downstream = rq.dsv4_route(routed_weights, bias, TOP_K, SCALING, torch.float32, HIDDEN)
        return (*result[:4], *downstream[:2], staged[0], staged[1], *(mx or ()), hist)

    def check_outputs(got: tuple[torch.Tensor, ...], ref: tuple[torch.Tensor, ...]) -> None:
        # Expert IDs, replica slots and counts are discrete. Compare weights numerically,
        # including the staged buffer beyond the live rows.
        for i in (0, 4, 6, -1):
            torch.testing.assert_close(got[i], ref[i])
        for i in (1, 5, 7):
            torch.testing.assert_close(got[i], ref[i], rtol=1e-4, atol=2e-5, equal_nan=True)
        assert_nvfp4_close(got[2], got[3], ref[2], ref[3], scale)
        if with_mx:
            assert_mxfp8_close(got[8], got[9], ref[8], ref[9])

    native_calls: list[bool] = []
    op = torch.ops.trtllm.sm103_lowm_route_quant

    def spy(*op_args: Any) -> None:
        native_calls.append(op_args[-3])
        op(*op_args)

    monkeypatch.setattr(torch.ops.trtllm, "sm103_lowm_route_quant", spy)
    run(native=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run(native=True)
    x[2, :32] = 1
    graph.replay()
    expected = run(native=False)
    assert native_calls == ([True, True] if expect_native else [])

    check_outputs(actual, expected)
    assert actual[-1].sum().item() > 0
    present.zero_()
    graph.replay()
    assert torch.count_nonzero(actual[-1]).item() == 0

    if num_tokens == 1536:
        # Keep the logits aligned so only the upper row bound rules out the native kernel.
        above, _, x_above, _ = _inputs(1537, seed=18)
        native_calls.clear()
        rq.dsv4_route_nvfp4_quant(
            above, bias, x_above, scale, TOP_K, SCALING, torch.float32, native_sm103=True
        )
        assert not native_calls

    if num_tokens == 1281:
        # Isolate the split guard from the row guard. Only the last two partials carry logits.
        parts = torch.zeros((4, *logits.shape), device=x.device, dtype=torch.float32)
        parts[2:].normal_(generator=generator)
        four = RouterLogitPartials(parts)
        native_calls.clear()
        check_outputs(run(True, four), run(False, parts[2] + parts[3]))
        assert not native_calls


@pytest.mark.parametrize("num_tokens", [1280, 32768])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_fused_route_quant_is_bitwise_to_unfused(num_tokens, weights_dtype):
    logits, bias, x, global_scale = _inputs(num_tokens)
    routing = _routing(bias)
    expected = _unfused(routing, logits, x, global_scale, weights_dtype)
    _assert_equal(_fused(routing, logits, x, global_scale, weights_dtype), expected)


@torch.inference_mode()
def test_fused_route_quant_ties_nans_and_zero_groups():
    logits, bias, x, global_scale = _inputs(8, seed=1)
    # Ties, NaN and infinite logits, an all-zero group and subnormal inputs.
    logits[0] = 1.0
    logits[1, 5] = float("nan")
    logits[2, :7] = float("inf")
    bias[100:110] = 0.25
    logits[3, 100:110] = 3.0
    x[4, :32] = 0
    x[5, 16:32] = 1e-40
    routing = _routing(bias)
    expected = _unfused(routing, logits, x, global_scale, torch.float32)
    _assert_equal(_fused(routing, logits, x, global_scale, torch.float32), expected)


def _expected_tables(ids: torch.Tensor, tile: int):
    """Each expert's padded rows, the CTA experts and the CTA row limits, in expert order."""
    counts = torch.bincount(ids.flatten().long(), minlength=NUM_EXPERTS).tolist()
    rows, cta_expert, cta_limit, first = {}, [], [], 0
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        ctas = (count + tile - 1) // tile
        rows[expert] = set(range(first * tile, first * tile + count))
        for c in range(ctas):
            cta_expert.append(expert)
            cta_limit.append(min((first + c + 1) * tile, first * tile + count))
        first += ctas
    return rows, cta_expert, cta_limit


def _assert_trtllm_gen_layout(ids: torch.Tensor, tables: torch.Tensor):
    """``tables`` are TRTLLM-Gen's routing tables of ``ids``, up to the row order in an expert."""
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import ROUTING_TABLE_TILES

    e2p, p2t, cta_expert, cta_limit, counts = tables.cpu().unbind(1)
    flat = ids.flatten().cpu().tolist()
    for t, tile in enumerate(ROUTING_TABLE_TILES):
        rows, experts, limits = _expected_tables(ids.cpu(), tile)
        num_ctas = len(experts)
        assert counts[t, :2].tolist() == [num_ctas, num_ctas * tile]
        assert cta_expert[t, :num_ctas].tolist() == experts
        assert cta_limit[t, :num_ctas].tolist() == limits
        permuted = e2p[t, : len(flat)].tolist()
        for expert, block in rows.items():
            assert {p for p, e in zip(permuted, flat) if e == expert} == block
        assert [p2t[t, p].item() for p in permuted] == [i // TOP_K for i in range(len(flat))]


def _clustered_inputs(num_tokens, seed=3):
    """Inputs routed to few experts, so experts share tokens and some need several CTAs."""
    logits, bias, x, global_scale = _inputs(num_tokens, seed)
    logits[:, :8] += 12.0
    return logits, bias, x, global_scale


def _route_with_tables(logits, bias, x, global_scale, weights_dtype=torch.bfloat16):
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

    return dsv4_route_nvfp4_quant(
        logits, bias, x, global_scale, TOP_K, SCALING, weights_dtype, with_routing_tables=True
    )


@torch.inference_mode()
def test_routing_tables_replay_in_a_cuda_graph():
    logits, bias, x, global_scale = _clustered_inputs(8, seed=4)
    _route_with_tables(logits, bias, x, global_scale)  # Compile before capture.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        *outputs, tables = _route_with_tables(logits, bias, x, global_scale)
    logits.copy_(torch.randn_like(logits) * 4)
    graph.replay()
    _assert_equal(outputs, _fused(_routing(bias), logits, x, global_scale, torch.bfloat16))
    _assert_trtllm_gen_layout(outputs[0], tables)


@pytest.mark.parametrize("do_finalize", [True, False])
@pytest.mark.parametrize("num_tokens", [1, 8])
@torch.inference_mode()
def test_moe_with_routing_tables_is_bitwise_to_its_own_routing(num_tokens, do_finalize):
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import ROUTING_TABLE_TILES

    torch.manual_seed(7 + num_tokens)
    inter = 576
    ids, weights, x_fp4, x_sf, tables = _route_with_tables(*_inputs(num_tokens, seed=num_tokens))

    def packed(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")

    def scales(*shape):  # E4M3 in [0.25, 2]
        codes = torch.randint(0x28, 0x41, shape, dtype=torch.uint8, device="cuda")
        return codes.view(torch.float8_e4m3fn)

    w13, w13_sf = (
        packed(NUM_EXPERTS, 2 * inter, HIDDEN // 2),
        scales(NUM_EXPERTS, 2 * inter, HIDDEN // 16),
    )
    w2, w2_sf = packed(NUM_EXPERTS, HIDDEN, inter // 2), scales(NUM_EXPERTS, HIDDEN, inter // 16)
    one = torch.full((NUM_EXPERTS,), 1e-4, device="cuda")
    clamp = torch.full((NUM_EXPERTS,), 1e5, device="cuda")
    runner = torch.classes.trtllm.FP4BlockScaleMoERunner(0)

    def run(tactic, routing_tables):
        args = (
            None, None, x_fp4, x_sf.flatten().view(torch.float8_e4m3fn), w13, w13_sf,
            None, None, None, clamp, w2, w2_sf, None, one, one, one, NUM_EXPERTS, TOP_K,
            None, None, inter, 0, NUM_EXPERTS, None, 1, do_finalize, tactic, weights, ids, None,
        )  # fmt: skip
        if routing_tables is None:
            return runner.run_moe(*args)
        return runner.run_moe_routing_tables(*args, routing_tables, list(ROUTING_TABLE_TILES))

    tactics = runner.get_valid_configs(TOP_K, HIDDEN, inter, NUM_EXPERTS, num_tokens)
    assert any(tactic[0] in ROUTING_TABLE_TILES for tactic in tactics)
    for tile in sorted({tactic[0] for tactic in tactics}):
        tactic = next(t for t in tactics if t[0] == tile)
        expected, got = run(tactic, None), run(tactic, tables)
        if do_finalize:
            torch.testing.assert_close(got[0], expected[0], atol=0, rtol=0)
        else:
            if tile in ROUTING_TABLE_TILES:
                # The permutation of a run on the tables is the tables' own, named by tile.
                assert got[2].shape == (0, tile)
                got = [got[0], got[1], tables[ROUTING_TABLE_TILES.index(tile), 0]]
            # Rows of one expert may sit elsewhere in its block: compare them by expanded index.
            e2p = [out[2].flatten()[: num_tokens * TOP_K].long() for out in (expected, got)]
            rows = [out[0][e] for out, e in zip((expected, got), e2p)]
            torch.testing.assert_close(rows[1], rows[0], atol=0, rtol=0)


def _assert_same_tables(got, want, ids, top_k, local_start, routing_tiles):
    """Both are TRTLLM-Gen routing tables of ``ids``, up to the row order inside an expert's block."""
    flat = ids.flatten().long()
    n = flat.numel()
    for t, tile in enumerate(routing_tiles):
        num_ctas = int(want[t, 4, 0])
        assert got[t, 4, :2].tolist() == want[t, 4, :2].tolist()
        for row in (2, 3):
            assert torch.equal(got[t, row, :num_ctas], want[t, row, :num_ctas])
        assert torch.equal(got[t, 0, :n] >= 0, want[t, 0, :n] >= 0)
        here = want[t, 0, :n] >= 0
        tokens = torch.arange(n, device=ids.device)[here] // top_k
        for tables in (got, want):
            e2p = tables[t, 0, :n][here].long()
            assert e2p.unique().numel() == e2p.numel()
            assert torch.equal(tables[t, 2, e2p // tile].long(), flat[here] - local_start)
            assert torch.equal(tables[t, 1, e2p].long(), tokens)


@pytest.mark.parametrize("scope,num_tokens", [("ep_rank1", 6)])
@torch.inference_mode()
def test_one_cluster_route_matches_the_cute_kernel(scope, num_tokens, monkeypatch):
    """The one-cluster kernel gives the CuTe DSL kernel's routing, NVFP4 input and routing tables (rows of an
    expert in any order), eager and replayed in a CUDA graph."""
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_route_one
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import (
        ROUTING_TABLE_TILES,
        dsv4_route,
        dsv4_route_nvfp4_quant,
    )

    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("the one-cluster route kernel targets SM100/SM103")
    kwargs, local_start = {}, 0
    if scope.startswith("ep_rank"):
        local_start = int(scope[-1]) * (NUM_EXPERTS // 2)
        kwargs = {"local_experts": (local_start, NUM_EXPERTS // 2)}
    logits, bias, x, global_scale = _clustered_inputs(num_tokens, seed=10 + num_tokens)
    # Ties, NaN, infinite and very negative logits.
    logits[0, 40:60] = 2.0
    if num_tokens > 2:
        logits[1, 7] = float("nan")
        logits[2, 300:305] = float("inf")
        logits[num_tokens - 1, ::3] = -100.0
    launched = []
    launch = dsv4_route_one.route_one
    monkeypatch.setattr(
        dsv4_route_one, "route_one", lambda *a, **k: launched.append(1) or launch(*a, **k)
    )

    def run(one_cluster, route_only, weights_dtype):
        if route_only:
            return dsv4_route(
                logits,
                bias,
                TOP_K,
                SCALING,
                weights_dtype,
                HIDDEN,
                with_routing_tables=True,
                one_cluster=one_cluster,
                **kwargs,
            )
        return dsv4_route_nvfp4_quant(
            logits, bias, x, global_scale, TOP_K, SCALING, weights_dtype, with_routing_tables=True,
            one_cluster=one_cluster, **kwargs,
        )  # fmt: skip

    for route_only, weights_dtype in ((True, torch.float32), (False, torch.bfloat16)):
        *want, want_tables = run(False, route_only, weights_dtype)
        assert not launched
        *got, got_tables = run(True, route_only, weights_dtype)
        assert len(launched) == 1
        launched.clear()
        _assert_equal(got, want)
        _assert_same_tables(
            got_tables, want_tables, got[0], TOP_K, local_start, ROUTING_TABLE_TILES
        )

    # Captured once, replayed on new logits written into the captured input.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        *captured, captured_tables = run(True, True, torch.float32)
    logits.copy_(torch.randn_like(logits) * 4)
    graph.replay()
    *want, want_tables = run(False, True, torch.float32)
    _assert_equal(captured, want)
    _assert_same_tables(
        captured_tables, want_tables, captured[0], TOP_K, local_start, ROUTING_TABLE_TILES
    )


@pytest.mark.parametrize(
    "num_tokens,num_experts,top_k,hidden,splits,weights_dtype",
    [
        (1, 384, 6, 5120, 10, torch.bfloat16),
        (24, 384, 6, 5120, 8, torch.float32),
        (48, 384, 6, 5120, 8, torch.bfloat16),
        (256, 384, 6, 5120, 4, torch.float32),
        (16, 256, 8, 4096, 8, torch.bfloat16),
        (12, 128, 4, 2048, 2, torch.float32),
    ],
)
@torch.inference_mode()
def test_sm103_splitk_route_quant_is_bitwise_and_cuda_graph_safe(
    num_tokens, num_experts, top_k, hidden, splits, weights_dtype, monkeypatch
):
    """SM103 M-way parallel Split-K Route+Quant is bitwise identical to the CuTe DSL kernel
    across splits, parameterized (E, H, K), staged tail clearing, live_row_word drops, counters,
    and CUDA graph replay."""
    from tensorrt_llm._torch.custom_ops import router_logit_partials as rlp
    from tensorrt_llm._torch.moe.fused_moe.trtllm_gen import decode_moe
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant
    from tensorrt_llm._utils import get_sm_version

    if get_sm_version() != 103 or not decode_moe.sm103_lowm_moe_supported():
        pytest.skip("Requires SM103 (GB300) GPU with native low-M MoE kernels built")

    orig_rq = torch.ops.trtllm.sm103_lowm_route_quant
    native_calls = 0

    def _spy_rq(*op_args, **op_kwargs):
        nonlocal native_calls
        native_calls += 1
        return orig_rq(*op_args, **op_kwargs)

    monkeypatch.setattr(torch.ops.trtllm, "sm103_lowm_route_quant", _spy_rq)

    gen = torch.Generator(device="cuda").manual_seed(42 + num_tokens + num_experts + splits)
    parts = torch.randn(splits, num_tokens, num_experts, device="cuda", generator=gen) * 1.5
    if num_tokens >= 6:
        parts[0, 0] = 0.5
        parts[0, 1, 3] = float("nan")
        parts[0, 2, : top_k + 2] = float("inf")
    bias = torch.randn(num_experts, device="cuda", generator=gen) * 0.5
    x = (torch.randn(num_tokens, hidden, device="cuda", generator=gen) * 3).bfloat16()
    if num_tokens >= 6:
        x[3, :32] = 0
        x[4, 16:32] = 1e-40
        x[5, 32:48] = float("nan")
    global_scale = torch.tensor([448.0 * 6.0 / 20.0], device="cuda")

    bucket = num_tokens + 17
    staged_ids_sm103 = torch.full((bucket, top_k), 99, dtype=torch.int32, device="cuda")
    staged_w_sm103 = torch.full((bucket, top_k), 7.0, dtype=weights_dtype, device="cuda")
    staged_fp4_sm103 = torch.empty((bucket, hidden // 2), dtype=torch.uint8, device="cuda")
    staged_sf_sm103 = torch.empty((bucket, hidden // 16), dtype=torch.uint8, device="cuda")
    hist_sm103 = torch.zeros(num_experts, dtype=torch.int32, device="cuda")
    flag = torch.ones(1, dtype=torch.int32, device="cuda")
    bound = torch.tensor([num_tokens], dtype=torch.int32, device="cuda")
    slot = torch.randperm(num_experts, dtype=torch.int32, device="cuda", generator=gen)

    staged_ids_ref = staged_ids_sm103.clone()
    staged_w_ref = staged_w_sm103.clone()
    staged_fp4_ref = torch.empty_like(staged_fp4_sm103)
    staged_sf_ref = torch.empty_like(staged_sf_sm103)
    hist_ref = torch.zeros_like(hist_sm103)

    partials = rlp.RouterLogitPartials(parts)
    got = dsv4_route_nvfp4_quant(
        partials,
        bias,
        x,
        global_scale,
        top_k,
        SCALING,
        weights_dtype,
        staged=(staged_ids_sm103, staged_w_sm103, staged_fp4_sm103, staged_sf_sm103),
        slot_of_expert=slot,
        counters=(hist_sm103, flag, bound, None, 0),
        native_sm103=True,
    )
    assert native_calls == 1
    # Default native_sm103=False stays strictly on the stock CuTe DSL kernel.
    want = dsv4_route_nvfp4_quant(
        partials,
        bias,
        x,
        global_scale,
        top_k,
        SCALING,
        weights_dtype,
        staged=(staged_ids_ref, staged_w_ref, staged_fp4_ref, staged_sf_ref),
        slot_of_expert=slot,
        counters=(hist_ref, flag, bound, None, 0),
    )
    assert native_calls == 1
    _assert_equal(got[:4], want[:4])
    _assert_equal(
        (staged_ids_sm103, staged_w_sm103, hist_sm103), (staged_ids_ref, staged_w_ref, hist_ref)
    )
    int_view = torch.int16 if weights_dtype == torch.bfloat16 else torch.int32
    assert torch.equal(got[1].view(int_view), want[1].view(int_view))
    assert torch.equal(staged_w_sm103.view(int_view), staged_w_ref.view(int_view))

    # CUDA Graph capture & replay on two representative sizes.
    if num_tokens in (1, 48):
        prev_calls = native_calls
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_got = dsv4_route_nvfp4_quant(
                rlp.RouterLogitPartials(parts),
                bias,
                x,
                global_scale,
                top_k,
                SCALING,
                weights_dtype,
                native_sm103=True,
            )
        assert native_calls == prev_calls + 1
        parts.copy_(torch.randn(parts.shape, device="cuda", generator=gen) * 1.5)
        x.copy_((torch.randn(x.shape, device="cuda", generator=gen) * 3).bfloat16())
        graph.replay()
        cg_want = dsv4_route_nvfp4_quant(
            rlp.RouterLogitPartials(parts), bias, x, global_scale, top_k, SCALING, weights_dtype
        )
        assert native_calls == prev_calls + 1
        _assert_equal(cg_got[:4], cg_want[:4])
        assert torch.equal(cg_got[1].view(int_view), cg_want[1].view(int_view))
        # Also verify native_sm103=True fails closed to CuTe when SM103 support is false.
        with monkeypatch.context() as mp:
            mp.setattr(decode_moe, "sm103_lowm_moe_supported", lambda *_a, **_kw: False)
            fb_want = dsv4_route_nvfp4_quant(
                rlp.RouterLogitPartials(parts),
                bias,
                x,
                global_scale,
                top_k,
                SCALING,
                weights_dtype,
                native_sm103=True,
            )
        assert native_calls == prev_calls + 1
        _assert_equal(fb_want[:4], cg_want[:4])

    if num_tokens == 24 and num_experts == 384:
        # Cover int64 staged_ids, 2-replica mapping, count_flag/count_bound/count_rows, and live_row_word.
        meta = []
        slots = []
        for e in range(num_experts):
            off = len(slots)
            meta.append((2 << 16) | off)
            slots.extend([e, num_experts + e])
        replica_table = torch.tensor(meta + slots, dtype=torch.int32, device="cuda")
        row_offset = 5
        count_rows = torch.zeros(row_offset + num_tokens + 4, dtype=torch.int8, device="cuda")
        count_rows[row_offset : row_offset + num_tokens : 2] = 1
        bound_half = torch.tensor([row_offset + num_tokens // 2], dtype=torch.int32, device="cuda")
        flag_off = torch.zeros(1, dtype=torch.int32, device="cuda")
        for use_flag, use_bound in ((flag, bound_half), (flag_off, bound_half)):
            s_ids_64_got = torch.full((bucket, top_k), 99, dtype=torch.int64, device="cuda")
            s_w_got = torch.full((bucket, top_k), 7.0, dtype=weights_dtype, device="cuda")
            s_fp4_got = torch.empty((bucket, hidden // 2), dtype=torch.uint8, device="cuda")
            s_sf_got = torch.empty((bucket, hidden // 16), dtype=torch.uint8, device="cuda")
            h_got = torch.zeros(num_experts, dtype=torch.int32, device="cuda")
            s_ids_64_ref = s_ids_64_got.clone()
            s_w_ref = s_w_got.clone()
            s_fp4_ref = torch.empty_like(s_fp4_got)
            s_sf_ref = torch.empty_like(s_sf_got)
            h_ref = torch.zeros_like(h_got)

            prev_calls = native_calls
            rep_got = dsv4_route_nvfp4_quant(
                partials,
                bias,
                x,
                global_scale,
                top_k,
                SCALING,
                weights_dtype,
                staged=(s_ids_64_got, s_w_got, s_fp4_got, s_sf_got),
                slot_of_expert=replica_table,
                replicas=True,
                counters=(h_got, use_flag, use_bound, count_rows, row_offset),
                native_sm103=True,
            )
            assert native_calls == prev_calls + 1
            rep_want = dsv4_route_nvfp4_quant(
                partials,
                bias,
                x,
                global_scale,
                top_k,
                SCALING,
                weights_dtype,
                staged=(s_ids_64_ref, s_w_ref, s_fp4_ref, s_sf_ref),
                slot_of_expert=replica_table,
                replicas=True,
                counters=(h_ref, use_flag, use_bound, count_rows, row_offset),
            )
            assert native_calls == prev_calls + 1
            _assert_equal(rep_got[:4], rep_want[:4])
            _assert_equal(
                (s_ids_64_got, s_w_got, s_fp4_got[:num_tokens], s_sf_got[:num_tokens], h_got),
                (s_ids_64_ref, s_w_ref, s_fp4_ref[:num_tokens], s_sf_ref[:num_tokens], h_ref),
            )
            assert int(s_ids_64_got[0, 0].item()) == int(rep_got[0][0, 0].item())
            assert int(s_ids_64_got[1, 0].item()) == int(rep_got[0][1, 0].item()) + num_experts

        # Live-row word drop (all, partial, none) in a captured staged CUDA graph.
        lw_word = torch.tensor([(8 << 16) | 8], dtype=torch.int32, device="cuda")
        lw_ids_got = torch.full((bucket, top_k), 99, dtype=torch.int32, device="cuda")
        lw_w_got = torch.full((bucket, top_k), 7.0, dtype=weights_dtype, device="cuda")
        lw_fp4_got = torch.empty((bucket, hidden // 2), dtype=torch.uint8, device="cuda")
        lw_sf_got = torch.empty((bucket, hidden // 16), dtype=torch.uint8, device="cuda")
        lw_hist_got = torch.zeros(num_experts, dtype=torch.int32, device="cuda")
        lw_graph = torch.cuda.CUDAGraph()
        prev_calls = native_calls
        with torch.cuda.graph(lw_graph):
            lw_ret_got = dsv4_route_nvfp4_quant(
                partials,
                bias,
                x,
                global_scale,
                top_k,
                SCALING,
                weights_dtype,
                staged=(lw_ids_got, lw_w_got, lw_fp4_got, lw_sf_got),
                slot_of_expert=slot,
                counters=(lw_hist_got, flag, bound, None, 0),
                live_row_word=lw_word,
                native_sm103=True,
            )
        assert native_calls == prev_calls + 1
        for real_reqs, total_reqs, expected_live in ((8, 8, 24), (5, 8, 15), (0, 8, 0)):
            lw_word.fill_((total_reqs << 16) | real_reqs)
            lw_ids_got.fill_(99)
            lw_w_got.fill_(7.0)
            lw_hist_got.zero_()
            lw_graph.replay()
            lw_ids_ref = torch.full_like(lw_ids_got, 99)
            lw_w_ref = torch.full_like(lw_w_got, 7.0)
            lw_fp4_ref = torch.empty_like(lw_fp4_got)
            lw_sf_ref = torch.empty_like(lw_sf_got)
            lw_hist_ref = torch.zeros_like(lw_hist_got)
            lw_ret_ref = dsv4_route_nvfp4_quant(
                partials,
                bias,
                x,
                global_scale,
                top_k,
                SCALING,
                weights_dtype,
                staged=(lw_ids_ref, lw_w_ref, lw_fp4_ref, lw_sf_ref),
                slot_of_expert=slot,
                counters=(lw_hist_ref, flag, bound, None, 0),
                live_row_word=lw_word,
            )
            _assert_equal(lw_ret_got[:4], lw_ret_ref[:4])
            _assert_equal(
                (
                    lw_ids_got,
                    lw_w_got,
                    lw_fp4_got[:num_tokens],
                    lw_sf_got[:num_tokens],
                    lw_hist_got,
                ),
                (
                    lw_ids_ref,
                    lw_w_ref,
                    lw_fp4_ref[:num_tokens],
                    lw_sf_ref[:num_tokens],
                    lw_hist_ref,
                ),
            )
            if expected_live < num_tokens:
                assert torch.all(lw_ids_got[expected_live:] == -1)
                assert torch.all(lw_w_got[expected_live:].view(int_view) == 0)

        # Exercise real router_logit_partials(x, router_weight) producer end-to-end.
        router_w = (torch.randn(num_experts, hidden, device="cuda", generator=gen) * 0.1).bfloat16()
        for m_real in (24, 48):
            x_real = (torch.randn(m_real, hidden, device="cuda", generator=gen) * 0.5).bfloat16()
            assert rlp.applies(x_real, router_w, small_m=True)
            real_partials = rlp.router_logit_partials(x_real, router_w)
            assert real_partials.parts.shape[0] == rlp.num_splits(m_real, num_experts)
            prev_calls = native_calls
            e2e_got = dsv4_route_nvfp4_quant(
                real_partials,
                bias,
                x_real,
                global_scale,
                top_k,
                SCALING,
                weights_dtype,
                native_sm103=True,
            )
            assert native_calls == prev_calls + 1
            e2e_want = dsv4_route_nvfp4_quant(
                real_partials, bias, x_real, global_scale, top_k, SCALING, weights_dtype
            )
            _assert_equal(e2e_got[:4], e2e_want[:4])
            if m_real == 48:
                # Sliced partials keep the parent's 48-row split stride (scheduler chunking).
                prev_calls = native_calls
                sl_got = dsv4_route_nvfp4_quant(
                    real_partials[24:48],
                    bias,
                    x_real[24:48],
                    global_scale,
                    top_k,
                    SCALING,
                    weights_dtype,
                    native_sm103=True,
                )
                assert native_calls == prev_calls + 1
                sl_want = dsv4_route_nvfp4_quant(
                    real_partials[24:48],
                    bias,
                    x_real[24:48],
                    global_scale,
                    top_k,
                    SCALING,
                    weights_dtype,
                )
                _assert_equal(sl_got[:4], sl_want[:4])


# Zero tokens compile and launch nothing, so one split count covers them.
@pytest.mark.parametrize(
    "num_tokens, splits",
    [(0, 2)] + [(num_tokens, splits) for num_tokens in (65, 256, 1280) for splits in (2, 4, 8)],
)
@torch.inference_mode()
def test_route_only_sums_router_partials_in_fixed_order(num_tokens, splits):
    from tensorrt_llm._torch.custom_ops.router_logit_partials import RouterLogitPartials
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route

    _, bias, _, _ = _inputs(num_tokens)
    parts = torch.randn((splits, num_tokens, NUM_EXPERTS), device="cuda")
    expected_logits = parts[0].clone()
    for part in parts[1:]:
        expected_logits.add_(part)
    expected = _routing(bias).apply(expected_logits)
    ids, weights, tables = dsv4_route(
        RouterLogitPartials(parts), bias, TOP_K, SCALING, torch.float32, HIDDEN
    )
    assert tables is None
    _assert_equal((ids, weights), expected)


@pytest.mark.parametrize("splits", [2, 4, 8])
@torch.inference_mode()
def test_route_only_sums_a_row_slice_of_router_partials(splits):
    """A scheduler's row chunk: 1281 rows (past the CTA scoring) sliced out of a larger split tensor,
    so each split keeps the parent's stride."""
    from tensorrt_llm._torch.custom_ops.router_logit_partials import RouterLogitPartials
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route

    _, bias, _, _ = _inputs(1281)
    parent = torch.randn((splits, 2048, NUM_EXPERTS), device="cuda")
    parts = parent[:, 320 : 320 + 1281]
    assert parts.stride(0) == 2048 * NUM_EXPERTS
    expected_logits = parts[0].clone()
    for part in parts[1:]:
        expected_logits.add_(part)
    expected = _routing(bias).apply(expected_logits)
    ids, weights, tables = dsv4_route(
        RouterLogitPartials(parts), bias, TOP_K, SCALING, torch.float32, HIDDEN
    )
    assert tables is None
    _assert_equal((ids, weights), expected)


@torch.inference_mode()
def test_route_only_adds_router_partials_in_split_order():
    """FP32 adds ``[2**24, 1, -2**24, 0]`` in split order to 0, and to 1 when the first and third
    add first; that difference decides the last pick between the candidate and its rival."""
    from tensorrt_llm._torch.custom_ops.router_logit_partials import RouterLogitPartials
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route

    hot, candidate, rival = list(range(TOP_K - 1)), TOP_K - 1, TOP_K
    parts = torch.zeros((4, 1, NUM_EXPERTS), device="cuda")
    parts[0, 0] = -5.0
    parts[0, 0, hot] = 5.0
    parts[0, 0, rival] = 0.5
    parts[:, 0, candidate] = torch.tensor([2.0**24, 1.0, -(2.0**24), 0.0], device="cuda")
    bias = torch.zeros(NUM_EXPERTS, device="cuda")
    ids, weights, tables = dsv4_route(
        RouterLogitPartials(parts), bias, TOP_K, SCALING, torch.float32, HIDDEN
    )
    assert tables is None
    assert sorted(ids[0].tolist()) == [*hot, rival]
    _assert_equal((ids, weights), _routing(bias).apply(parts[0] + parts[1] + parts[2] + parts[3]))


@pytest.mark.parametrize("num_tokens", [0, 65, 1280])
@torch.inference_mode()
def test_route_only_runs_a_deferred_router_gemm(num_tokens):
    """A ``DeferredRouterGemm`` (SM103 large batches) carries the BF16 router input, not logits:
    the route-only launch (adaptive EPLB's fallback route) runs its router GEMM first."""
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_fused_router_quant import DeferredRouterGemm
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route

    _, bias, x, _ = _inputs(num_tokens)
    weight = (torch.randn(NUM_EXPERTS, HIDDEN, device="cuda") * 0.02).bfloat16()
    deferred = DeferredRouterGemm(x, weight)
    # The reference GEMM on the original operands, not the helper dsv4_route calls.
    if num_tokens:
        logits = torch.ops.trtllm.dsv3_router_gemm_op(
            x, weight.t(), bias=None, out_dtype=torch.float32
        )
    else:
        logits = torch.empty((0, NUM_EXPERTS), dtype=torch.float32, device="cuda")
    expected = _routing(bias).apply(logits)
    ids, weights, tables = dsv4_route(deferred, bias, TOP_K, SCALING, torch.float32, HIDDEN)
    assert tables is None
    _assert_equal((ids, weights), expected)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="SM103 non-table PDL specialization test requires SM 10.3",
)
@torch.inference_mode()
def test_large_batch_pdl_warp_scoring_has_no_exit_barrier(tmp_path, monkeypatch):
    """Large-batch SM103 non-table PDL launches wait on upstream grids without stalling idle warps
    on a CTA exit barrier or emitting an explicit launch_dependents signal."""
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_route_quant as rq
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import (
        dsv4_route,
        dsv4_route_nvfp4_quant,
    )

    num_tokens = rq.CTA_SCORING_MAX_TOKENS + 768
    logits_a, bias_a, x_a, global_scale = _inputs(num_tokens, seed=41)
    logits_b, bias_b, x_b, _ = _inputs(num_tokens, seed=42)
    downstream_logits = logits_a[:64].contiguous()

    orig_cute_compile = rq.cute.compile
    dump_idx = 0
    dumped_dirs = []

    def _compile_with_ptx(*args, **kwargs):
        nonlocal dump_idx
        sub = tmp_path / f"k_{dump_idx}"
        sub.mkdir()
        dump_idx += 1
        dumped_dirs.append(sub)
        opts = kwargs.get("options", "")
        kwargs["options"] = f"{opts} --keep-ptx --dump-dir {sub}".strip()
        return orig_cute_compile(*args, **kwargs)

    rq._compile.cache_clear()
    try:
        monkeypatch.setattr(rq, "TRTLLM_ENABLE_PDL", True)
        monkeypatch.setattr(rq.cute, "compile", _compile_with_ptx)

        logits_buf = logits_a.clone()
        bias_buf = bias_a.clone()
        x_buf = x_a.clone()

        # Warm both kernels before CUDA Graph capture; first call compiles warp-scored route+quant.
        dsv4_route_nvfp4_quant(
            logits_buf, bias_buf, x_buf, global_scale, TOP_K, SCALING, torch.bfloat16
        )
        dsv4_route(downstream_logits, bias_buf, TOP_K, SCALING, torch.bfloat16, HIDDEN)
        torch.cuda.synchronize()

        assert len(dumped_dirs) == 2
        ptx_files = sorted(dumped_dirs[0].glob("*.ptx"))
        assert len(ptx_files) == 1
        ptx = ptx_files[0].read_text()
        assert "griddepcontrol.wait;" in ptx
        assert "griddepcontrol.launch_dependents" not in ptx
        assert "bar.sync" not in ptx

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = dsv4_route_nvfp4_quant(
                logits_buf, bias_buf, x_buf, global_scale, TOP_K, SCALING, torch.bfloat16
            )
            got_route = dsv4_route(
                downstream_logits, bias_buf, TOP_K, SCALING, torch.bfloat16, HIDDEN
            )

        logits_buf.copy_(logits_b)
        bias_buf.copy_(bias_b)
        x_buf.copy_(x_b)
        downstream_logits.copy_(logits_b[:64])
        graph.replay()
        torch.cuda.synchronize()

        routing_b = _routing(bias_b)
        _assert_equal(got[:4], _unfused(routing_b, logits_b, x_b, global_scale, torch.bfloat16))
        want_ids, want_weights = routing_b.apply(logits_b[:64])
        _assert_equal(got_route[:2], (want_ids, want_weights.to(torch.bfloat16)))
    finally:
        rq._compile.cache_clear()

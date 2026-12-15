# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM103 2-CTA CuTe-DSL FusedRouterV4 (accuracy, CUDA Graph PDL replay, fallback)."""

from typing import Any

import pytest
import torch

from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_AVAILABLE

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (10, 3)
    or not IS_CUTLASS_DSL_AVAILABLE,
    reason="Requires SM103 (GB300) and CuTe DSL",
)

# DeepSeek-V4.1 shape: 384 experts, hidden 5120, top-6, routed scaling 2.5.
NUM_EXPERTS = 384
HIDDEN_SIZE = 5120
TOP_K = 6
ROUTED_SCALING_FACTOR = 2.5


def _make_inputs(
    num_tokens: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(num_tokens, HIDDEN_SIZE, device="cuda", generator=gen) * 0.5).bfloat16()
    weight = (torch.randn(NUM_EXPERTS, HIDDEN_SIZE, device="cuda", generator=gen) * 0.1).bfloat16()
    bias = torch.randn(NUM_EXPERTS, device="cuda", generator=gen) * 0.25
    global_scale = torch.tensor([448.0 * 6.0 / 20.0], dtype=torch.float32, device="cuda")
    return x, weight, bias, global_scale


def _stock_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.ops.trtllm.dsv3_router_gemm_op(x, weight.t(), bias=None, out_dtype=torch.float32)


def _assert_routing_close(
    got_ids: torch.Tensor,
    got_weights: torch.Tensor,
    want_ids: torch.Tensor,
    want_weights: torch.Tensor,
    weights_dtype: torch.dtype,
    *,
    stock_logits: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> None:
    # tcgen05 MMA accumulates BF16->FP32 in a different K order than cuBLASLt and uses
    # ex2.approx/lg2.approx softplus, which can only swap picks on near-tied experts.
    exact_rows = (got_ids == want_ids).all(dim=1)
    assert exact_rows.float().mean().item() >= 0.995
    mismatched = ~exact_rows
    if mismatched.any() and stock_logits is not None and bias is not None:
        keys = torch.sqrt(torch.nn.functional.softplus(stock_logits[mismatched].float())) + bias
        got_k = torch.gather(keys, 1, got_ids[mismatched].long())
        want_k = torch.gather(keys, 1, want_ids[mismatched].long())
        assert (got_k - want_k).abs().max().item() < 5e-3
    atol = 2e-2 if weights_dtype == torch.bfloat16 else 2e-5
    rtol = 1e-2 if weights_dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(
        got_weights[exact_rows], want_weights[exact_rows], atol=atol, rtol=rtol
    )


@pytest.mark.parametrize(
    "num_tokens,bucket_rows,weights_dtype,with_staged_mxfp8_count",
    [
        # Exact threshold & 256-row multiple (32 clusters), unstaged FP32 weights.
        (8192, 8192, torch.float32, False),
        # Non-256 multiple (partial last CTA + empty peer CTA + host tail clear), staged int64,
        # slot remap, warmup route counters, and MXFP8 shared-expert quantization.
        (8300, 8704, torch.float32, True),
        # 3-tile persistent grid (150 > 2*74 clusters: exercises tile_iter 0->1->2 phase wrap,
        # producer tail, and epilogue async-proxy fence), BF16 weights.
        (38400, 38400, torch.bfloat16, False),
    ],
)
@torch.inference_mode()
def test_fused_router_quant_parity_with_stock(
    num_tokens: int,
    bucket_rows: int,
    weights_dtype: torch.dtype,
    with_staged_mxfp8_count: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_fused_router_quant as frq
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

    x, weight, bias, global_scale = _make_inputs(num_tokens, seed=num_tokens)
    stock_logits = _stock_logits(x, weight)

    calls = []
    orig_fused = frq.fused_router_gemm_quant_route

    def _spy(*args, **kwargs):
        ran = orig_fused(*args, **kwargs)
        calls.append(ran)
        return ran

    monkeypatch.setattr(frq, "fused_router_gemm_quant_route", _spy)

    if with_staged_mxfp8_count:
        perm = torch.randperm(NUM_EXPERTS, dtype=torch.int32, device="cuda")

        def _alloc_bundle():
            staged = (
                torch.full((bucket_rows, TOP_K), 77, dtype=torch.int64, device="cuda"),
                torch.full((bucket_rows, TOP_K), 9.0, dtype=weights_dtype, device="cuda"),
                torch.empty((bucket_rows, HIDDEN_SIZE // 2), dtype=torch.uint8, device="cuda"),
                torch.empty((bucket_rows, HIDDEN_SIZE // 16), dtype=torch.uint8, device="cuda"),
            )
            x_fp8 = torch.empty(
                (bucket_rows, HIDDEN_SIZE), dtype=torch.float8_e4m3fn, device="cuda"
            )
            x_sf8 = torch.zeros(
                ((bucket_rows + 127) // 128 * 128 * HIDDEN_SIZE // 32,),
                dtype=torch.uint8,
                device="cuda",
            )
            hist = torch.zeros((NUM_EXPERTS,), dtype=torch.int32, device="cuda")
            flag = torch.ones((1,), dtype=torch.int32, device="cuda")
            bound = torch.tensor([num_tokens - 10], dtype=torch.int32, device="cuda")
            mask = torch.ones((num_tokens,), dtype=torch.int8, device="cuda")
            mask[::17] = 0
            return staged, (x_fp8, x_sf8), (hist, flag, bound, mask, 0)

        got_staged, got_mxfp8, got_counters = _alloc_bundle()
        ref_staged, ref_mxfp8, ref_counters = _alloc_bundle()

        got_ids, got_w, got_fp4, got_sf, got_tables = dsv4_route_nvfp4_quant(
            frq.DeferredRouterGemm(x, weight),
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            weights_dtype,
            staged=got_staged,
            slot_of_expert=perm,
            counters=got_counters,
            mxfp8=got_mxfp8,
        )
        assert calls == [True]
        assert got_tables is None

        ref_ids, ref_w, ref_fp4, ref_sf, _ = dsv4_route_nvfp4_quant(
            stock_logits,
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            weights_dtype,
            staged=ref_staged,
            slot_of_expert=perm,
            counters=ref_counters,
            mxfp8=ref_mxfp8,
        )

        # Quantization outputs are 100% bitwise identical.
        torch.testing.assert_close(got_fp4, ref_fp4, atol=0, rtol=0)
        torch.testing.assert_close(got_sf, ref_sf, atol=0, rtol=0)
        torch.testing.assert_close(
            got_mxfp8[0][:num_tokens].view(torch.uint8),
            ref_mxfp8[0][:num_tokens].view(torch.uint8),
            atol=0,
            rtol=0,
        )
        valid_sf8_bytes = ((num_tokens + 127) // 128) * 128 * (HIDDEN_SIZE // 32)
        torch.testing.assert_close(
            got_mxfp8[1][:valid_sf8_bytes], ref_mxfp8[1][:valid_sf8_bytes], atol=0, rtol=0
        )

        # Routing parity, remapped staged IDs, tail clearing, and route counters.
        _assert_routing_close(
            got_ids, got_w, ref_ids, ref_w, weights_dtype, stock_logits=stock_logits, bias=bias
        )
        expected_slots = torch.index_select(perm, 0, got_ids.reshape(-1)).view(num_tokens, TOP_K)
        torch.testing.assert_close(got_staged[0][:num_tokens], expected_slots.to(torch.int64))
        assert (got_staged[0][num_tokens:] == -1).all()
        assert (got_staged[1][num_tokens:] == 0.0).all()
        # Verify counter histogram matches counted rows of got_ids exactly.
        counted_mask = got_counters[3].bool()
        counted_mask[num_tokens - 10 :] = False
        expected_hist = torch.bincount(
            got_ids[counted_mask].reshape(-1).long(), minlength=NUM_EXPERTS
        ).to(torch.int32)
        torch.testing.assert_close(got_counters[0], expected_hist, atol=0, rtol=0)
    else:
        got_ids, got_w, got_fp4, got_sf, got_tables = dsv4_route_nvfp4_quant(
            frq.DeferredRouterGemm(x, weight),
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            weights_dtype,
        )
        assert calls == [True]
        assert got_tables is None

        ref_ids, ref_w, ref_fp4, ref_sf, _ = dsv4_route_nvfp4_quant(
            stock_logits,
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            weights_dtype,
        )
        torch.testing.assert_close(got_fp4, ref_fp4, atol=0, rtol=0)
        torch.testing.assert_close(got_sf, ref_sf, atol=0, rtol=0)
        _assert_routing_close(
            got_ids, got_w, ref_ids, ref_w, weights_dtype, stock_logits=stock_logits, bias=bias
        )


@torch.inference_mode()
def test_fused_router_quant_shared_sf_replicas_and_unrouted() -> None:
    """Verify shared_nvfp4_sf 128x4 swizzle (incl. partial final atom), replica hashing, and
    unrouted-row masking in one direct V4 launch."""
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_fused_router_quant as frq

    num_tokens, bucket_rows = 8300, 8704  # 8300 % 128 = 108 live + 20 padded rows in last atom
    x, weight, bias, global_scale = _make_inputs(num_tokens, seed=31)
    # Give each of the four 32-row quarters distinct scale magnitudes to catch quarter swaps.
    quarter = (torch.arange(num_tokens, device="cuda") // 32) % 4
    x.mul_((0.5 + 1.5 * quarter).to(x.dtype).unsqueeze(1))
    # Force expert 0 into top-1 on every routed row so replica hashing is deterministic.
    bias = bias.clone()
    bias[0] = 50.0

    # Replica table: expert 0 has 3 copies -> slots [500, 501, 502]; others have 1 copy -> [e].
    header = torch.empty(NUM_EXPERTS, dtype=torch.int32, device="cuda")
    payload = torch.empty(NUM_EXPERTS + 2, dtype=torch.int32, device="cuda")
    header[0] = (3 << 16) | 0
    payload[0:3] = torch.tensor([500, 501, 502], dtype=torch.int32, device="cuda")
    other = torch.arange(1, NUM_EXPERTS, dtype=torch.int32, device="cuda")
    header[1:] = (1 << 16) | (other + 2)
    payload[3:] = other
    replica_table = torch.cat([header, payload]).contiguous()

    unrouted_u8 = torch.zeros(num_tokens, dtype=torch.uint8, device="cuda")
    unrouted_u8[0] = 1
    unrouted_u8[128] = 1

    ids = torch.empty((num_tokens, TOP_K), dtype=torch.int32, device="cuda")
    weights = torch.full((bucket_rows, TOP_K), 7.0, dtype=torch.float32, device="cuda")
    staged_ids = torch.full((bucket_rows, TOP_K), 99, dtype=torch.int64, device="cuda")
    x_fp4 = torch.empty((num_tokens, HIDDEN_SIZE // 2), dtype=torch.uint8, device="cuda")
    x_sf = torch.empty((num_tokens, HIDDEN_SIZE // 16), dtype=torch.uint8, device="cuda")
    shared_sf = torch.full(
        (((num_tokens + 127) // 128) * 128 * (HIDDEN_SIZE // 16),),
        255,
        dtype=torch.uint8,
        device="cuda",
    )
    hist = torch.zeros(NUM_EXPERTS, dtype=torch.int32, device="cuda")
    flag = torch.ones(1, dtype=torch.int32, device="cuda")
    bound = torch.tensor([-1], dtype=torch.int32, device="cuda")

    ran = frq.fused_router_gemm_quant_route(
        x,
        weight,
        bias,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        ids,
        weights,
        x_fp4,
        x_sf,
        staged_ids=staged_ids,
        slot_of_expert=replica_table,
        replicas=True,
        count_hist=hist,
        count_flag=flag,
        count_bound=bound,
        unrouted_u8=unrouted_u8,
        use_pdl=True,
        shared_nvfp4_sf=shared_sf,
    )
    assert ran is True

    # 1. Shared NVFP4 SF 128x4 atom layout matches padded row-major x_sf byte-for-byte.
    padded_sf = torch.nn.functional.pad(x_sf, (0, 0, 0, -num_tokens % 128))
    ref_shared_sf = (
        padded_sf.view((num_tokens + 127) // 128, 4, 32, HIDDEN_SIZE // 64, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(-1)
        .contiguous()
    )
    torch.testing.assert_close(shared_sf, ref_shared_sf, atol=0, rtol=0)

    # 2. Unrouted rows get -1 IDs and 0.0 weights; adjacent routed rows keep normal outputs.
    for row in (0, 128):
        assert (ids[row] == -1).all()
        assert (staged_ids[row] == -1).all()
        assert (weights[row] == 0.0).all()
    for row in (1, 2, 3, 129):
        assert int(ids[row, 0].item()) == 0
        assert float(weights[row, 0].item()) > 0.0
    assert (staged_ids[num_tokens:] == -1).all()
    assert (weights[num_tokens:] == 0.0).all()

    # 3. Replica hashing maps routed rows picking expert 0 to distinct copies [500, 501, 502].
    routed_rows = ~unrouted_u8.bool()
    assert (ids[routed_rows, 0] == 0).all()
    row_idx = torch.arange(num_tokens, dtype=torch.int64, device="cuda")
    expected_copies = ((row_idx * 0x9E3779B1) & 0xFFFFFFFF) >> 16
    expected_slots = torch.tensor([500, 501, 502], dtype=torch.int64, device="cuda")[
        expected_copies % 3
    ]
    # Rows 1, 2, 10 hash to copies 0, 2, 1 respectively (covering all 3 copies).
    assert staged_ids[1, 0].item() == 500
    assert staged_ids[2, 0].item() == 502
    assert staged_ids[10, 0].item() == 501
    torch.testing.assert_close(staged_ids[:num_tokens][routed_rows, 0], expected_slots[routed_rows])

    # 4. Counter histogram excludes unrouted rows and matches routed picks exactly.
    expected_hist = torch.bincount(ids[routed_rows].reshape(-1).long(), minlength=NUM_EXPERTS).to(
        torch.int32
    )
    torch.testing.assert_close(hist, expected_hist, atol=0, rtol=0)


@pytest.mark.timeout(120, method="thread")
@torch.inference_mode()
def test_fused_router_quant_cuda_graph_replay_pdl_no_deadlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay consecutive V4 launches above the single-wave cluster cap with PDL enabled globally.

    Both V4 launches use stream ordering for their 512-column 2-CTA TMEM allocation. The
    following ``dsv4_route`` still uses PDL. Replay mutates the inputs to verify captured launches.
    """
    from cutlass.cutlass_dsl.cutlass import KernelLauncher

    from tensorrt_llm._torch.moe.fused_moe.mega_moe.shared_expert import shared_activation_buffers
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_fused_router_quant as frq
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_route_quant as rq
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import (
        dsv4_route,
        dsv4_route_nvfp4_quant,
    )

    monkeypatch.setattr(rq, "TRTLLM_ENABLE_PDL", True)
    assert not frq.DSv4FusedRouterGemmQuantRouteV4Kernel(use_pdl=True).use_pdl
    num_tokens = 20480  # 80 clusters > 74 SM103 single-wave cap (persistent loop).
    x, weight, bias, global_scale = _make_inputs(num_tokens, seed=42)
    x_next, _, bias_next, _ = _make_inputs(num_tokens, seed=99)
    x_src = x.clone()
    bias_src = bias.clone()

    def _alloc_staged():
        return (
            torch.full((num_tokens, TOP_K), -1, dtype=torch.int64, device="cuda"),
            torch.zeros((num_tokens, TOP_K), dtype=torch.float32, device="cuda"),
            torch.empty((num_tokens, HIDDEN_SIZE // 2), dtype=torch.uint8, device="cuda"),
            torch.empty((num_tokens, HIDDEN_SIZE // 16), dtype=torch.uint8, device="cuda"),
        )

    staged_a = _alloc_staged()
    staged_b = _alloc_staged()
    downstream_logits = staged_b[1].reshape(-1)[: 32 * NUM_EXPERTS].view(32, NUM_EXPERTS)
    x_fp8, x_sf8 = shared_activation_buffers(num_tokens, HIDDEN_SIZE, x.device)
    deferred = frq.DeferredRouterGemm(x, weight)

    # Observe the actual two-CTA launch during compilation, even if another test warmed V4.
    launch = KernelLauncher.launch
    v4_pdl: list[bool] = []

    def spy_launch(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("cluster") == (2, 1, 1):
            v4_pdl.append(bool(kwargs.get("use_pdl", False)))
        return launch(self, *args, **kwargs)

    monkeypatch.setattr(frq, "_V4_COMPILED_CACHE", {})
    monkeypatch.setattr(KernelLauncher, "launch", spy_launch)
    dsv4_route_nvfp4_quant(
        deferred,
        bias,
        x,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
        staged=staged_a,
        mxfp8=(x_fp8, x_sf8),
    )
    monkeypatch.setattr(KernelLauncher, "launch", launch)
    assert v4_pdl and not any(v4_pdl)
    dsv4_route(downstream_logits, bias, TOP_K, ROUTED_SCALING_FACTOR, torch.float32, HIDDEN_SIZE)
    torch.cuda.synchronize()

    # Capture the producer, two serial V4 launches, and a PDL-enabled router.
    captured_v4: list[tuple[bool, bool]] = []
    orig_fused = frq.fused_router_gemm_quant_route

    def _spy_fused(*args, **kwargs):
        ran = orig_fused(*args, **kwargs)
        captured_v4.append((bool(kwargs.get("use_pdl")), ran))
        return ran

    downstream_pdl: list[bool] = []
    orig_compile = rq._compile

    def _spy_compile(*args, **kwargs):
        downstream_pdl.append(bool(kwargs.get("pdl", False)))
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(frq, "fused_router_gemm_quant_route", _spy_fused)
    monkeypatch.setattr(rq, "_compile", _spy_compile)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x.copy_(x_src)
        bias.copy_(bias_src)
        g1_ids, g1_w, g1_fp4, g1_sf, _ = dsv4_route_nvfp4_quant(
            deferred,
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            torch.float32,
            staged=staged_a,
            mxfp8=(x_fp8, x_sf8),
        )
        g2_ids, g2_w, g2_fp4, g2_sf, _ = dsv4_route_nvfp4_quant(
            deferred,
            bias,
            x,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            torch.float32,
            staged=staged_b,
            mxfp8=(x_fp8, x_sf8),
        )
        pdl_ids, pdl_w, _ = dsv4_route(
            downstream_logits, bias, TOP_K, ROUTED_SCALING_FACTOR, torch.float32, HIDDEN_SIZE
        )
    assert captured_v4 == [(True, True), (True, True)]
    assert downstream_pdl == [True]
    monkeypatch.setattr(frq, "fused_router_gemm_quant_route", orig_fused)
    monkeypatch.setattr(rq, "_compile", orig_compile)

    # Back-to-back replays without host sync between iterations.
    for step in range(96):
        if step == 95:
            x_src.copy_(x_next)
            bias_src.copy_(bias_next)
        graph.replay()
    torch.cuda.synchronize()

    # Replayed outputs on the mutated last step must match eager reference.
    ref_ids, ref_w, ref_fp4, ref_sf, _ = dsv4_route_nvfp4_quant(
        _stock_logits(x_next, weight),
        bias_next,
        x_next,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    for g_ids, g_w, g_fp4, g_sf in (
        (g1_ids, g1_w, g1_fp4, g1_sf),
        (g2_ids, g2_w, g2_fp4, g2_sf),
    ):
        torch.testing.assert_close(g_fp4, ref_fp4, atol=0, rtol=0)
        torch.testing.assert_close(g_sf, ref_sf, atol=0, rtol=0)
        _assert_routing_close(g_ids, g_w, ref_ids, ref_w, torch.float32)
    ref_pdl_ids, ref_pdl_w, _ = dsv4_route(
        downstream_logits, bias_next, TOP_K, ROUTED_SCALING_FACTOR, torch.float32, HIDDEN_SIZE
    )
    torch.testing.assert_close(pdl_ids, ref_pdl_ids, atol=0, rtol=0)
    torch.testing.assert_close(pdl_w, ref_pdl_w, atol=0, rtol=0)


def _assert_same_routing_tables(
    got: torch.Tensor, want: torch.Tensor, ids: torch.Tensor, top_k: int
) -> None:
    """Verify live routing-table entries match ``want`` up to row order inside each expert."""
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import ROUTING_TABLE_TILES

    flat = ids.flatten().long()
    n = flat.numel()
    assert got.shape == want.shape
    for t, tile in enumerate(ROUTING_TABLE_TILES):
        num_ctas = int(want[t, 4, 0].item())
        assert got[t, 4, :2].tolist() == want[t, 4, :2].tolist()
        for row in (2, 3):
            assert torch.equal(got[t, row, :num_ctas], want[t, row, :num_ctas])
        live = want[t, 0, :n] >= 0
        assert torch.equal(got[t, 0, :n] >= 0, live)
        tokens = torch.arange(n, device=ids.device)[live] // top_k
        e2p = got[t, 0, :n][live].long()
        assert e2p.unique().numel() == e2p.numel()
        cta = e2p // tile
        assert (cta < num_ctas).all()
        assert (e2p < got[t, 3, cta].long()).all()
        assert torch.equal(got[t, 2, cta].long(), flat[live])
        assert torch.equal(got[t, 1, e2p].long(), tokens)


@torch.inference_mode()
def test_fused_router_quant_fail_closed_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail-closed fallback to dsv3_router_gemm_op + DSv4RouteNvfp4QuantKernel and guard checks."""
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_fused_router_quant as frq
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_route_quant as rq
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

    # 1. Small M (< FUSED_ROUTER_MIN_ROWS) falls back cleanly.
    x_sm, weight, bias, global_scale = _make_inputs(128, seed=7)
    got = dsv4_route_nvfp4_quant(
        frq.DeferredRouterGemm(x_sm, weight),
        bias,
        x_sm,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    want = dsv4_route_nvfp4_quant(
        _stock_logits(x_sm, weight),
        bias,
        x_sm,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    for g, w in zip(got[:4], want[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)

    # 2. Routing tables + one_cluster and standard table launch (one_cluster=False, pdl=False).
    x_tbl = x_sm[:8].contiguous()
    stock_tbl_logits = _stock_logits(x_tbl, weight)
    want_tbl = dsv4_route_nvfp4_quant(
        stock_tbl_logits,
        bias,
        x_tbl,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.bfloat16,
        with_routing_tables=True,
        one_cluster=True,
    )
    got_tbl = dsv4_route_nvfp4_quant(
        frq.DeferredRouterGemm(x_tbl, weight),
        bias,
        x_tbl,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.bfloat16,
        with_routing_tables=True,
        one_cluster=True,
    )
    for g, w in zip(got_tbl[:4], want_tbl[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)
    assert got_tbl[4] is not None and want_tbl[4] is not None
    _assert_same_routing_tables(got_tbl[4], want_tbl[4], got_tbl[0], TOP_K)

    # Standard table launch (one_cluster=False) must keep pdl=False even with TRTLLM_ENABLE_PDL.
    table_pdl: list[bool] = []
    orig_rq_compile = rq._compile

    def _spy_tbl_compile(*args, **kwargs):
        table_pdl.append(bool(kwargs.get("pdl", False)))
        return orig_rq_compile(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(rq, "TRTLLM_ENABLE_PDL", True)
        mp.setattr(rq, "_compile", _spy_tbl_compile)
        got_tbl_std = dsv4_route_nvfp4_quant(
            frq.DeferredRouterGemm(x_tbl, weight),
            bias,
            x_tbl,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            torch.bfloat16,
            with_routing_tables=True,
            one_cluster=False,
        )
    assert table_pdl == [False]
    assert got_tbl_std[4] is not None
    _assert_same_routing_tables(got_tbl_std[4], want_tbl[4], got_tbl_std[0], TOP_K)

    # 3. Distinct same-shape router input vs quantization input routes on deferred.x, quantizes x.
    x_lg, weight_lg, bias_lg, gs_lg = _make_inputs(frq.FUSED_ROUTER_MIN_ROWS, seed=11)
    x_quant_other = (-x_lg).contiguous()
    got_dist = dsv4_route_nvfp4_quant(
        frq.DeferredRouterGemm(x_lg, weight_lg),
        bias_lg,
        x_quant_other,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    want_dist = dsv4_route_nvfp4_quant(
        _stock_logits(x_lg, weight_lg),
        bias_lg,
        x_quant_other,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    for g, w in zip(got_dist[:4], want_dist[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)

    # 4. Direct Fail-Closed guard rejections leave sentinel outputs unchanged.
    m = x_lg.shape[0]
    sentinel_ids = torch.full((m, TOP_K), -7, dtype=torch.int32, device="cuda")
    sentinel_w = torch.full((m, TOP_K), -3.0, dtype=torch.float32, device="cuda")
    sentinel_fp4 = torch.full((m, HIDDEN_SIZE // 2), 0xA5, dtype=torch.uint8, device="cuda")
    sentinel_sf = torch.full((m, HIDDEN_SIZE // 16), 0x5A, dtype=torch.uint8, device="cuda")
    sentinel_hist = torch.full((NUM_EXPERTS,), 13, dtype=torch.int32, device="cuda")

    # CPU selection_bias rejected without touching outputs.
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg.cpu(),
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
    )
    # Empty count_flag rejected without modifying histogram.
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
        count_hist=sentinel_hist,
        count_flag=torch.empty(0, dtype=torch.int32, device="cuda"),
        count_bound=torch.tensor([-1], dtype=torch.int32, device="cuda"),
    )
    # Short and non-contiguous unrouted_u8 masks rejected.
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
        unrouted_u8=torch.zeros(m - 1, dtype=torch.uint8, device="cuda"),
    )
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
        unrouted_u8=torch.zeros(m * 2, dtype=torch.uint8, device="cuda")[::2],
    )
    # Wrong-length remap table, scalar count_rows, negative offset, and half-MXFP8 rejected.
    sentinel_staged = torch.full((m, TOP_K), 77, dtype=torch.int64, device="cuda")
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
        staged_ids=sentinel_staged,
        slot_of_expert=torch.arange(NUM_EXPERTS - 1, dtype=torch.int32, device="cuda"),
    )
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
        count_hist=sentinel_hist,
        count_flag=torch.ones(1, dtype=torch.int32, device="cuda"),
        count_bound=torch.tensor([-1], dtype=torch.int32, device="cuda"),
        count_rows=torch.tensor(1, dtype=torch.int8, device="cuda"),
    )
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
        count_hist=sentinel_hist,
        count_flag=torch.ones(1, dtype=torch.int32, device="cuda"),
        count_bound=torch.tensor([-1], dtype=torch.int32, device="cuda"),
        count_rows=torch.ones(m, dtype=torch.int8, device="cuda"),
        count_row_offset=-1,
    )
    sentinel_fp8 = torch.full((m, HIDDEN_SIZE), 0x3C, dtype=torch.uint8, device="cuda")
    sentinel_sf8 = torch.full(
        (((m + 127) // 128) * 128 * (HIDDEN_SIZE // 32),), 0xC3, dtype=torch.uint8, device="cuda"
    )
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
        x_fp8_u8=sentinel_fp8,
    )
    assert not frq.fused_router_gemm_quant_route(
        x_lg,
        weight_lg,
        bias_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        sentinel_ids,
        sentinel_w,
        sentinel_fp4,
        sentinel_sf,
        x_sf8=sentinel_sf8,
    )
    assert (sentinel_ids == -7).all()
    assert (sentinel_w == -3.0).all()
    assert (sentinel_fp4 == 0xA5).all()
    assert (sentinel_sf == 0x5A).all()
    assert (sentinel_hist == 13).all()
    assert (sentinel_staged == 77).all()
    assert (sentinel_fp8 == 0x3C).all()
    assert (sentinel_sf8 == 0xC3).all()

    # Contradictory optional argument combinations raise ValueError instead of silently dropping.
    with pytest.raises(ValueError, match="shared_nvfp4_sf"):
        frq.fused_router_gemm_quant_route(
            x_lg,
            weight_lg,
            bias_lg,
            gs_lg,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            sentinel_ids,
            sentinel_w,
            sentinel_fp4,
            sentinel_sf,
            x_fp8_u8=sentinel_fp8,
            x_sf8=sentinel_sf8,
            shared_nvfp4_sf=sentinel_sf8,
        )
    with pytest.raises(ValueError, match="staged_ids"):
        frq.fused_router_gemm_quant_route(
            x_lg,
            weight_lg,
            bias_lg,
            gs_lg,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            sentinel_ids,
            sentinel_w,
            sentinel_fp4,
            sentinel_sf,
            slot_of_expert=torch.arange(NUM_EXPERTS, dtype=torch.int32, device="cuda"),
        )
    with pytest.raises(ValueError, match="count_hist"):
        frq.fused_router_gemm_quant_route(
            x_lg,
            weight_lg,
            bias_lg,
            gs_lg,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            sentinel_ids,
            sentinel_w,
            sentinel_fp4,
            sentinel_sf,
            count_flag=torch.ones(1, dtype=torch.int32, device="cuda"),
        )
    with pytest.raises(ValueError, match="live_row_word"):
        frq.fused_router_gemm_quant_route(
            x_lg,
            weight_lg,
            bias_lg,
            gs_lg,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            sentinel_ids,
            sentinel_w,
            sentinel_fp4,
            sentinel_sf,
            live_row_word=torch.ones(1, dtype=torch.int32, device="cuda"),
        )

    # Resident cluster query honors sm_reserve() even during capture once base occupancy is cached,
    # and fails closed on a cold capture miss.
    from tensorrt_llm._torch.cute_dsl_utils import set_sm_reserve, sm_reserve

    base_clusters = frq._max_clusters_for_device(x_lg.device)
    assert base_clusters > 4
    prev_reserve = sm_reserve()
    try:
        set_sm_reserve(8)
        with monkeypatch.context() as mp:
            mp.setattr(frq, "_is_stream_capturing", lambda _dev=None: True)
            reserved_clusters = frq._max_clusters_for_device(x_lg.device)
            assert 0 < reserved_clusters < base_clusters
    finally:
        set_sm_reserve(prev_reserve)
    with monkeypatch.context() as mp:
        mp.setattr(frq, "_BASE_CLUSTERS_CACHE", {})
        mp.setattr(frq, "_MAX_CLUSTERS_CACHE", {})
        mp.setattr(frq, "_is_stream_capturing", lambda _dev=None: True)
        assert frq._max_clusters_for_device(x_lg.device) == 0

    # 5. Non-SM103 GPU falls back Fail-Closed even at M >= FUSED_ROUTER_MIN_ROWS.
    monkeypatch.setattr(frq, "_sm_version", lambda _dev=None: 100)
    assert not frq.supports_fused_router_quant(x_lg, weight_lg)
    got_fb = dsv4_route_nvfp4_quant(
        frq.DeferredRouterGemm(x_lg, weight_lg),
        bias_lg,
        x_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    want_fb = dsv4_route_nvfp4_quant(
        _stock_logits(x_lg, weight_lg),
        bias_lg,
        x_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    for g, w in zip(got_fb[:4], want_fb[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)

    # 6. Capture-time V4 miss after V4-only eager warmup falls back without compiling in capture.
    from tensorrt_llm._torch.moe import live_rows

    monkeypatch.undo()
    rq._compile.cache_clear()
    monkeypatch.setattr(frq, "_V4_COMPILED_CACHE", {})
    cap_bucket = m + 256
    cap_staged = (
        torch.empty((cap_bucket, TOP_K), dtype=torch.int64, device="cuda"),
        torch.empty((cap_bucket, TOP_K), dtype=torch.float32, device="cuda"),
        torch.empty((cap_bucket, HIDDEN_SIZE // 2), dtype=torch.uint8, device="cuda"),
        torch.empty((cap_bucket, HIDDEN_SIZE // 16), dtype=torch.uint8, device="cuda"),
    )
    cap_fp8 = torch.empty((m, HIDDEN_SIZE), dtype=torch.uint8, device="cuda")
    cap_sf8 = torch.empty(
        (((m + 127) // 128) * 128 * (HIDDEN_SIZE // 32),), dtype=torch.uint8, device="cuda"
    )
    cap_word = torch.tensor([live_rows.encode(2, 4)], dtype=torch.int32, device="cuda")
    # Warm ONLY through V4 eagerly (no prior stock call for mxfp8=True, drop_rows=True).
    dsv4_route_nvfp4_quant(
        frq.DeferredRouterGemm(x_lg, weight_lg),
        bias_lg,
        x_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
        staged=cap_staged,
        mxfp8=(cap_fp8, cap_sf8),
        live_row_word=cap_word,
    )
    torch.cuda.synchronize()
    # Force a V4 cache miss inside CUDA Graph capture; fallback must hit rq._compile's cache.
    monkeypatch.setattr(frq, "_V4_COMPILED_CACHE", {})
    misses_before = rq._compile.cache_info().misses
    cap_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cap_graph):
        got_cap = dsv4_route_nvfp4_quant(
            frq.DeferredRouterGemm(x_lg, weight_lg),
            bias_lg,
            x_lg,
            gs_lg,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            torch.float32,
            staged=cap_staged,
            mxfp8=(cap_fp8, cap_sf8),
            live_row_word=cap_word,
        )
    assert rq._compile.cache_info().misses == misses_before
    assert len(frq._V4_COMPILED_CACHE) == 0
    cap_graph.replay()
    torch.cuda.synchronize()
    ref_staged = tuple(torch.empty_like(t) for t in cap_staged)
    ref_fp8, ref_sf8 = torch.empty_like(cap_fp8), torch.empty_like(cap_sf8)
    want_cap = dsv4_route_nvfp4_quant(
        _stock_logits(x_lg, weight_lg),
        bias_lg,
        x_lg,
        gs_lg,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
        staged=ref_staged,
        mxfp8=(ref_fp8, ref_sf8),
        live_row_word=cap_word,
    )
    for g, w in zip(got_cap[:4], want_cap[:4]):
        torch.testing.assert_close(g, w, atol=0, rtol=0)
    torch.testing.assert_close(cap_staged[0], ref_staged[0], atol=0, rtol=0)
    torch.testing.assert_close(cap_fp8, ref_fp8, atol=0, rtol=0)
    torch.testing.assert_close(cap_sf8, ref_sf8, atol=0, rtol=0)

    # 7. prewarm() compiles V4 and caches device occupancy ahead of a cold CUDA Graph capture.
    with monkeypatch.context() as mp:
        mp.setattr(frq, "_V4_COMPILED_CACHE", {})
        mp.setattr(frq, "_BASE_CLUSTERS_CACHE", {})
        mp.setattr(frq, "_MAX_CLUSTERS_CACHE", {})
        assert frq.prewarm(
            top_k=TOP_K,
            routed_scaling_factor=ROUTED_SCALING_FACTOR,
            with_mxfp8=True,
            staged=True,
            staged_i64=True,
            has_drop_rows=True,
            use_pdl=bool(rq.TRTLLM_ENABLE_PDL),
            device=x_lg.device,
        )
        v4_calls: list[bool] = []
        orig_fused = frq.fused_router_gemm_quant_route

        def _spy_prewarm(*args, **kwargs):
            ran = orig_fused(*args, **kwargs)
            v4_calls.append(ran)
            return ran

        mp.setattr(frq, "fused_router_gemm_quant_route", _spy_prewarm)
        pw_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(pw_graph):
            dsv4_route_nvfp4_quant(
                frq.DeferredRouterGemm(x_lg, weight_lg),
                bias_lg,
                x_lg,
                gs_lg,
                TOP_K,
                ROUTED_SCALING_FACTOR,
                torch.float32,
                staged=cap_staged,
                mxfp8=(cap_fp8, cap_sf8),
                live_row_word=cap_word,
            )
        assert v4_calls == [True]
        pw_graph.replay()
        torch.cuda.synchronize()


@torch.inference_mode()
def test_deepseek_v4_gate_defers_to_fused_router_quant(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepseekV4Gate.forward emits DeferredRouterGemm for eligible SM103 batches and runs V4."""
    from tensorrt_llm._torch.autotuner import AutoTuner
    from tensorrt_llm._torch.models.modeling_deepseekv4 import DeepseekV4Gate
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_fused_router_quant as frq
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import dsv4_route_nvfp4_quant

    num_tokens = frq.FUSED_ROUTER_MIN_ROWS
    x, weight, bias, global_scale = _make_inputs(num_tokens, seed=53)
    gate = DeepseekV4Gate(
        hidden_size=HIDDEN_SIZE,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=ROUTED_SCALING_FACTOR,
        is_hashed=False,
        dtype=torch.bfloat16,
    ).to("cuda")
    gate.weight.copy_(weight)
    assert gate.e_score_correction_bias is not None
    gate.e_score_correction_bias.copy_(bias)

    # Eligible SM103 prefill with partials=True defers GEMM; partials=False, defer=False,
    # small M, and autotuner tuning mode must not defer (preventing multi-rank collective skew).
    deferred = gate(x, partials=True)
    assert isinstance(deferred, frq.DeferredRouterGemm)
    assert isinstance(gate(x, partials=False), torch.Tensor)
    assert isinstance(gate(x, partials=True, defer=False), torch.Tensor)
    assert isinstance(gate(x[:4096].contiguous(), partials=True), torch.Tensor)
    with monkeypatch.context() as mp:
        mp.setattr(AutoTuner.get(), "is_tuning_mode", True)
        assert isinstance(gate(x, partials=True), torch.Tensor)

    # Slicing as FusedCommMoEScheduler does preserves the view and executes FusedRouterV4.
    calls: list[bool] = []
    orig_fused = frq.fused_router_gemm_quant_route

    def _spy(*args, **kwargs):
        ran = orig_fused(*args, **kwargs)
        calls.append(ran)
        return ran

    monkeypatch.setattr(frq, "fused_router_gemm_quant_route", _spy)
    dsv4_route_nvfp4_quant(
        deferred[:num_tokens],
        gate.e_score_correction_bias,
        x[:num_tokens],
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
    )
    assert calls == [True]

    # live_row_word drops padding-request rows in staged_ids/weights while keeping returned ids.
    from tensorrt_llm._torch.moe import live_rows

    bucket_rows = num_tokens + 512
    staged_ids = torch.empty((bucket_rows, TOP_K), dtype=torch.int64, device="cuda")
    staged_w = torch.empty((bucket_rows, TOP_K), dtype=torch.float32, device="cuda")
    staged_fp4 = torch.empty((bucket_rows, HIDDEN_SIZE // 2), dtype=torch.uint8, device="cuda")
    staged_sf = torch.empty((bucket_rows, HIDDEN_SIZE // 16), dtype=torch.uint8, device="cuda")
    word = torch.tensor([live_rows.encode(2, 4)], dtype=torch.int32, device="cuda")
    calls.clear()
    got_ids, got_w, _, _, _ = dsv4_route_nvfp4_quant(
        deferred,
        gate.e_score_correction_bias,
        x,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
        staged=(staged_ids, staged_w, staged_fp4, staged_sf),
        live_row_word=word,
    )
    assert calls == [True]
    live_n = num_tokens // 2
    assert (got_ids[live_n:] >= 0).all()
    assert (staged_ids[:live_n] == got_ids[:live_n].to(torch.int64)).all()
    assert (staged_ids[live_n:] == -1).all()
    assert (got_w[live_n:] == 0.0).all()
    assert (staged_w[live_n:] == 0.0).all()

    word.fill_(live_rows.NO_ROWS)
    calls.clear()
    got_ids_zero, got_w_zero, _, _, _ = dsv4_route_nvfp4_quant(
        deferred,
        gate.e_score_correction_bias,
        x,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
        staged=(staged_ids, staged_w, staged_fp4, staged_sf),
        live_row_word=word,
    )
    assert calls == [True]
    assert (got_ids_zero >= 0).all()
    assert (staged_ids == -1).all()
    assert (got_w_zero == 0.0).all()


@torch.inference_mode()
def test_stock_route_quant_cuda_graph_replay_pdl_live_row_word(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chained PDL CUDA Graph replay on M < 8192 dsv4_route_nvfp4_quant with RouterLogitPartials,
    staged + MXFP8, and cuStreamWriteValue32 live_row_word mutations across replays."""
    from tensorrt_llm._torch.custom_ops.router_logit_partials import RouterLogitPartials
    from tensorrt_llm._torch.moe import live_rows
    from tensorrt_llm._torch.moe.kernels.blackwell import dsv4_route_quant as rq
    from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import (
        dsv4_route,
        dsv4_route_nvfp4_quant,
    )

    monkeypatch.setattr(rq, "TRTLLM_ENABLE_PDL", True)
    num_tokens, bucket_rows = 512, 640
    x_a, weight, bias, global_scale = _make_inputs(num_tokens, seed=61)
    x_b, _, bias_b, _ = _make_inputs(num_tokens, seed=62)
    gen = torch.Generator(device="cuda").manual_seed(63)
    parts_a = torch.randn(
        2, num_tokens, NUM_EXPERTS, dtype=torch.float32, device="cuda", generator=gen
    )
    parts_b = torch.randn(
        2, num_tokens, NUM_EXPERTS, dtype=torch.float32, device="cuda", generator=gen
    )
    downstream_logits = _stock_logits(x_a[:64].contiguous(), weight)

    x_buf = x_a.clone()
    bias_buf = bias.clone()
    parts_buf = parts_a.clone()
    staged = (
        torch.empty((bucket_rows, TOP_K), dtype=torch.int64, device="cuda"),
        torch.empty((bucket_rows, TOP_K), dtype=torch.float32, device="cuda"),
        torch.empty((bucket_rows, HIDDEN_SIZE // 2), dtype=torch.uint8, device="cuda"),
        torch.empty((bucket_rows, HIDDEN_SIZE // 16), dtype=torch.uint8, device="cuda"),
    )
    x_fp8 = torch.empty((num_tokens, HIDDEN_SIZE), dtype=torch.uint8, device="cuda")
    x_sf8 = torch.empty(
        (((num_tokens + 127) // 128) * 128 * (HIDDEN_SIZE // 32),), dtype=torch.uint8, device="cuda"
    )
    live_word = live_rows.LiveRowWord()
    word_tensor = live_word.tensor(x_buf.device)

    # Warm up both PDL kernels eagerly before capture.
    dsv4_route_nvfp4_quant(
        RouterLogitPartials(parts_buf),
        bias_buf,
        x_buf,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
        staged=staged,
        mxfp8=(x_fp8, x_sf8),
        live_row_word=word_tensor,
    )
    dsv4_route(
        downstream_logits, bias_buf, TOP_K, ROUTED_SCALING_FACTOR, torch.float32, HIDDEN_SIZE
    )
    torch.cuda.synchronize()

    captured_compile_flags: list[tuple[bool, bool, int]] = []
    orig_compile = rq._compile

    def _spy_compile(*args, **kwargs):
        captured_compile_flags.append(
            (
                bool(kwargs.get("pdl", False)),
                bool(kwargs.get("drop_rows", False)),
                int(kwargs.get("splits", 1)),
            )
        )
        return orig_compile(*args, **kwargs)

    monkeypatch.setattr(rq, "_compile", _spy_compile)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_ids, g_w, g_fp4, g_sf, _ = dsv4_route_nvfp4_quant(
            RouterLogitPartials(parts_buf),
            bias_buf,
            x_buf,
            global_scale,
            TOP_K,
            ROUTED_SCALING_FACTOR,
            torch.float32,
            staged=staged,
            mxfp8=(x_fp8, x_sf8),
            live_row_word=word_tensor,
        )
        pdl_ids, pdl_w, _ = dsv4_route(
            downstream_logits, bias_buf, TOP_K, ROUTED_SCALING_FACTOR, torch.float32, HIDDEN_SIZE
        )
    assert captured_compile_flags == [(True, True, 2), (True, False, 1)]
    monkeypatch.setattr(rq, "_compile", orig_compile)

    # Replay back-to-back while mutating live_row_word via cuStreamWriteValue32.
    for word_val in (
        live_rows.ALL_ROWS,
        live_rows.encode(2, 4),
        live_rows.NO_ROWS,
        live_rows.encode(1, 4),
    ):
        live_word.write(word_val)
        graph.replay()
    # Final replay mutates activations, partials, bias, and live_row_word together.
    x_buf.copy_(x_b)
    parts_buf.copy_(parts_b)
    bias_buf.copy_(bias_b)
    final_word = live_rows.encode(3, 4)
    live_word.write(final_word)
    assert live_word._stream_writes_supported
    graph.replay()
    torch.cuda.synchronize()

    ref_staged = tuple(torch.empty_like(t) for t in staged)
    ref_fp8, ref_sf8 = torch.empty_like(x_fp8), torch.empty_like(x_sf8)
    ref_word = torch.tensor([final_word], dtype=torch.int32, device="cuda")
    ref_ids, ref_w, ref_fp4, ref_sf, _ = dsv4_route_nvfp4_quant(
        parts_b.sum(dim=0),
        bias_b,
        x_b,
        global_scale,
        TOP_K,
        ROUTED_SCALING_FACTOR,
        torch.float32,
        staged=ref_staged,
        mxfp8=(ref_fp8, ref_sf8),
        live_row_word=ref_word,
    )
    torch.testing.assert_close(g_ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(g_w, ref_w, atol=0, rtol=0)
    torch.testing.assert_close(g_fp4, ref_fp4, atol=0, rtol=0)
    torch.testing.assert_close(g_sf, ref_sf, atol=0, rtol=0)
    torch.testing.assert_close(staged[0], ref_staged[0], atol=0, rtol=0)
    torch.testing.assert_close(staged[1], ref_staged[1], atol=0, rtol=0)
    torch.testing.assert_close(x_fp8, ref_fp8, atol=0, rtol=0)
    torch.testing.assert_close(x_sf8, ref_sf8, atol=0, rtol=0)
    live_n = live_rows.live_row_count(final_word, num_tokens)
    assert (staged[0][:live_n] == ref_ids[:live_n].to(torch.int64)).all()
    assert (staged[0][live_n:] == -1).all()
    assert (staged[1][live_n:] == 0.0).all()
    ref_pdl_ids, ref_pdl_w, _ = dsv4_route(
        downstream_logits, bias_b, TOP_K, ROUTED_SCALING_FACTOR, torch.float32, HIDDEN_SIZE
    )
    torch.testing.assert_close(pdl_ids, ref_pdl_ids, atol=0, rtol=0)
    torch.testing.assert_close(pdl_w, ref_pdl_w, atol=0, rtol=0)

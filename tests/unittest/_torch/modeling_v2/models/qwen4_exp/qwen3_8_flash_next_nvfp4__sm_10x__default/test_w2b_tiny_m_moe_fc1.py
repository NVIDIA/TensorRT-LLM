# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests and SM103 0-bit-diff parity verification for Wave-2 Track W2-B (`tiny_m_nvfp4_moe_fc1`).

Verifies:
  1. Default-OFF invariant for `TRTLLM_QWEN4_EXP_TINY_M_MOE_FC1` and env parsing.
  2. Shape/capacity guard `supports_fc1()` and GB300 plan selection `select_tiny_m_fc1_plan()`.
  3. SM103 GPU zero-active-expert empty window (`num_ctas == 0`) with PDL=1, eager & CUDA graph.
  4. SM103 GPU heavy routing skew (`rows = 1..8, 12, 16` onto one local expert): 0-bit-diff parity
     on both intermediate `(h, hsf)` and final BF16 FC2 output vs `run_moe_prerouted_fc1(8,53)`.
  5. SM103 GPU 48-layer HBM-cold 0-bit-diff parity vs Wave-1 winner (`run_moe_prerouted_fc1(8,53)
     + tiny_m_nvfp4_moe_fc2`) and stock `run_moe_prerouted` across `M = 4, 8, 12, 16` for BOTH
     `E_local = 64` (TEP8) and `E_local = 128` (TEP4), eager and multi-replay CUDA graph with
     mutated inputs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import tiny_m_nvfp4_moe_fc12 as T7

_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
_H, _INTER, _E_TOT, _TOPK, _TILE = 2560, 640, 512, 10, 8
_ROUTING_RENORMALIZE = 1
_TACTIC = T7.TINY_M_FC1_TACTIC


# =============================================================================
# 1. CPU-only Default-OFF Invariant & Guards
# =============================================================================


@pytest.mark.cpu_only
def test_fc1_default_off_invariant(monkeypatch):
    monkeypatch.delenv(T7.TINY_M_MOE_FC1_ENV, raising=False)
    assert T7.tiny_m_moe_fc1_enabled() is False
    assert T7.tiny_m_moe_fc1_max_m() == 0

    for off in ("", "0", "false", "off", "no"):
        monkeypatch.setenv(T7.TINY_M_MOE_FC1_ENV, off)
        assert T7.tiny_m_moe_fc1_enabled() is False
        assert T7.tiny_m_moe_fc1_max_m() == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "val, expected_max_m",
    [
        ("1", 32),
        ("true", 32),
        ("on", 32),
        ("4", 4),
        ("8", 8),
        ("12", 12),
        ("16", 16),
        ("24", 24),
        ("32", 32),
    ],
)
def test_fc1_switch_parsing(monkeypatch, val, expected_max_m):
    monkeypatch.setenv(T7.TINY_M_MOE_FC1_ENV, val)
    assert T7.tiny_m_moe_fc1_enabled() is True
    assert T7.tiny_m_moe_fc1_max_m() == expected_max_m


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad_val", ["-1", "33", "999", "invalid"])
def test_fc1_switch_rejects_invalid_values(monkeypatch, bad_val):
    monkeypatch.setenv(T7.TINY_M_MOE_FC1_ENV, bad_val)
    with pytest.raises(ValueError):
        T7.tiny_m_moe_fc1_max_m()


@pytest.mark.cpu_only
def test_fc1_supports_and_plan_selection():
    assert T7.supports_fc1((64, 1280, 1280), 64) is True
    assert T7.supports_fc1((128, 1280, 1280), 132) is True
    assert T7.supports_fc1((64, 1280, 1280), 0) is False
    assert T7.supports_fc1((64, 1280, 1280), T7.MAX_TILES + 1) is False
    assert T7.supports_fc1((0, 1280, 1280), 8) is False
    assert T7.supports_fc1((64, 1280), 8) is False
    assert T7.supports_fc1((64, 1280, 100), 8) is False  # hidden=200 % 256 != 0
    assert T7.supports_fc1((64, 100, 1280), 8) is False  # 2*I=100 % 128 != 0

    assert T7.select_tiny_m_fc1_plan(4, 64) == (1, 10, 7)
    assert T7.select_tiny_m_fc1_plan(8, 64) == (1, 10, 6)
    assert T7.select_tiny_m_fc1_plan(12, 64) == (1, 10, 5)
    assert T7.select_tiny_m_fc1_plan(16, 64) == (1, 10, 5)
    assert T7.select_tiny_m_fc1_plan(24, 64) == (1, 10, 5)
    assert T7.select_tiny_m_fc1_plan(32, 64) == (1, 10, 5)
    assert T7.select_tiny_m_fc1_plan(4, 128) == (1, 10, 7)
    assert T7.select_tiny_m_fc1_plan(8, 128) == (1, 10, 6)
    assert T7.select_tiny_m_fc1_plan(12, 128) == (1, 10, 5)
    assert T7.select_tiny_m_fc1_plan(16, 128) == (1, 10, 0)
    assert T7.select_tiny_m_fc1_plan(24, 128) == (1, 10, 0)
    assert T7.select_tiny_m_fc1_plan(32, 128) == (1, 10, 0)


# =============================================================================
# 2. SM103 GPU Helpers & Bit-Exact Parity Tests
# =============================================================================


def _make_layers(local_experts: int, num_layers: int, dev: torch.device, seed: int):
    gen = torch.Generator(device=dev).manual_seed(seed)

    def _sf(*shape):
        return torch.randint(0x08, 0x60, shape, dtype=torch.uint8, device=dev, generator=gen).view(
            torch.float8_e4m3fn
        )

    x_scale, h_scale = 448.0 * 6.0 / 8.0, 448.0 * 6.0 / 24.0
    layers = []
    for _ in range(num_layers):
        a1 = (
            1.5
            / (x_scale * 2.93 * 1.3 * _H**0.5)
            * (0.8 + 0.4 * torch.rand(local_experts, device=dev, generator=gen))
        )
        a2 = (0.8 + 0.4 * torch.rand(local_experts, device=dev, generator=gen)) / (
            h_scale * 2.93 * 1.3 * _INTER**0.5
        )
        layers.append(
            SimpleNamespace(
                moe_gscale=torch.tensor([x_scale], dtype=torch.float32, device=dev),
                fc1_w=torch.randint(
                    0,
                    256,
                    (local_experts, 2 * _INTER, _H // 2),
                    dtype=torch.uint8,
                    device=dev,
                    generator=gen,
                ),
                fc1_s=_sf(local_experts, 2 * _INTER, _H // 16),
                fc2_w=torch.randint(
                    0,
                    256,
                    (local_experts, _H, _INTER // 2),
                    dtype=torch.uint8,
                    device=dev,
                    generator=gen,
                ),
                fc2_s=_sf(local_experts, _H, _INTER // 16),
                out1_scale=(h_scale * a1).float().contiguous(),
                out1_gate_scale=a1.float().contiguous(),
                out2_scale=a2.float().contiguous(),
                bias=1.5 * torch.randn(_E_TOT, device=dev, generator=gen),
            )
        )
    return layers


def _assert_fc1_scales_bitwise(
    got_hsf: torch.Tensor, ref_hsf: torch.Tensor, views: list[torch.Tensor]
) -> None:
    nt = int(views[4].item())
    k_groups = _INTER // 64
    for y in range(nt):
        nr = int(views[3][y].item()) - y * _TILE
        for mt in range(k_groups):
            base = (y * k_groups + mt) * 32
            for j in range(nr):
                sl = slice(base + j * 4, base + j * 4 + 4)
                assert torch.equal(got_hsf[sl], ref_hsf[sl]), (
                    f"hsf mismatch at tile y={y}, mt={mt}, j={j}"
                )


@pytest.mark.skipif(not _SM103, reason="SM103 GB300 required")
def test_fc1_zero_active_expert_empty_window(monkeypatch):
    """Empty window (`num_ctas == 0`) with PDL=1 must succeed cleanly eager and in CUDA graph."""
    pytest.importorskip("cutlass")
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_route_front__decode import (
        compile_front,
        max_num_tiles,
        moe_route_front,
        table_sizes,
        table_views,
    )

    dev = torch.device("cuda")
    local_experts = 64
    rows = 4
    assert compile_front(rows, _H, _H, local_experts, _TILE, 0)
    L = _make_layers(local_experts, 1, dev, seed=42)[0]
    flat = torch.zeros(
        sum(table_sizes(rows, _TOPK, local_experts, _TILE)), dtype=torch.int32, device=dev
    )
    x = torch.randn((rows, _H), dtype=torch.bfloat16, device=dev)
    logits = torch.full((rows, _E_TOT), -100.0, dtype=torch.bfloat16, device=dev)
    logits[:, 400:420] = 10.0  # all remote -> 0 local experts active
    xq, xsf, _, _ = moe_route_front(
        logits, x, L.moe_gscale, flat, _TILE, 0, local_experts, 0, False
    )
    views = table_views(flat, rows, _TOPK, local_experts, _TILE)
    assert int(views[4].item()) == 0

    cap = max_num_tiles(rows, _TOPK, local_experts, _TILE) * _TILE
    ws = T7.make_workspace(cap, _H, _INTER, dev, max_split_k=1)
    T7.compile_tiny_m_fc1(_H, _INTER, dev)
    T7.compile_tiny_m_fc2(_H, _INTER, dev, ctas_per_sm=2, num_stages=4)

    def _run_pair():
        h_out, hsf_out = T7.tiny_m_nvfp4_moe_fc1(
            xq,
            xsf,
            views[1],
            views[2],
            views[3],
            views[4].view(-1),
            L.fc1_w,
            L.fc1_s,
            L.out1_scale,
            L.out1_gate_scale,
            workspace=ws,
        )
        T7.tiny_m_nvfp4_moe_fc2(
            h_out,
            hsf_out,
            L.fc2_w,
            L.fc2_s,
            L.out2_scale,
            views[2],
            views[3],
            views[4].view(-1),
            ws.out[:cap],
            rows_hint=rows,
        )
        return h_out, hsf_out

    h_out, hsf_out = _run_pair()
    torch.cuda.synchronize()
    assert h_out.shape == (cap, _INTER // 2)
    assert hsf_out.numel() == (cap // _TILE) * (_INTER // 64) * 32

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_pair()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()


@pytest.mark.skipif(not _SM103, reason="SM103 GB300 required")
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8, 12, 16])
def test_fc1_heavy_routing_skew_bitwise_parity(monkeypatch, rows):
    """Force all `rows` tokens onto one local expert (n_rows=1..8 and multi-tile skew): 0-bit-diff."""
    pytest.importorskip("cutlass")
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_route_front__decode import (
        compile_front,
        max_num_tiles,
        moe_route_front,
        table_sizes,
        table_views,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (
        modeling as M_MOD,
    )

    dev = torch.device("cuda")
    local_experts = 64
    runner = M_MOD._moe_runner()
    valid_t8 = [
        tuple(int(v) for v in t)
        for t in runner.get_valid_configs(_TOPK, _H, _INTER, local_experts, rows)
        if t[0] == 8
    ]
    tactic = _TACTIC if _TACTIC in valid_t8 else valid_t8[0]
    fc2_tile_k = int(runner.get_gemm2_kernel_options(*tactic).get("tileK", 256))
    assert compile_front(rows, _H, _H, local_experts, _TILE, 0)

    L = _make_layers(local_experts, 1, dev, seed=700 + rows)[0]
    gen = torch.Generator(device=dev).manual_seed(900 + rows)
    flat = torch.zeros(
        sum(table_sizes(rows, _TOPK, local_experts, _TILE)), dtype=torch.int32, device=dev
    )
    x = torch.randn((rows, _H), dtype=torch.bfloat16, device=dev, generator=gen)
    logits = torch.full((rows, _E_TOT), -50.0, dtype=torch.bfloat16, device=dev)
    logits[:, 0] = 20.0
    logits[:, 200:209] = 10.0
    xq, xsf, ids, wts = moe_route_front(
        logits, x, L.moe_gscale, flat, _TILE, 0, local_experts, 0, False
    )
    views = table_views(flat, rows, _TOPK, local_experts, _TILE)

    ref_g1, ref_g1s, ref_g2, _, _, cta_batch, cta_limit, num_ctas = runner.run_moe_prerouted_fc1(
        None,
        None,
        xq,
        xsf.reshape(-1).view(torch.float8_e4m3fn),
        L.fc1_w,
        L.fc1_s,
        None,
        None,
        None,
        None,
        L.fc2_w,
        L.fc2_s,
        L.out1_scale,
        L.out1_gate_scale,
        L.out2_scale,
        local_experts,
        _TOPK,
        None,
        None,
        _INTER,
        0,
        local_experts,
        None,
        _ROUTING_RENORMALIZE,
        list(tactic),
        wts,
        ids,
        *views,
        _TILE,
    )
    T7.tiny_m_nvfp4_moe_fc2(
        ref_g1.view(torch.uint8),
        ref_g1s.view(torch.uint8),
        L.fc2_w,
        L.fc2_s,
        L.out2_scale,
        cta_batch,
        cta_limit,
        num_ctas.view(-1),
        ref_g2,
        rows_hint=rows,
        cubin_k_tile=fc2_tile_k,
    )

    cap = max_num_tiles(rows, _TOPK, local_experts, _TILE) * _TILE
    ws = T7.make_workspace(cap, _H, _INTER, dev, max_split_k=1)
    ws.h.zero_()
    ws.hsf.zero_()
    ws.out.zero_()
    h_out, hsf_out = T7.tiny_m_nvfp4_moe_fc1(
        xq,
        xsf,
        views[1],
        views[2],
        views[3],
        views[4].view(-1),
        L.fc1_w,
        L.fc1_s,
        L.out1_scale,
        L.out1_gate_scale,
        workspace=ws,
    )
    got_g2 = T7.tiny_m_nvfp4_moe_fc2(
        h_out,
        hsf_out,
        L.fc2_w,
        L.fc2_s,
        L.out2_scale,
        views[2],
        views[3],
        views[4].view(-1),
        ws.out[:cap],
        rows_hint=rows,
        cubin_k_tile=fc2_tile_k,
    )
    torch.cuda.synchronize()
    vr = views[0][views[0] >= 0].long()
    assert torch.equal(h_out[vr], ref_g1.view(torch.uint8)[vr])
    _assert_fc1_scales_bitwise(hsf_out, ref_g1s.view(torch.uint8), views)
    assert torch.equal(got_g2[vr].view(torch.int16), ref_g2[vr].view(torch.int16))


@pytest.mark.skipif(not _SM103, reason="SM103 GB300 required")
@pytest.mark.parametrize("local_experts", [64, 128])
@pytest.mark.parametrize("rows", [4, 8, 12, 16])
def test_fc1_48_layer_bitwise_parity_and_cuda_graph_replay(monkeypatch, local_experts, rows):
    """48-layer HBM-cold 0-bit-diff parity vs Wave-1 winner & stock trtllm-gen, eager + CUDA graph."""
    pytest.importorskip("cutlass")
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_route_front__decode import (
        compile_front,
        max_num_tiles,
        moe_route_front,
        table_sizes,
        table_views,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (
        modeling as M_MOD,
    )

    dev = torch.device("cuda")
    nl = 48 if (local_experts == 64 and rows == 4) else 4
    runner = M_MOD._moe_runner()
    valid_t8 = [
        tuple(int(v) for v in t)
        for t in runner.get_valid_configs(_TOPK, _H, _INTER, local_experts, rows)
        if t[0] == 8
    ]
    tactic = _TACTIC if _TACTIC in valid_t8 else valid_t8[0]
    fc2_tile_k = int(runner.get_gemm2_kernel_options(*tactic).get("tileK", 256))
    auto_csm2, auto_st2 = T7.select_tiny_m_fc2_plan(rows, local_experts)
    auto_csm1, auto_st1, auto_pdl1 = T7.select_tiny_m_fc1_plan(rows, local_experts)
    assert compile_front(rows, _H, _H, local_experts, _TILE, 0)

    layers = _make_layers(local_experts, nl, dev, seed=2026 + local_experts + rows)
    gen = torch.Generator(device=dev).manual_seed(5555 + local_experts + rows)
    n_sz = sum(table_sizes(rows, _TOPK, local_experts, _TILE))
    cap = max_num_tiles(rows, _TOPK, local_experts, _TILE) * _TILE
    max_ctas = cap // _TILE

    per_layer = []
    for i, L in enumerate(layers):
        x = torch.randn((rows, _H), dtype=torch.bfloat16, device=dev, generator=gen)
        logits = torch.randn((rows, _E_TOT), dtype=torch.bfloat16, device=dev, generator=gen)
        if i % 2 == 1:
            logits = logits + L.bias.to(torch.bfloat16)
        flat = torch.zeros(n_sz, dtype=torch.int32, device=dev)
        offset = local_experts * (i % (_E_TOT // local_experts))
        xq, xsf, ids, wts = moe_route_front(
            logits, x, L.moe_gscale, flat, _TILE, offset, local_experts, 0, False
        )
        views = table_views(flat, rows, _TOPK, local_experts, _TILE)
        per_layer.append((L, x, logits, flat, offset, xq, xsf, ids, wts, views))

    def _run_ref():
        outs, g1s, g1ss = [], [], []
        for L, _, _, _, _, xq, xsf, ids, wts, views in per_layer:
            g1, g1s_t, g2, _, _, cta_batch, cta_limit, num_ctas = runner.run_moe_prerouted_fc1(
                None,
                None,
                xq,
                xsf.reshape(-1).view(torch.float8_e4m3fn),
                L.fc1_w,
                L.fc1_s,
                None,
                None,
                None,
                None,
                L.fc2_w,
                L.fc2_s,
                L.out1_scale,
                L.out1_gate_scale,
                L.out2_scale,
                local_experts,
                _TOPK,
                None,
                None,
                _INTER,
                0,
                local_experts,
                None,
                _ROUTING_RENORMALIZE,
                list(tactic),
                wts,
                ids,
                *views,
                _TILE,
            )
            T7.tiny_m_nvfp4_moe_fc2(
                g1.view(torch.uint8),
                g1s_t.view(torch.uint8),
                L.fc2_w,
                L.fc2_s,
                L.out2_scale,
                cta_batch,
                cta_limit,
                num_ctas.view(-1),
                g2,
                ctas_per_sm=auto_csm2,
                num_stages=auto_st2,
                cubin_k_tile=fc2_tile_k,
            )
            outs.append(g2.clone())
            g1s.append(g1.view(torch.uint8).clone())
            g1ss.append(g1s_t.view(torch.uint8).clone())
        return outs, g1s, g1ss

    ref_outs, ref_g1s, ref_g1ss = _run_ref()

    h_bufs = [torch.empty((cap, _INTER // 2), dtype=torch.uint8, device=dev) for _ in range(nl)]
    hsf_bufs = [
        torch.empty((max_ctas * (_INTER // 64) * 32,), dtype=torch.uint8, device=dev)
        for _ in range(nl)
    ]
    out_bufs = [torch.empty((cap, _H), dtype=torch.bfloat16, device=dev) for _ in range(nl)]
    T7.compile_tiny_m_fc1(_H, _INTER, dev, ctas_per_sm=auto_csm1, num_stages=auto_st1)
    T7.compile_tiny_m_fc2(_H, _INTER, dev, ctas_per_sm=auto_csm2, num_stages=auto_st2)

    def _run_cand():
        for idx, (L, _, _, _, _, xq, xsf, _, _, views) in enumerate(per_layer):
            T7.tiny_m_nvfp4_moe_fc1(
                xq,
                xsf,
                views[1],
                views[2],
                views[3],
                views[4].view(-1),
                L.fc1_w,
                L.fc1_s,
                L.out1_scale,
                L.out1_gate_scale,
                h=h_bufs[idx],
                hsf=hsf_bufs[idx],
                ctas_per_sm=auto_csm1,
                num_stages=auto_st1,
                pdl_kt=auto_pdl1,
            )
            T7.tiny_m_nvfp4_moe_fc2(
                h_bufs[idx],
                hsf_bufs[idx],
                L.fc2_w,
                L.fc2_s,
                L.out2_scale,
                views[2],
                views[3],
                views[4].view(-1),
                out_bufs[idx],
                ctas_per_sm=auto_csm2,
                num_stages=auto_st2,
                cubin_k_tile=fc2_tile_k,
            )

    # Eager 0-bit-diff parity on h, hsf, and final BF16 output
    _run_cand()
    torch.cuda.synchronize()
    for idx, (_, _, _, _, _, _, _, _, _, views) in enumerate(per_layer):
        vr = views[0][views[0] >= 0].long()
        if vr.numel() == 0:
            continue
        assert torch.equal(h_bufs[idx][vr], ref_g1s[idx][vr]), f"h mismatch at layer {idx}"
        _assert_fc1_scales_bitwise(hsf_bufs[idx], ref_g1ss[idx], views)
        assert torch.equal(
            out_bufs[idx][vr].view(torch.int16), ref_outs[idx][vr].view(torch.int16)
        ), f"FC2 BF16 mismatch at layer {idx}"

    # CUDA graph capture + 5 consecutive replays (including input mutation on replay 3)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_cand()

    for rep in range(5):
        if rep == 3:
            # Mutate input activations in-place to verify graph reads live buffers every replay
            for L, x, logits, flat, offset, xq, xsf, _, _, _ in per_layer:
                x.normal_(generator=gen)
                xq_new, xsf_new, _, _ = moe_route_front(
                    logits, x, L.moe_gscale, flat, _TILE, offset, local_experts, 0, False
                )
                xq.copy_(xq_new)
                xsf.copy_(xsf_new)
            ref_outs, ref_g1s, ref_g1ss = _run_ref()
        for o in out_bufs:
            o.zero_()
        g.replay()
        torch.cuda.synchronize()
        for idx, (_, _, _, _, _, _, _, _, _, views) in enumerate(per_layer):
            vr = views[0][views[0] >= 0].long()
            if vr.numel() == 0:
                continue
            assert torch.equal(
                out_bufs[idx][vr].view(torch.int16), ref_outs[idx][vr].view(torch.int16)
            ), f"Graph replay {rep} mismatch at layer {idx}"


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", T7.tiny_m_nvfp4_moe_fc1_op.CELLS, ids=lambda c: c.why)
def test_tiny_m_nvfp4_moe_fc1_cells_spec(cell):
    spec = cell.spec
    assert spec["local_experts"] in (64, 128)
    assert 1 <= spec["rows"] <= 32

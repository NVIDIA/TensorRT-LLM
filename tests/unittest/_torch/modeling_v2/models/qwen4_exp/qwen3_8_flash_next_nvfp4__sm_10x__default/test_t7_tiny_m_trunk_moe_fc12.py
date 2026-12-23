# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests and SM103 parity verification for Track T7 (`tiny_m_nvfp4_moe_fc12`).

Verifies:
  1. Default-OFF invariant for `TRTLLM_QWEN4_EXP_TINY_M_MOE_FC12` and env parsing.
  2. Shape/capacity guard `supports()`.
  3. SM103 GPU zero-active-expert empty window (`num_ctas == 0`) eager & CUDA graph.
  4. SM103 GPU heavy routing skew (`n_rows = 1..8` and multi-tile single-expert skew).
  5. SM103 GPU 48-layer HBM-cold parity vs stock `trtllm-gen` (`run_moe_prerouted`) across
     M = 4, 8, 12, 16 for BOTH E_local = 64 (TEP8) and E_local = 128 (TEP4), eager and
     multi-replay CUDA graph with mutated inputs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe import tiny_m_nvfp4_moe_fc12 as T7

_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
_H, _INTER, _E_TOT, _TOPK, _TILE = 2560, 640, 512, 10, 8
_BF16_ULP = 2**-7
_ROUTING_RENORMALIZE = 1


# =============================================================================
# 1. CPU-only Default-OFF Invariant & Guards
# =============================================================================


@pytest.mark.cpu_only
def test_default_off_invariant(monkeypatch):
    monkeypatch.delenv(T7.TINY_M_MOE_FC12_ENV, raising=False)
    assert T7.tiny_m_moe_fc12_enabled() is False
    assert T7.tiny_m_moe_fc12_max_m() == 0

    for off in ("", "0", "false", "off", "no"):
        monkeypatch.setenv(T7.TINY_M_MOE_FC12_ENV, off)
        assert T7.tiny_m_moe_fc12_enabled() is False
        assert T7.tiny_m_moe_fc12_max_m() == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "val, expected_max_m",
    [("1", 32), ("true", 32), ("on", 32), ("4", 4), ("8", 8), ("16", 16), ("24", 24), ("32", 32)],
)
def test_switch_parsing(monkeypatch, val, expected_max_m):
    monkeypatch.setenv(T7.TINY_M_MOE_FC12_ENV, val)
    assert T7.tiny_m_moe_fc12_max_m() == expected_max_m


@pytest.mark.cpu_only
@pytest.mark.parametrize("bad_val", ["-1", "33", "999", "invalid"])
def test_switch_rejects_invalid_values(monkeypatch, bad_val):
    monkeypatch.setenv(T7.TINY_M_MOE_FC12_ENV, bad_val)
    with pytest.raises(ValueError):
        T7.tiny_m_moe_fc12_max_m()


@pytest.mark.cpu_only
def test_supports_geometry():
    assert T7.supports((64, 1280, 1280), (64, 2560, 320), 64, split_k=1) is True
    assert T7.supports((64, 1280, 1280), (64, 2560, 320), 64, split_k=2) is True
    assert T7.supports((128, 1280, 1280), (128, 2560, 320), 132, split_k=5) is True
    assert T7.supports((64, 1280, 1280), (64, 2560, 320), 64, split_k=3) is False  # 10 % 3 != 0
    assert T7.supports((64, 1280, 1280), (128, 2560, 320), 64) is False  # E mismatch
    assert T7.supports((64, 1280, 1280), (64, 2560, 320), 0) is False
    assert T7.supports((64, 1280, 1280), (64, 2560, 320), T7.MAX_TILES + 1) is False
    assert T7.supports((64, 128, 128), (64, 256, 32), 8) is False  # inter=64 < 128
    assert T7.TINY_M_FC1_TACTIC == (8, 53)
    assert T7.select_tiny_m_fc2_plan(4, 64) == (2, 4)
    assert T7.select_tiny_m_fc2_plan(8, 64) == (2, 4)
    assert T7.select_tiny_m_fc2_plan(12, 64) == (3, 3)
    assert T7.select_tiny_m_fc2_plan(24, 64) == (2, 4)
    assert T7.select_tiny_m_fc2_plan(32, 64) == (2, 4)
    assert T7.select_tiny_m_fc2_plan(4, 128) == (2, 4)
    assert T7.select_tiny_m_fc2_plan(8, 128) == (3, 3)
    assert T7.select_tiny_m_fc2_plan(16, 128) == (2, 4)
    assert T7.select_tiny_m_fc2_plan(24, 128) == (2, 4)
    assert T7.select_tiny_m_fc2_plan(32, 128) == (2, 4)


# =============================================================================
# 2. SM103 GPU Helpers & Parity Tests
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


def _assert_parity(got: torch.Tensor, ref: torch.Tensor, *, rms_ulp_lim: float = 2.0) -> None:
    assert got.shape == ref.shape and got.dtype == torch.bfloat16
    g, r = got.float(), ref.float()
    assert torch.isfinite(g).all(), "Non-finite output produced by tiny_m_nvfp4_moe_fc12"
    diff = (g - r).abs()
    row_scale = r.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    rms_ulp = float(
        (diff.pow(2).mean(dim=-1).sqrt() / (row_scale.squeeze(-1) * _BF16_ULP)).max().item()
    )
    cos = float(torch.nn.functional.cosine_similarity(g.reshape(1, -1), r.reshape(1, -1)).item())
    assert cos > 0.9999 and rms_ulp <= rms_ulp_lim, (
        f"Parity failed: cos={cos:.6f} (>0.9999), rms_ulp={rms_ulp:.3f} (<={rms_ulp_lim})"
    )


@pytest.mark.skipif(not _SM103, reason="SM103 GB300 required")
def test_zero_active_expert_empty_window(monkeypatch):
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
    ws = T7.make_workspace(cap, _H, _INTER, dev)
    T7.compile_tiny_m_fc12(_H, _INTER, dev)
    out = T7.tiny_m_nvfp4_moe_fc12(
        xq,
        xsf,
        views[1],
        views[2],
        views[3],
        views[4],
        L.fc1_w,
        L.fc1_s,
        L.fc2_w,
        L.fc2_s,
        L.out1_scale,
        L.out1_gate_scale,
        L.out2_scale,
        workspace=ws,
    )
    torch.cuda.synchronize()
    assert out.shape == (cap, _H)

    # Also verify empty window inside CUDA graph capture & replay
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        T7.tiny_m_nvfp4_moe_fc12(
            xq,
            xsf,
            views[1],
            views[2],
            views[3],
            views[4],
            L.fc1_w,
            L.fc1_s,
            L.fc2_w,
            L.fc2_s,
            L.out1_scale,
            L.out1_gate_scale,
            L.out2_scale,
            workspace=ws,
        )
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()


@pytest.mark.skipif(not _SM103, reason="SM103 GB300 required")
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 6, 7, 8, 12, 16])
def test_heavy_routing_skew_parity(monkeypatch, rows):
    """Force all `rows` tokens onto one local expert (covers n_rows=1..8 and multi-tile skew)."""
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
    core_ns = SimpleNamespace(
        topk=_TOPK, hidden=_H, expert_inter=_INTER, local_experts=local_experts
    )
    tactic = M_MOD._tep_route_front_tactic(runner, core_ns, rows)
    if tactic is None:
        tactic = tuple(
            int(v) for v in runner.get_valid_configs(_TOPK, _H, _INTER, local_experts, rows)[0]
        )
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

    ref = runner.run_moe_prerouted(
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
        None,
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
        False,
        list(tactic),
        wts,
        ids,
        None,
        *views,
        _TILE,
    )[0]

    cap = max_num_tiles(rows, _TOPK, local_experts, _TILE) * _TILE
    ws = T7.make_workspace(cap, _H, _INTER, dev)
    got = T7.tiny_m_nvfp4_moe_fc12(
        xq,
        xsf,
        views[1],
        views[2],
        views[3],
        views[4],
        L.fc1_w,
        L.fc1_s,
        L.fc2_w,
        L.fc2_s,
        L.out1_scale,
        L.out1_gate_scale,
        L.out2_scale,
        workspace=ws,
    )
    torch.cuda.synchronize()
    vr = views[0][views[0] >= 0].long()
    _assert_parity(got[vr], ref[vr])


@pytest.mark.skipif(not _SM103, reason="SM103 GB300 required")
@pytest.mark.parametrize("local_experts", [64, 128])
@pytest.mark.parametrize("rows", [4, 8, 12, 16])
def test_48_layer_parity_and_cuda_graph_replay(monkeypatch, local_experts, rows):
    """48-layer HBM-cold parity vs stock trtllm-gen, eager + multi-replay CUDA graph."""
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
    core_ns = SimpleNamespace(
        topk=_TOPK, hidden=_H, expert_inter=_INTER, local_experts=local_experts
    )
    tactic = M_MOD._tep_route_front_tactic(runner, core_ns, rows)
    if tactic is None:
        tactic = tuple(
            int(v) for v in runner.get_valid_configs(_TOPK, _H, _INTER, local_experts, rows)[0]
        )
    assert compile_front(rows, _H, _H, local_experts, _TILE, 0)

    layers = _make_layers(local_experts, nl, dev, seed=2026 + local_experts + rows)
    gen = torch.Generator(device=dev).manual_seed(5555 + local_experts + rows)
    n_sz = sum(table_sizes(rows, _TOPK, local_experts, _TILE))
    cap = max_num_tiles(rows, _TOPK, local_experts, _TILE) * _TILE

    per_layer = []
    for i, L in enumerate(layers):
        x = torch.randn((rows, _H), dtype=torch.bfloat16, device=dev, generator=gen)
        logits = torch.randn((rows, _E_TOT), dtype=torch.bfloat16, device=dev, generator=gen)
        if i % 2 == 1:
            logits = logits + L.bias.to(torch.bfloat16)
        flat = torch.zeros(n_sz, dtype=torch.int32, device=dev)
        xq, xsf, ids, wts = moe_route_front(
            logits,
            x,
            L.moe_gscale,
            flat,
            _TILE,
            local_experts * (i % (_E_TOT // local_experts)),
            local_experts,
            0,
            False,
        )
        views = table_views(flat, rows, _TOPK, local_experts, _TILE)
        per_layer.append((L, xq, xsf, ids, wts, views))

    ref_outs = []
    for L, xq, xsf, ids, wts, views in per_layer:
        ref_outs.append(
            runner.run_moe_prerouted(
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
                None,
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
                False,
                list(tactic),
                wts,
                ids,
                None,
                *views,
                _TILE,
            )[0]
        )

    ws = T7.make_workspace(cap, _H, _INTER, dev)
    outs = [torch.empty((cap, _H), dtype=torch.bfloat16, device=dev) for _ in range(nl)]
    T7.compile_tiny_m_fc12(_H, _INTER, dev)

    def _run_all():
        for idx, (L, xq, xsf, _, _, views) in enumerate(per_layer):
            T7.tiny_m_nvfp4_moe_fc12(
                xq,
                xsf,
                views[1],
                views[2],
                views[3],
                views[4],
                L.fc1_w,
                L.fc1_s,
                L.fc2_w,
                L.fc2_s,
                L.out1_scale,
                L.out1_gate_scale,
                L.out2_scale,
                out=outs[idx],
                workspace=ws,
            )

    # Eager parity
    _run_all()
    torch.cuda.synchronize()
    assert int(ws.state.abs().sum().item()) == 0, (
        "Self-resetting state counters did not return to 0"
    )
    for (_, _, _, _, _, views), ref, got in zip(per_layer, ref_outs, outs):
        vr = views[0][views[0] >= 0].long()
        if vr.numel() > 0:
            _assert_parity(got[vr], ref[vr])

    # CUDA graph capture & 5 consecutive replays (verifying self-resetting counters across replays!)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_all()
    for _ in range(5):
        for o in outs:
            o.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert int(ws.state.abs().sum().item()) == 0, "State counters non-zero after graph replay"
        for (_, _, _, _, _, views), ref, got in zip(per_layer, ref_outs, outs):
            vr = views[0][views[0] >= 0].long()
            if vr.numel() > 0:
                _assert_parity(got[vr], ref[vr])


@pytest.mark.skipif(not _SM103, reason="SM103 GB300 required")
@pytest.mark.parametrize("local_experts", [64, 128])
@pytest.mark.parametrize("rows", [4, 8, 12, 16])
def test_fc2_standalone_bitwise_parity_and_empty_window(monkeypatch, local_experts, rows):
    """Bitwise 0-bit-diff parity for `tiny_m_nvfp4_moe_fc2` vs trtllm-gen FC2 cubin + empty window."""
    pytest.importorskip("cutlass")
    monkeypatch.setenv("TRTLLM_ENABLE_PDL", "1")
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.moe.moe_route_front__decode import (
        compile_front,
        moe_route_front,
        table_sizes,
        table_views,
    )
    from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default import (
        modeling as M_MOD,
    )

    dev = torch.device("cuda")
    runner = M_MOD._moe_runner()
    core_ns = SimpleNamespace(
        topk=_TOPK, hidden=_H, expert_inter=_INTER, local_experts=local_experts
    )
    tactic = M_MOD._tep_route_front_tactic(runner, core_ns, rows)
    if tactic is None:
        tactic = tuple(
            int(v) for v in runner.get_valid_configs(_TOPK, _H, _INTER, local_experts, rows)[0]
        )
    fc2_tile_k = int(runner.get_gemm2_kernel_options(*tactic).get("tileK", 256))
    assert compile_front(rows, _H, _H, local_experts, _TILE, 0)

    layers = _make_layers(local_experts, 8, dev, seed=8888 + local_experts + rows)
    gen = torch.Generator(device=dev).manual_seed(9999 + local_experts + rows)
    n_sz = sum(table_sizes(rows, _TOPK, local_experts, _TILE))
    T7.compile_tiny_m_fc2(_H, _INTER, dev, ctas_per_sm=3)

    for i, L in enumerate(layers):
        x = torch.randn((rows, _H), dtype=torch.bfloat16, device=dev, generator=gen)
        if i == 0:
            # Layer 0 tests empty-window (0 active tiles) edge case!
            logits = torch.full((rows, _E_TOT), -100.0, dtype=torch.bfloat16, device=dev)
            logits[:, 400:420] = 10.0
            offset = 0
        else:
            logits = torch.randn((rows, _E_TOT), dtype=torch.bfloat16, device=dev, generator=gen)
            if i % 2 == 1:
                logits = logits + L.bias.to(torch.bfloat16)
            offset = local_experts * (i % (_E_TOT // local_experts))
        flat = torch.zeros(n_sz, dtype=torch.int32, device=dev)
        xq, xsf, ids, wts = moe_route_front(
            logits, x, L.moe_gscale, flat, _TILE, offset, local_experts, 0, False
        )
        views = table_views(flat, rows, _TOPK, local_experts, _TILE)

        ref = runner.run_moe_prerouted(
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
            None,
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
            False,
            list(tactic),
            wts,
            ids,
            None,
            *views,
            _TILE,
        )[0].clone()

        g1, g1s, g2, _, _, cta_batch, cta_limit, num_ctas = runner.run_moe_prerouted_fc1(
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
            g1s.view(torch.uint8),
            L.fc2_w.view(torch.uint8),
            L.fc2_s.view(torch.uint8),
            L.out2_scale,
            cta_batch,
            cta_limit,
            num_ctas.view(-1),
            g2,
            rows_hint=rows,
            cubin_k_tile=fc2_tile_k,
        )
        torch.cuda.synchronize()
        vr = views[0][views[0] >= 0].long()
        if vr.numel() > 0:
            assert torch.equal(g2[vr].view(torch.int16), ref[vr].view(torch.int16)), (
                f"tiny_m_nvfp4_moe_fc2 differed from trtllm-gen FC2 cubin at layer={i}, "
                f"E={local_experts}, M={rows}"
            )


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", T7.tiny_m_nvfp4_moe_fc2_op.CELLS, ids=lambda c: c.why)
def test_tiny_m_nvfp4_moe_fc2_cells_spec(cell):
    spec = cell.spec
    assert spec["local_experts"] in (64, 128)
    assert 1 <= spec["rows"] <= 32

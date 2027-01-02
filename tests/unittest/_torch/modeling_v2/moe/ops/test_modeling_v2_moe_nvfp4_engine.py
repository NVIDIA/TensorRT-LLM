# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU test for the moe_nvfp4_engine catalog entry."""

from __future__ import annotations

import zlib
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401
from tensorrt_llm._torch.custom_ops import trtllm_gen_custom_ops as G
from tensorrt_llm._torch.kernels.blackwell.moe_nvfp4_engine import new_state
from tensorrt_llm._torch.modeling_v2.catalog._op import true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.catalog.moe.moe_nvfp4_engine import MoeNvfp4Engine
from tensorrt_llm._torch.modeling_v2.catalog.moe.moe_nvfp4_engine import moe_nvfp4_engine as op
from tensorrt_llm._torch.moe.core.trtllm_gen.nvfp4 import TrtllmGenNvfp4Weights
from tensorrt_llm._torch.moe.fused_moe.quantization import NVFP4TRTLLMGenFusedMoEMethod
from tensorrt_llm._torch.moe.fused_moe.trtllm_gen.decode_front import (
    max_num_tiles,
    prerouted_table_sizes,
)
from tensorrt_llm._utils import get_sm_version

__extra_import_path__ = ["~/tests/unittest/_torch/modeling_v2"]
from _validating import certifying, validating  # noqa: E402,F401

assert torch.cuda.is_available(), "moe_nvfp4_engine requires a CUDA device"
if get_sm_version() not in (100, 103):
    pytest.skip("moe_nvfp4_engine requires Blackwell SM100/SM103", allow_module_level=True)

_H, _INTER, _E, _E_LOCAL, _TOPK = 512, 256, 64, 32, 4
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _dequant_nvfp4(codes_u8: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    dev = codes_u8.device
    table = _E2M1.to(dev)
    lo = (codes_u8 & 0xF).long()
    hi = ((codes_u8 >> 4) & 0xF).long()
    lo_v = torch.where((lo & 8) != 0, -table[lo & 7], table[lo & 7])
    hi_v = torch.where((hi & 8) != 0, -table[hi & 7], table[hi & 7])
    vals = torch.stack((lo_v, hi_v), dim=-1).reshape(*codes_u8.shape[:-1], -1)
    sf = scales_u8.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return vals * sf


def _make_experts(seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w31_raw = torch.randint(
        0, 256, (_E_LOCAL, 2 * _INTER, _H // 2), dtype=torch.uint8, device="cuda", generator=g
    )
    w31s_raw = torch.randint(
        0x28, 0x48, (_E_LOCAL, 2 * _INTER, _H // 16), dtype=torch.uint8, device="cuda", generator=g
    ).view(torch.float8_e4m3fn)
    w2_raw = torch.randint(
        0, 256, (_E_LOCAL, _H, _INTER // 2), dtype=torch.uint8, device="cuda", generator=g
    )
    w2s_raw = torch.randint(
        0x28, 0x48, (_E_LOCAL, _H, _INTER // 16), dtype=torch.uint8, device="cuda", generator=g
    ).view(torch.float8_e4m3fn)

    w31 = w31_raw.clone()
    w31s = w31s_raw.clone()
    w2 = w2_raw.clone()
    w2s = w2s_raw.clone()
    module = SimpleNamespace(
        w3_w1_weight=w31,
        w2_weight=w2,
        w3_w1_weight_scale=w31s,
        w2_weight_scale=w2s,
        is_gated_activation=True,
        bias=False,
    )
    NVFP4TRTLLMGenFusedMoEMethod()._shuffle_all_experts(module)

    x_scale = 8.0
    h_scale = 4.0
    a1 = 0.03 + 0.02 * torch.rand(_E_LOCAL, device="cuda", generator=g)
    a2 = 0.03 + 0.02 * torch.rand(_E_LOCAL, device="cuda", generator=g)
    return SimpleNamespace(
        w31_raw=w31_raw,
        w31s_raw=w31s_raw,
        w2_raw=w2_raw,
        w2s_raw=w2s_raw,
        w31=w31,
        w31s=w31s,
        w2=w2,
        w2s=w2s,
        scale_c=(h_scale * a1).float().contiguous(),
        alpha1=a1.float().contiguous(),
        alpha2=a2.float().contiguous(),
        x_scale=x_scale,
    )


def _tables(ids: torch.Tensor, tile: int):
    m, k = ids.shape
    lid = ids.flatten().cpu().long()
    local = (lid >= 0) & (lid < _E_LOCAL)
    counts = torch.bincount(lid[local], minlength=_E_LOCAL)
    ncta = (counts + tile - 1) // tile
    offs = torch.cumsum(ncta, 0) - ncta
    sizes = prerouted_table_sizes(m, k, _E_LOCAL, tile)
    flat = torch.zeros(sum(sizes), dtype=torch.int32)
    e2p, p2t, batch, limit, nct, npad = torch.split(flat, sizes)
    for e in range(_E_LOCAL):
        for c in range(int(ncta[e])):
            cta = int(offs[e]) + c
            batch[cta] = e
            limit[cta] = min((cta + 1) * tile, int(offs[e]) * tile + int(counts[e]))
    rank = torch.zeros(_E_LOCAL, dtype=torch.long)
    e2p.fill_(-1)
    for i in range(m * k):
        if local[i]:
            e = int(lid[i])
            p = int(offs[e]) * tile + int(rank[e])
            rank[e] += 1
            e2p[i] = p
            p2t[p] = i // k
    nct[0] = int(ncta.sum())
    npad[0] = int(ncta.sum()) * tile
    return list(torch.split(flat.cuda(), sizes)), max_num_tiles(m, k, _E_LOCAL, tile) * tile


@pytest.mark.parametrize("cell", op.CELLS, ids=[c.why[:44] for c in op.CELLS])
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(op)
    s = cell.spec
    m, tile, n_max, tile_k = s["m"], s["tile"], s["n_max"], s["tile_k"]
    seed = zlib.crc32(cell.why.encode()) % 2**31
    ex = _make_experts(seed)
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    x = (torch.randn(m, _H, device="cuda", generator=g) * 0.5).bfloat16()
    xq, xsf = torch.ops.trtllm.fp4_quantize(
        x, torch.tensor([ex.x_scale], device="cuda"), 16, False, False
    )
    xsf_lin = xsf.view(torch.uint8).reshape(m, -1)
    probs = torch.full((_E,), 0.25 / (_E - _E_LOCAL), device="cuda")
    probs[:_E_LOCAL] = 0.75 / _E_LOCAL
    ids = (
        torch.multinomial(probs.unsqueeze(0).repeat(m, 1), _TOPK, replacement=False, generator=g)
        .int()
        .contiguous()
    )
    wts = torch.softmax(torch.randn(m, _TOPK, device="cuda", generator=g), -1).bfloat16()

    views, cap = _tables(ids, tile)
    e2p, p2t, batch, limit, nct, _ = views
    h = torch.zeros((cap, _INTER // 2), dtype=torch.uint8, device="cuda")
    hsf = torch.zeros((cap * _INTER // 16,), dtype=torch.uint8, device="cuda")
    out = torch.zeros((cap, _H), dtype=torch.bfloat16, device="cuda")
    state = new_state(xq.device)

    got_out = op(
        xq,
        xsf_lin,
        p2t,
        batch,
        limit,
        nct,
        ex.w31,
        ex.w31s.view(torch.uint8),
        ex.w2,
        ex.w2s.view(torch.uint8),
        ex.scale_c,
        ex.alpha1,
        ex.alpha2,
        h,
        hsf,
        out,
        state,
        tile=tile,
        n_max=n_max,
        tile_k=tile_k,
    )

    runner = G.FP4BlockScaleMoERunner(
        _E, _TOPK, None, None, _INTER, 0, _E_LOCAL, None, 1, False, G.ActType_TrtllmGen.SwiGlu.value
    )
    tactics = [
        list(map(int, t))
        for t in runner.get_runner().get_valid_configs(_TOPK, _H, _INTER, _E_LOCAL, m)
    ]
    tac = next((t for t in tactics if t[0] == tile), tactics[0])
    views_ref, _ = _tables(ids, tac[0])
    ref_e2p = views_ref[0]
    ref_runner = runner.forward(
        [
            None,
            None,
            xq,
            xsf.view(torch.float8_e4m3fn).flatten(),
            ex.w31,
            ex.w31s,
            None,
            None,
            None,
            None,
            ex.w2,
            ex.w2s,
            None,
            ex.scale_c,
            ex.alpha1,
            ex.alpha2,
            wts,
            ids,
        ],
        tactic=tac,
        prerouted=(views_ref, ids, wts),
    )[0]
    valid = e2p >= 0
    assert int(valid.sum()) > 0
    assert torch.equal(got_out[e2p[valid].long()], ref_runner[ref_e2p[valid].long()])

    if cell is op.CELLS[0]:
        bundle = TrtllmGenNvfp4Weights(
            fc1_weight=ex.w31,
            fc1_weight_scale=ex.w31s,
            fc2_weight=ex.w2,
            fc2_weight_scale=ex.w2s,
            fc1_alpha=ex.alpha1,
            fc1_scale_c=ex.scale_c,
            fc2_alpha=ex.alpha2,
            hidden_size=_H,
            intermediate_size_per_partition=_INTER,
            layout=MoeNvfp4Engine.weight_layout(_H, _INTER),
        )
        out_b = torch.zeros_like(out)
        with validating(op):
            got_b = op(
                xq,
                xsf_lin,
                p2t,
                batch,
                limit,
                nct,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                torch.zeros_like(h),
                torch.zeros_like(hsf),
                out_b,
                new_state(xq.device),
                tile=tile,
                n_max=n_max,
                tile_k=tile_k,
                weights=bundle,
            )
        assert torch.equal(got_b[e2p[valid].long()], got_out[e2p[valid].long()])

    x_deq = _dequant_nvfp4(xq, xsf_lin)
    w31_deq = _dequant_nvfp4(ex.w31_raw, ex.w31s_raw.view(torch.uint8))
    w2_deq = _dequant_nvfp4(ex.w2_raw, ex.w2s_raw.view(torch.uint8))
    with true_fp32_matmul():
        ref_unpacked = op.reference(
            x_deq, ids, w31_deq, w2_deq, ex.alpha1, ex.scale_c, ex.alpha2, e2p
        )
    rows = e2p[valid].long()
    got_valid = got_out[rows].float()
    ref_valid = ref_unpacked[rows]
    rel = ((got_valid - ref_valid).norm() / ref_valid.norm().clamp_min(1e-6)).item()
    assert rel < 0.05, f"unpacked reference rel err {rel:.3e}"


def test_guards_refuse_bad_n_max_and_too_many_experts() -> None:
    ex = _make_experts(5)
    xq = torch.zeros((1, _H // 2), dtype=torch.uint8, device="cuda")
    xsf = torch.zeros((1, _H // 16), dtype=torch.uint8, device="cuda")
    p2t = torch.zeros((16,), dtype=torch.int32, device="cuda")
    z = torch.zeros((1,), dtype=torch.int32, device="cuda")
    h = torch.zeros((16, _INTER // 2), dtype=torch.uint8, device="cuda")
    hsf = torch.zeros((16 * _INTER // 16,), dtype=torch.uint8, device="cuda")
    out = torch.zeros((16, _H), dtype=torch.bfloat16, device="cuda")
    state = new_state(xq.device)
    with pytest.raises(AssertionError, match="n_max"):
        with validating(op):
            op(
                xq,
                xsf,
                p2t,
                z,
                z,
                z,
                ex.w31,
                ex.w31s.view(torch.uint8),
                ex.w2,
                ex.w2s.view(torch.uint8),
                ex.scale_c,
                ex.alpha1,
                ex.alpha2,
                h,
                hsf,
                out,
                state,
                tile=16,
                n_max=48,
                tile_k=256,
            )
    with pytest.raises(AssertionError, match="xsf.shape"):
        with validating(op):
            op(
                xq,
                xsf[:, :-1].contiguous(),
                p2t,
                z,
                z,
                z,
                ex.w31,
                ex.w31s.view(torch.uint8),
                ex.w2,
                ex.w2s.view(torch.uint8),
                ex.scale_c,
                ex.alpha1,
                ex.alpha2,
                h,
                hsf,
                out,
                state,
                tile=16,
                n_max=16,
                tile_k=256,
            )
    with pytest.raises(AssertionError, match="xq must have dtype uint8"):
        with validating(op):
            op(
                torch.zeros((1, _H // 2), dtype=torch.float32, device="cuda"),
                xsf,
                p2t,
                z,
                z,
                z,
                ex.w31,
                ex.w31s.view(torch.uint8),
                ex.w2,
                ex.w2s.view(torch.uint8),
                ex.scale_c,
                ex.alpha1,
                ex.alpha2,
                h,
                hsf,
                out,
                state,
                tile=16,
                n_max=16,
                tile_k=256,
            )

    layout = MoeNvfp4Engine.weight_layout(_H, _INTER)
    bundle = TrtllmGenNvfp4Weights(
        fc1_weight=ex.w31,
        fc1_weight_scale=ex.w31s,
        fc2_weight=ex.w2,
        fc2_weight_scale=ex.w2s,
        fc1_alpha=ex.alpha1,
        fc1_scale_c=ex.scale_c,
        fc2_alpha=ex.alpha2,
        hidden_size=_H,
        intermediate_size_per_partition=_INTER,
        layout=layout,
    )
    with validating(op):
        op(
            xq,
            xsf,
            p2t,
            z,
            z,
            z,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            h,
            hsf,
            out,
            state,
            tile=16,
            n_max=16,
            tile_k=256,
            weights=bundle,
        )
    bad_bundle = replace(bundle, layout=replace(layout, fc1_half_order="gate_up"))
    with pytest.raises(AssertionError, match="TRTLLM-Gen NVFP4 weight layout mismatch"):
        with validating(op):
            op(
                xq,
                xsf,
                p2t,
                z,
                z,
                z,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                h,
                hsf,
                out,
                state,
                tile=16,
                n_max=16,
                tile_k=256,
                weights=bad_bundle,
            )

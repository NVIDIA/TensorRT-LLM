# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU phase-plan/scale/descriptor tests and SM103 GB300 GPU tests for `ml4_moe_engine`."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_103__tp.ops.moe.ml4_moe_kernel import (  # noqa: E501
    AR_PUSH_LAMPORT_3SLOT,
    HIDDEN,
    NUM_EXPERTS,
    SHARED_CTAS,
    Ml4MoeState,
    _resolve_cta_layout,
    ar_push_desc,
    default_shared_ctas,
    expand_fp8_128x128_scale_to_ue8m0_r128c4,
    is_exact_power_of_two_ue8m0,
    make_phase_plan_host,
    ml4_moe_engine,
    packed_ue8m0_to_r128c4,
    r128c4_to_packed_ue8m0,
    unswizzle_sf,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

_IS_SM103 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
_requires_sm103 = pytest.mark.skipif(not _IS_SM103, reason="requires GB300/SM103")
_STATES: dict[tuple[int, int], Ml4MoeState] = {}


@pytest.mark.cpu_only
def test_sm103_moe_phase_plan_scales_and_ar_desc() -> None:
    """152-SM (128 routed + 24 shared) phase plan, UE8M0 scale roundtrips, and AR push desc."""
    routed_ctas = 152 - SHARED_CTAS
    assert routed_ctas == 128

    for i_tp in (384, 768, 1536):
        for m_max in range(1, 9):
            nsh = default_shared_ctas(i_tp, m_max)
            r_ctas = 152 - nsh
            plan, nb_cap = make_phase_plan_host(r_ctas, m_max, i_tp=i_tp)
            assert nb_cap == 2
            covered = []
            for c in range(r_ctas):
                w = plan[4][c][m_max]
                b0, nb = w & 0xFFFF, w >> 16
                covered.extend(range(b0, b0 + nb))
            assert covered == list(range(HIDDEN // 32))
    assert default_shared_ctas(1536, 4) == 24
    assert default_shared_ctas(1536, 8) == 12
    assert default_shared_ctas(768, 4) == 24
    assert default_shared_ctas(768, 5) == 24
    assert default_shared_ctas(768, 8) == 12
    assert default_shared_ctas(384, 4) == 24
    assert default_shared_ctas(384, 8) == 12
    # Reduced SM budgets (e.g., 80-SM MIG B300) shrink default nsh to keep >= MIN_CTAS routed CTAs.
    assert _resolve_cta_layout(80, 1536, 4, shared=True) == (64, 16)
    assert _resolve_cta_layout(80, 768, 4, shared=True) == (68, 12)
    assert _resolve_cta_layout(80, 384, 4, shared=True) == (68, 12)
    assert _resolve_cta_layout(80, 1536, 8, shared=True) == (68, 12)
    assert _resolve_cta_layout(152, 1536, 4, shared=True) == (128, 24)
    assert _resolve_cta_layout(152, 1536, 8, shared=True) == (140, 12)
    # Explicit overrides still fail validation when they violate MIN_CTAS or the SM budget.
    with pytest.raises(ValueError, match="num_ctas=56"):
        _resolve_cta_layout(80, 1536, 4, shared=True, shared_ctas=24)
    with pytest.raises(ValueError, match="num_ctas=56"):
        _resolve_cta_layout(80, 1536, 4, shared=True, nsh_override=24)
    with pytest.raises(ValueError, match="num_ctas=56"):
        _resolve_cta_layout(80, 1536, 4, shared=True, num_ctas=56)
    with pytest.raises(ValueError, match="exceeds 80 SMs"):
        _resolve_cta_layout(80, 1536, 4, shared=True, num_ctas=72)
    with pytest.raises(ValueError, match="num_ctas="):
        _resolve_cta_layout(66, 1536, 4, shared=True)
    for sms in (67, 72, 76, 80, 88, 148, 152):
        for i_tp in (384, 768, 1536):
            for m_max in range(1, 9):
                r_ctas, nsh = _resolve_cta_layout(sms, i_tp, m_max, shared=True)
                assert r_ctas >= 64 and r_ctas + nsh <= sms
                plan, _ = make_phase_plan_host(r_ctas, m_max, i_tp=i_tp)
                assert len(plan[4]) == r_ctas

    # Cumulative-load CTA-perm planner invariants across TP16/TP8 low-M cells.
    nb2_full = HIDDEN // 32
    for i_tp, m_max, nsh in ((384, 4, 24), (384, 8, 12), (768, 4, 24), (768, 8, 12)):
        r_ctas = 152 - nsh
        plan, nb_cap = make_phase_plan_host(r_ctas, m_max, i_tp=i_tp, cum_balance=True)
        assert nb_cap == 2
        covered = []
        for c in range(r_ctas):
            w = plan[4 * m_max][c][m_max]
            b0, nb = w & 0xFFFF, w >> 16
            covered.extend(range(b0, b0 + nb))
        assert covered == list(range(nb2_full))
        u1_full = 2 * i_tp // 32
        for g in (4, 4 * m_max):
            ng = (g + 3) // 4
            for p in range(ng):
                n_p = min(4, g - 4 * p)
                total = n_p * u1_full * 6
                items_cov = []
                for c in range(r_ctas):
                    w = plan[g][c][p]
                    a, b = w & 0xFFFF, w >> 16
                    if b > a:
                        items_cov.extend(range(a, b))
                assert sorted(items_cov) == list(range(total))

    # Lossless FP8_PB_WO -> R128c4 and packed MN-major int32 -> R128c4 round-trips.
    gen = torch.Generator().manual_seed(2026)
    for n, k in ((3072, 6144), (6144, 1536), (1536, 6144), (6144, 768), (768, 6144), (6144, 384)):
        n_blk, k_blk = n // 128, k // 128
        exps = torch.randint(-30, 30, (n_blk, 1, k_blk, 1), dtype=torch.int32, generator=gen)
        s = torch.ldexp(torch.ones_like(exps, dtype=torch.float32), exps)
        r128c4, ok = expand_fp8_128x128_scale_to_ue8m0_r128c4(s, n, k, strict=True)
        assert ok
        rec = torch.exp2(unswizzle_sf(r128c4, n, k // 32).float() - 127.0)
        want = s.reshape(n_blk, k_blk).repeat_interleave(128, dim=0).repeat_interleave(4, dim=1)
        assert torch.equal(rec, want)

        packed = r128c4_to_packed_ue8m0(r128c4, n, k)
        assert packed.dtype == torch.int32 and packed.stride() == (1, n)
        r128c4_rt = packed_ue8m0_to_r128c4(packed, k)
        assert torch.equal(r128c4_rt, r128c4)

    assert not is_exact_power_of_two_ue8m0([[1.0, 1.5]])
    with pytest.raises(ValueError):
        expand_fp8_128x128_scale_to_ue8m0_r128c4(
            [[1.0, math.ldexp(1.0, -130)]], 128, 256, strict=True
        )

    # AR push descriptor validation across TP4/TP8/TP16.
    for world in (4, 8, 16):
        desc = ar_push_desc(
            0x10000,
            0x20000,
            rank=world - 1,
            world=world,
            max_tokens=16384,
            device="cpu",
            mode=AR_PUSH_LAMPORT_3SLOT,
        )
        assert desc.tolist() == [1, 0x10000, 0x20000, world - 1, world, 16384, 1, 0]
    with pytest.raises(ValueError):
        ar_push_desc(0x10000, 0x20000, rank=0, world=2, max_tokens=16, device="cpu")


def _state(m: int, inter: int) -> Ml4MoeState:
    key = (m, inter)
    if key not in _STATES:
        _STATES[key] = Ml4MoeState(
            torch.device("cuda"),
            num_tokens=m,
            inter=inter,
            shared_inter=inter,
            shared=True,
            locality_mode="none",
        )
    return _STATES[key]


def _make_operands(inter: int, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    fc1_w = torch.randint(
        0,
        256,
        (NUM_EXPERTS, 2 * inter, HIDDEN // 2),
        generator=gen,
        device="cuda",
        dtype=torch.uint8,
    )
    fc1_s = (
        torch.rand((NUM_EXPERTS, 2 * inter, HIDDEN // 16), generator=gen, device="cuda") * 0.75
        + 0.25
    ).to(torch.float8_e4m3fn)
    fc2_w = torch.randint(
        0, 256, (NUM_EXPERTS, HIDDEN, inter // 2), generator=gen, device="cuda", dtype=torch.uint8
    )
    fc2_s = (
        torch.rand((NUM_EXPERTS, HIDDEN, inter // 16), generator=gen, device="cuda") * 0.75 + 0.25
    ).to(torch.float8_e4m3fn)
    out1_gate = torch.full((NUM_EXPERTS,), 2e-3, dtype=torch.float32, device="cuda")
    out1 = torch.full((NUM_EXPERTS,), 2e-3, dtype=torch.float32, device="cuda")
    out2 = torch.full((NUM_EXPERTS,), 1e-3, dtype=torch.float32, device="cuda")
    router = (torch.randn((NUM_EXPERTS, HIDDEN), generator=gen, device="cuda") * 0.02).to(
        torch.bfloat16
    )
    gscale = torch.tensor([134.4], dtype=torch.float32, device="cuda")
    gu_w = (torch.randn((2 * inter, HIDDEN), generator=gen, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    gu_s = torch.ldexp(
        torch.ones((2 * inter // 128, HIDDEN // 128), device="cuda"),
        torch.randint(-6, 4, (2 * inter // 128, HIDDEN // 128), generator=gen, device="cuda"),
    )
    gu_sf, ok = expand_fp8_128x128_scale_to_ue8m0_r128c4(gu_s, 2 * inter, HIDDEN, strict=True)
    assert ok
    # Verify CUDA packed MN-major int32 -> R128c4 produces identical scale bytes.
    gu_sf_via_packed = packed_ue8m0_to_r128c4(
        r128c4_to_packed_ue8m0(gu_sf, 2 * inter, HIDDEN), HIDDEN
    )
    assert torch.equal(gu_sf_via_packed, gu_sf)
    dn_w = (torch.randn((HIDDEN, inter), generator=gen, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    dn_s = torch.ldexp(
        torch.ones((HIDDEN // 128, inter // 128), device="cuda"),
        torch.randint(-6, 4, (HIDDEN // 128, inter // 128), generator=gen, device="cuda"),
    )
    dn_sf, ok = expand_fp8_128x128_scale_to_ue8m0_r128c4(dn_s, HIDDEN, inter, strict=True)
    assert ok
    dn_sf_via_packed = packed_ue8m0_to_r128c4(r128c4_to_packed_ue8m0(dn_sf, HIDDEN, inter), inter)
    assert torch.equal(dn_sf_via_packed, dn_sf)
    return dict(
        fc1_w=fc1_w,
        fc1_s=fc1_s,
        fc2_w=fc2_w,
        fc2_s=fc2_s,
        out1_gate=out1_gate,
        out1=out1,
        out2=out2,
        router=router,
        gscale=gscale,
        shared=(gu_w, gu_sf, dn_w, dn_sf),
    )


@_requires_sm103
@pytest.mark.parametrize(
    "cell", ml4_moe_engine.CELLS, ids=[c.why[:48] for c in ml4_moe_engine.CELLS]
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_moe_engine)
    m, inter = cell.spec["tokens"], cell.spec["inter"]
    ops = _make_operands(inter, seed=1000 + inter + m)
    st = _state(m, inter)
    sms_all = torch.cuda.get_device_properties(st.device).multi_processor_count
    assert st.locality_mode == "none"
    assert st.nsh == default_shared_ctas(inter, m, num_sms=sms_all)
    assert st.num_ctas + st.nsh <= sms_all
    layer = st.layer(
        ops["fc1_w"],
        ops["fc1_s"],
        ops["fc2_w"],
        ops["fc2_s"],
        ops["out1_gate"],
        ops["out1"],
        ops["out2"],
        ops["router"],
        ops["gscale"],
        shared_weights=ops["shared"],
    )
    gen = torch.Generator(device="cuda").manual_seed(2026 + m)
    hidden = torch.randn((m, HIDDEN), generator=gen, device="cuda").to(torch.bfloat16)
    out = ml4_moe_engine(hidden, layer)
    assert torch.equal(out.view(torch.int16), ml4_moe_engine(hidden, layer).view(torch.int16))
    ref = ml4_moe_engine.reference(hidden, layer)
    assert_within_ulp(out, ref, element_ulp=4.0, rms_ulp=0.5)


@_requires_sm103
@pytest.mark.parametrize("inter", (1536, 768, 384), ids=("tp4", "tp8", "tp16"))
def test_cuda_graph_replay(inter: int) -> None:
    ops = _make_operands(inter, seed=999 + inter)
    st = _state(4, inter)
    layer = st.layer(
        ops["fc1_w"],
        ops["fc1_s"],
        ops["fc2_w"],
        ops["fc2_s"],
        ops["out1_gate"],
        ops["out1"],
        ops["out2"],
        ops["router"],
        ops["gscale"],
        shared_weights=ops["shared"],
    )
    x = torch.randn((4, HIDDEN), device="cuda", dtype=torch.bfloat16)
    out = torch.empty((4, HIDDEN), device="cuda", dtype=torch.bfloat16)
    ml4_moe_engine(x, layer, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ml4_moe_engine(x, layer, out=out)
    for seed in range(3):
        gen = torch.Generator(device="cuda").manual_seed(500 + seed)
        x.copy_(torch.randn((4, HIDDEN), generator=gen, device="cuda").to(torch.bfloat16))
        graph.replay()
        torch.cuda.synchronize()
        assert_within_ulp(out, ml4_moe_engine.reference(x, layer), element_ulp=4.0, rms_ulp=0.5)

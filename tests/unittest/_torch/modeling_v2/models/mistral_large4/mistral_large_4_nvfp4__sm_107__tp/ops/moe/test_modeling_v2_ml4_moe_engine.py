# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU CTA-claim bijection/phase-plan tests and SM107 GPU tests for `ml4_moe_engine`."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.gemm.locality import (  # noqa: E501
    LocalityMap,
    build_logical_map_host,
    build_sm_table_host,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.mistral_large_4_nvfp4__sm_107__tp.ops.moe.ml4_moe_kernel import (  # noqa: E501
    HIDDEN,
    NUM_EXPERTS,
    Ml4MoeState,
    build_claim_map_host,
    expand_fp8_128x128_scale_to_ue8m0_r128c4,
    interleave_expert_slots_by_die,
    is_exact_power_of_two_ue8m0,
    make_phase_plan_host,
    ml4_moe_engine,
    simulate_moe_cta_claim,
    unswizzle_sf,
)

__extra_import_path__ = ["../../../../.."]
from _validating import assert_within_ulp, certifying  # noqa: E402,F401

_IS_SM107 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7)
_requires_sm107 = pytest.mark.skipif(not _IS_SM107, reason="requires VR200/SM107")
_STATES: dict[tuple, Ml4MoeState] = {}


@pytest.mark.cpu_only
def test_moe_cta_claim_bijection_phase_plan_and_scales() -> None:
    """Bijective CTA-claim regression under contended SM schedules, plus phase plan,
    die-interleaved slot ordering and lossless FP8_PB_WO -> UE8M0 R128c4 expansion."""
    # MV2-EXCEPTION(unit-test): regression test for bijective uGPU CTA slot claiming under SM contention
    num_sms = 212
    d0 = list(range(0, 200, 2))
    d1 = list(range(1, 200, 2))
    rem = list(range(200, 212))
    tbl = build_sm_table_host([d0, d1], num_sms)
    assert len(tbl) == num_sms and all(tbl[sm] == -1 for sm in rem)

    for per_domain, extra, allow_idle in ((94, 24, False), (96, 0, True), (64, 24, True)):
        active = 2 * per_domain + extra
        lmap, _ = build_logical_map_host(
            [d0, d1], rem, num_sms, per_domain=per_domain, extra=extra, allow_idle=allow_idle
        )
        claim_map = build_claim_map_host(lmap, active)
        assert sorted(claim_map) == list(range(num_sms))
        # Idle schedule preserves original die-local lmap.
        assert simulate_moe_cta_claim(claim_map, list(range(num_sms)), active) == lmap
        # Heavily contended schedules (repeated SMs, single SM) still yield an exact bijection.
        for sched in (
            [0] * num_sms,
            [sm % 188 for sm in range(num_sms)],
            [sm for sm in range(num_sms) if sm != d0[0]] + [rem[0]],
        ):
            out = simulate_moe_cta_claim(claim_map, sched, active)
            assert sorted(v for v in out if v >= 0) == list(range(active))
            assert out.count(-1) == num_sms - active

    # Phase plan covers all 192 FC2 blocks and split FC1 ranges for TP16/TP8/TP4.
    for i_tp in (384, 768, 1536):
        for die_aware in (False, True):
            plan, nb_cap = make_phase_plan_host(188, 4, i_tp=i_tp, die_aware=die_aware)
            assert 1 <= nb_cap <= 2
            covered = []
            for c in range(188):
                w = plan[4][c][4]
                b0, nb = w & 0xFFFF, w >> 16
                covered.extend(range(b0, b0 + nb))
            assert covered == list(range(192))

    # Die interleaving preserves all expert ids and pairs die-0/die-1 slots.
    ordered = interleave_expert_slots_by_die([0, 1, 2, 64, 65, 66], half_e=64)
    assert sorted(ordered) == [0, 1, 2, 64, 65, 66]
    assert ordered[0] < 64 and ordered[1] < 64 and ordered[2] >= 64 and ordered[3] >= 64

    # Lossless FP8_PB_WO scale expansion round-trip and non-power-of-two rejection.
    exps = torch.randint(-40, 40, (6, 1, 48, 1), dtype=torch.int32)
    s = torch.ldexp(torch.ones_like(exps, dtype=torch.float32), exps)
    r128c4, ok = expand_fp8_128x128_scale_to_ue8m0_r128c4(s, 768, 6144, strict=True)
    assert ok
    rec = torch.exp2(unswizzle_sf(r128c4, 768, 6144 // 32).float() - 127.0)
    want = s.reshape(6, 48).repeat_interleave(128, dim=0).repeat_interleave(4, dim=1)
    assert torch.equal(rec, want)
    assert not is_exact_power_of_two_ue8m0([[1.0, 1.5]])
    with pytest.raises(ValueError):
        expand_fp8_128x128_scale_to_ue8m0_r128c4(
            [[1.0, math.ldexp(1.0, -130)]], 128, 256, strict=True
        )


def _state(m: int, inter: int, locality_mode: str) -> Ml4MoeState:
    key = (m, inter, locality_mode)
    if key not in _STATES:
        if locality_mode != "none":
            ok, why = LocalityMap.is_available(torch.cuda.current_device())
            if not ok:
                pytest.skip(f"requires dual-domain Rubin locality: {why}")
        _STATES[key] = Ml4MoeState(
            torch.device("cuda"),
            num_tokens=m,
            inter=inter,
            shared_inter=inter,
            shared=True,
            locality_mode=locality_mode,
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
    dn_w = (torch.randn((HIDDEN, inter), generator=gen, device="cuda") * 0.5).to(
        torch.float8_e4m3fn
    )
    dn_s = torch.ldexp(
        torch.ones((HIDDEN // 128, inter // 128), device="cuda"),
        torch.randint(-6, 4, (HIDDEN // 128, inter // 128), generator=gen, device="cuda"),
    )
    dn_sf, ok = expand_fp8_128x128_scale_to_ue8m0_r128c4(dn_s, HIDDEN, inter, strict=True)
    assert ok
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


@_requires_sm107
@pytest.mark.parametrize(
    "cell", ml4_moe_engine.CELLS, ids=[c.why[:48] for c in ml4_moe_engine.CELLS]
)
def test_certified_cells(cell, certifying) -> None:  # noqa: F811
    certifying(ml4_moe_engine)
    m, inter, locality_mode = cell.spec["tokens"], cell.spec["inter"], cell.spec["locality_mode"]
    ops = _make_operands(inter, seed=1000 + inter + m)
    st = _state(m, inter, locality_mode)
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


@_requires_sm107
def test_cuda_graph_replay() -> None:
    ops = _make_operands(768, seed=999)
    st = _state(4, 768, "none")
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

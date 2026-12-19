# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Track T4 unit tests: low-batch b=1..4 (rows=4, 8, 12, 16) GDN conv_lean_v4 + promote_x +
cached_replay_norm_update (including cluster-reduced DSMEM norm for tpc in 1, 2, 4) across
TEP8 (2k/6v, c=1280, stride=2064) and TEP4 (4k/12v, c=2560, stride=4120).
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.norm.rms_norm_gated_token_major import (
    rms_norm_gated_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_triton_update import (
    causal_conv1d_triton_update,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_conv_lean import (
    _conv_v4_plan,
    conv_lean,
    gdn_promote_x,
    promote_x,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_conv_lean import (
    precompile as precompile_conv_lean,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.qwen3_8_flash_next_nvfp4__sm_10x__default.ops.ssm import (  # noqa: E501
    gdn_cached_replay_cute__verify as cr,
)
from tensorrt_llm._torch.modules.fla.replay_promotion import promote_conv_and_advance_replay_triton

_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != archs.SM_103,
    reason="Track T4 GPU tests require SM103 (GB300)",
)

K = 128
V = 128
HIST = 16
T = 4
PAD = -1

_GEOMS = (
    pytest.param((2, 6, 1280, 2064), id="tep8_2k6v_c1280"),
    pytest.param((4, 12, 2560, 4120), id="tep4_4k12v_c2560"),
)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "tpc,expected", [(1, True), (2, True), (4, True), (8, True), (12, False), (24, True)]
)
def test_norm_tpc_ok_cluster_and_whole_head(tpc, expected):
    assert cr.norm_tpc_ok(1, 4, True, {"tpc": tpc, "warps": min(tpc, 4)}) is expected
    assert cr.norm_tpc_ok(1, 3, True, {"tpc": tpc, "warps": min(tpc, 4)}) is False


@pytest.mark.cpu_only
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_norm_tpc_ok_default_config_lowbatch(n):
    assert cr.norm_tpc_ok(n, 4, True, None) is True
    for h in (2, 4):
        assert cr.default_config(n, 4, True, h=h, norm=True) == dict(
            tpc=8, warps=8, pf=1, minb=1, early_acc=True
        )
    # Non-norm and DP (h=16) default configs remain untouched.
    assert cr.default_config(n, 4, True, h=2, norm=False) == cr.default_config(n, 4, True)
    assert cr.default_config(n, 4, True, h=16, norm=True) == cr.default_config(n, 4, True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("c,stride", [(1280, 2064), (2560, 4120), (10240, 16480)])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 16])
def test_conv_v4_plan_covers_tep8_tep4_dp(c, stride, n):
    plan = _conv_v4_plan(c, n, stride, 36 * c * 3, 0, 0, 0, 0)
    assert plan is not None
    th, cpth = plan
    assert cpth in (1, 2, 4, 8) and c % (th * cpth) == 0
    if n <= 4 and c <= 2560:
        assert plan == (128, 1)


def _make_slots(n: int, slots_n: int, pad_last: bool = False) -> torch.Tensor:
    base = [slots_n - 1, 0, 17, 23][:n]
    assert len(set(base)) == n, f"duplicate slots: {base}"
    s = torch.tensor(base, dtype=torch.int32, device="cuda")
    if pad_last and n >= 2:
        s[n - 1] = PAD
    return s


@_GPU
@pytest.mark.parametrize("geom", _GEOMS)
@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("graph", [False, True])
def test_conv_lean_v4_and_promote_x_bitwise_vs_stock(geom, n, graph):
    """Bitwise parity of conv_lean (v4) + promote_x against stock transpose +
    causal_conv1d_triton_update + transpose + promote_conv_and_advance_replay_triton across all
    acceptance counts 1..4, dummy requests, pad slots, separate replay slots, and repeated CUDA
    graph replays."""
    _, _, c, stride = geom
    layers, slots_n = 4, 64
    precompile_conv_lean(c, T, HIST, stride, torch.device("cuda"))
    gen = torch.Generator(device="cuda").manual_seed(4000 + c + n * 13 + int(graph))

    page0 = torch.randn(slots_n, layers, c, 3, generator=gen, device="cuda").to(torch.bfloat16)
    ws = [
        torch.randn(c, 4, generator=gen, device="cuda").to(torch.bfloat16) * 0.25
        for _ in range(layers)
    ]
    slots = _make_slots(n, slots_n, pad_last=False)
    rows = torch.arange(n, dtype=torch.int32, device="cuda").flip(0)
    replay = torch.tensor([5, 19, 2, 41][:n], dtype=torch.int32, device="cuda")
    dummy = torch.zeros(n, dtype=torch.bool, device="cuda")
    if n >= 2:
        dummy[n - 1] = True

    meta0 = torch.randint(0, HIST + 1, (slots_n, 2), generator=gen, device="cuda").int()
    meta0[:, 1] %= 2

    lp, sp = page0.clone(), page0.clone()
    lm, sm = meta0.clone(), meta0.clone()
    xsave = torch.zeros(layers, n, T, c, dtype=torch.bfloat16, device="cuda")
    snaps = torch.zeros(layers, n, T, c, 3, dtype=torch.bfloat16, device="cuda")
    proj = torch.empty(n * T, stride, dtype=torch.bfloat16, device="cuda")
    acc = torch.empty(n, dtype=torch.int32, device="cuda")

    def run_lean():
        outs = []
        for i in range(layers):
            outs.append(
                conv_lean(proj[:, :c], ws[i], lp[:, i], slots, rows, xsave[i], T, pad_slot_id=PAD)
            )
        promote_x(
            lp.permute(1, 0, 2, 3),
            xsave,
            rows,
            slots,
            acc,
            dummy,
            lm[:, 0],
            lm[:, 1],
            T,
            HIST,
            replay_slots=replay,
            pad_slot_id=PAD,
        )
        return outs

    def run_stock():
        outs = []
        for i in range(layers):
            x3 = torch.transpose(torch.reshape(proj[:, :c], [n, T, c]), 1, 2)
            o = causal_conv1d_triton_update(
                x=x3,
                conv_state=sp[:, i],
                weight=ws[i],
                bias=None,
                activation="silu",
                conv_state_indices=slots,
                pad_slot_id=PAD,
                num_accepted_tokens=None,
                intermediate_conv_window=snaps[i],
                intermediate_state_indices=rows,
                launch_dependent_kernels=True,
                launch_with_pdl_wait=False,
            )
            outs.append(torch.reshape(torch.transpose(o, 1, 2), [n * T, c]))
        promote_conv_and_advance_replay_triton(
            sp.permute(1, 0, 2, 3),
            snaps,
            rows,
            acc,
            slots,
            num_accepted_tokens=acc,
            replay_pnat=sm[:, 0],
            replay_cache_buf_idx=sm[:, 1],
            dummy_request_mask=dummy,
            replay_step_width=T,
            replay_history_size=HIST,
            replay_indices=replay,
            position_source_is_token_count=True,
        )
        return outs

    proj.copy_(torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16))
    acc.copy_(torch.ones(n, dtype=torch.int32, device="cuda"))
    if graph:
        # Warm eagerly then reset state before capture.
        run_lean()
        run_stock()
        torch.cuda.synchronize()
        lp.copy_(page0)
        sp.copy_(page0)
        lm.copy_(meta0)
        sm.copy_(meta0)
        lg, sg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(lg):
            l_outs = run_lean()
        with torch.cuda.graph(sg):
            s_outs = run_stock()

    for step in range(8):
        proj.copy_(torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16))
        acc.copy_(
            torch.tensor(
                [((g_i + step) % T) + 1 for g_i in range(n)], dtype=torch.int32, device="cuda"
            )
        )
        if graph:
            lg.replay()
            sg.replay()
        else:
            l_outs, s_outs = run_lean(), run_stock()
        torch.cuda.synchronize()
        for i in range(layers):
            for b in range(n):
                if int(slots[b]) != PAD:
                    assert torch.equal(
                        l_outs[i][b * T : (b + 1) * T], s_outs[i][b * T : (b + 1) * T]
                    )
        assert torch.equal(lp, sp), f"step {step}: promoted conv pool mismatch"
        assert torch.equal(lm, sm), f"step {step}: replay bookkeeping mismatch"


@_GPU
@pytest.mark.parametrize("geom", _GEOMS)
@pytest.mark.parametrize("n", [2, 3, 4])
def test_conv_lean_v4_and_promote_x_pad_slot(geom, n):
    """Pad slot (-1) is skipped cleanly by both conv_lean_v4 and promote_x without touching
    xsave, pool, or bookkeeping."""
    _, _, c, stride = geom
    layers, slots_n = 2, 32
    gen = torch.Generator(device="cuda").manual_seed(4500 + c + n)
    page = torch.randn(slots_n, layers, c, 3, generator=gen, device="cuda").to(torch.bfloat16)
    w = torch.randn(c, 4, generator=gen, device="cuda").to(torch.bfloat16) * 0.25
    slots = _make_slots(n, slots_n, pad_last=True)
    rows = torch.arange(n, dtype=torch.int32, device="cuda")
    replay = torch.tensor([4, 11, 2, 19][:n], dtype=torch.int32, device="cuda")
    dummy = torch.zeros(n, dtype=torch.bool, device="cuda")
    acc = torch.tensor([(i % T) + 1 for i in range(n)], dtype=torch.int32, device="cuda")
    proj = torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16)
    xsave = torch.full((layers, n, T, c), 3.0, dtype=torch.bfloat16, device="cuda")
    meta = torch.randint(0, HIST + 1, (slots_n, 2), generator=gen, device="cuda").int()
    meta[:, 1] %= 2

    for i in range(layers):
        out = conv_lean(proj[:, :c], w, page[:, i], slots, rows, xsave[i], T, pad_slot_id=PAD)
        x3 = torch.transpose(torch.reshape(proj[:, :c], [n, T, c]), 1, 2)
        snaps = torch.zeros(n, T, c, 3, dtype=torch.bfloat16, device="cuda")
        stock = causal_conv1d_triton_update(
            x=x3,
            conv_state=page[:, i].clone(),
            weight=w,
            bias=None,
            activation="silu",
            conv_state_indices=slots,
            pad_slot_id=PAD,
            num_accepted_tokens=None,
            intermediate_conv_window=snaps,
            intermediate_state_indices=rows,
            launch_dependent_kernels=True,
            launch_with_pdl_wait=False,
        )
        stock2 = torch.reshape(torch.transpose(stock, 1, 2), [n * T, c])
        torch.cuda.synchronize()
        for b in range(n - 1):
            assert torch.equal(out[b * T : (b + 1) * T], stock2[b * T : (b + 1) * T])
        assert torch.equal(
            xsave[i, n - 1], torch.full((T, c), 3.0, dtype=torch.bfloat16, device="cuda")
        )

    ref_pool, ref_pnat, ref_cbi = gdn_promote_x.reference(
        page.permute(1, 0, 2, 3),
        xsave,
        rows,
        slots,
        acc,
        dummy,
        meta[:, 0],
        meta[:, 1],
        replay,
        T,
        HIST,
        PAD,
    )
    promote_x(
        page.permute(1, 0, 2, 3),
        xsave,
        rows,
        slots,
        acc,
        dummy,
        meta[:, 0],
        meta[:, 1],
        T,
        HIST,
        replay_slots=replay,
        pad_slot_id=PAD,
    )
    torch.cuda.synchronize()
    assert torch.equal(page.permute(1, 0, 2, 3), ref_pool)
    assert torch.equal(meta[:, 0], ref_pnat) and torch.equal(meta[:, 1], ref_cbi)


@_GPU
@pytest.mark.parametrize("geom", _GEOMS)
@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(None, id="default_lowbatch"),
        pytest.param(dict(tpc=8, warps=8, pf=0, minb=4, early_acc=True), id="tpc8_w8_pf0"),
        pytest.param(dict(tpc=4, warps=4, pf=0, minb=4, early_acc=True), id="tpc4_cl2"),
        pytest.param(dict(tpc=2, warps=2, pf=0, minb=4, early_acc=True), id="tpc2_cl4"),
        pytest.param(dict(tpc=1, warps=1, pf=0, minb=4, early_acc=True), id="tpc1_cl8"),
    ],
)
@pytest.mark.parametrize("wrap_p", [0, 7, 14])
def test_cached_replay_norm_update_lowbatch_bitwise(geom, n, cfg, wrap_p):
    """Bitwise parity of cached_replay_norm_update (output + ssm_states + old_u/old_k/old_G)
    vs plain cached_replay_update + rms_norm_gated_token_major across TEP8/TEP4, n=1..4,
    fresh/non-wrap/wrap histories, and pad slots."""
    H, HV, c, stride = geom
    slots_n = 32
    gen = torch.Generator(device="cuda").manual_seed(5000 + c + n * 17 + wrap_p)
    proj = torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16) * 0.5
    mq_out = torch.randn(n * T, c, generator=gen, device="cuda").to(torch.bfloat16) * 0.5
    qv, kv, vv = torch.split(mq_out, [H * K, H * K, HV * V], 1)
    z = proj[:, c : c + HV * V]
    a = proj[:, c + HV * V : c + HV * V + HV]
    b = proj[:, c + HV * V + HV : c + HV * V + 2 * HV]
    a_log = (torch.randn(HV, generator=gen, device="cuda") * 0.3 - 1.0).float()
    dt_bias = (torch.randn(HV, generator=gen, device="cuda") * 0.3).float()
    gnorm = (torch.rand(V, generator=gen, device="cuda") + 0.5).to(torch.bfloat16)

    ssm0 = torch.randn(slots_n, HV, V, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    ou0 = (
        torch.randn(slots_n, 2, HIST, HV, V, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    )
    ok0 = torch.randn(slots_n, 2, HIST, H, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    og0 = torch.cumsum(
        (-torch.rand(slots_n, 2, HV, HIST, generator=gen, device="cuda") * 0.3).float(), dim=-1
    )
    pnat = torch.full((slots_n,), wrap_p, dtype=torch.int32, device="cuda")
    cbi = torch.randint(0, 2, (slots_n,), generator=gen, device="cuda", dtype=torch.int32)
    sidx = _make_slots(n, slots_n, pad_last=(n >= 3))
    ridx = torch.tensor([11, 22, 1, 18][:n], dtype=torch.int32, device="cuda")

    def build_kw(ssm, ou, ok, og):
        return dict(
            q=qv.reshape(n, T, H, K),
            k=kv.reshape(n, T, H, K),
            v=vv.reshape(n, T, HV, V),
            g=a.reshape(n, T, HV),
            beta=b.reshape(n, T, HV),
            ssm_states=ssm,
            state_indices=sidx,
            old_u=ou,
            old_k=ok,
            old_G=og,
            old_beta=None,
            cache_buf_idx=cbi,
            prev_num_accepted_tokens=pnat,
            history_size=HIST,
            scale=None,
            use_qk_l2norm_in_kernel=True,
            A_log=a_log,
            dt_bias=dt_bias,
            launch_with_pdl=True,
            packed_qkv=mq_out,
            replay_indices=ridx,
        )

    ssm_r, ou_r, ok_r, og_r = ssm0.clone(), ou0.clone(), ok0.clone(), og0.clone()
    plain = cr.cached_replay_update(**build_kw(ssm_r, ou_r, ok_r, og_r))
    z3 = z.reshape(n * T, HV, V)
    ref_y = rms_norm_gated_token_major(
        plain.reshape(-1, V), z3, weight=gnorm, eps=1e-6, gate_activation="sigmoid", pdl=True
    ).reshape(n, T, HV, V)

    ssm_f, ou_f, ok_f, og_f = ssm0.clone(), ou0.clone(), ok0.clone(), og0.clone()
    got_y = cr.cached_replay_norm_update(
        norm=(z3, gnorm, 1e-6), config=cfg, **build_kw(ssm_f, ou_f, ok_f, og_f)
    )
    torch.cuda.synchronize()

    for b_i in range(n):
        if int(sidx[b_i]) != PAD:
            assert torch.equal(got_y[b_i], ref_y[b_i]), f"norm output mismatch at row {b_i}"
    assert torch.equal(ssm_f, ssm_r), "ssm_states mismatch"
    assert torch.equal(ou_f, ou_r), "old_u mismatch"
    assert torch.equal(ok_f, ok_r), "old_k mismatch"
    assert torch.equal(og_f, og_r), "old_G mismatch"


@_GPU
@pytest.mark.parametrize("geom", _GEOMS)
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_chained_multistep_graph_parity_all_accept_lengths(geom, n):
    """8 consecutive CUDA-graph replayed verify steps of the full chain
    (conv_lean_v4 + cached_replay_norm_update + promote_x) vs stock
    (transpose + causal_conv1d_triton_update + transpose + cached_replay_update +
    rms_norm_gated_token_major + promote_conv_and_advance_replay_triton)
    covering every acceptance length in {1, 2, 3, 4}, history wraps, and dummy requests."""
    H, HV, c, stride = geom
    layers, slots_n = 2, 32
    precompile_conv_lean(c, T, HIST, stride, torch.device("cuda"))
    gen = torch.Generator(device="cuda").manual_seed(7000 + c + n)

    conv_p0 = (
        torch.randn(slots_n, layers, c, 3, generator=gen, device="cuda").to(torch.bfloat16) * 0.3
    )
    ssm_p0 = (
        torch.randn(slots_n, layers, HV, V, K, generator=gen, device="cuda").to(torch.bfloat16)
        * 0.1
    )
    ou0 = [
        torch.randn(slots_n, 2, HIST, HV, V, generator=gen, device="cuda").to(torch.bfloat16) * 0.1
        for _ in range(layers)
    ]
    ok0 = [
        torch.randn(slots_n, 2, HIST, H, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.1
        for _ in range(layers)
    ]
    og0 = [
        torch.cumsum(
            (-torch.rand(slots_n, 2, HV, HIST, generator=gen, device="cuda") * 0.2).float(), dim=-1
        )
        for _ in range(layers)
    ]

    conv_ws = [
        torch.randn(c, 4, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
        for _ in range(layers)
    ]
    a_logs = [
        (torch.randn(HV, generator=gen, device="cuda") * 0.3 - 1.0).float() for _ in range(layers)
    ]
    dt_biases = [
        (torch.randn(HV, generator=gen, device="cuda") * 0.3).float() for _ in range(layers)
    ]
    gnorms = [
        (torch.rand(V, generator=gen, device="cuda") + 0.5).to(torch.bfloat16)
        for _ in range(layers)
    ]

    slots = _make_slots(n, slots_n, pad_last=False)
    rows = torch.arange(n, dtype=torch.int32, device="cuda")
    ridx = torch.tensor([9, 3, 21, 14][:n], dtype=torch.int32, device="cuda")
    dummy = torch.zeros(n, dtype=torch.bool, device="cuda")
    if n >= 2:
        dummy[n - 1] = True

    meta0 = torch.zeros(slots_n, 2, dtype=torch.int32, device="cuda")
    meta0[:, 0] = 10  # guarantees wraps across 8 steps

    def make_state():
        return dict(
            conv=conv_p0.clone(),
            ssm=ssm_p0.clone(),
            ou=[t.clone() for t in ou0],
            ok=[t.clone() for t in ok0],
            og=[t.clone() for t in og0],
            meta=meta0.clone(),
            xsave=torch.zeros(layers, n, T, c, dtype=torch.bfloat16, device="cuda"),
            snaps=torch.zeros(layers, n, T, c, 3, dtype=torch.bfloat16, device="cuda"),
        )

    projs = [torch.empty(n * T, stride, dtype=torch.bfloat16, device="cuda") for _ in range(layers)]
    acc = torch.empty(n, dtype=torch.int32, device="cuda")

    st_a = make_state()
    st_b = make_state()

    def run_stock():
        outs = []
        for i in range(layers):
            mq = projs[i][:, :c]
            z = projs[i][:, c : c + HV * V]
            a = projs[i][:, c + HV * V : c + HV * V + HV]
            b = projs[i][:, c + HV * V + HV : c + HV * V + 2 * HV]
            x3 = torch.transpose(torch.reshape(mq, [n, T, c]), 1, 2)
            co = causal_conv1d_triton_update(
                x=x3,
                conv_state=st_a["conv"][:, i],
                weight=conv_ws[i],
                bias=None,
                activation="silu",
                conv_state_indices=slots,
                pad_slot_id=PAD,
                num_accepted_tokens=None,
                intermediate_conv_window=st_a["snaps"][i],
                intermediate_state_indices=rows,
                launch_dependent_kernels=True,
                launch_with_pdl_wait=False,
            )
            mq_o = torch.reshape(torch.transpose(co, 1, 2), [n * T, c])
            qv, kv, vv = torch.split(mq_o, [H * K, H * K, HV * V], 1)
            ro = cr.cached_replay_update(
                q=qv.reshape(n, T, H, K),
                k=kv.reshape(n, T, H, K),
                v=vv.reshape(n, T, HV, V),
                g=a.reshape(n, T, HV),
                beta=b.reshape(n, T, HV),
                ssm_states=st_a["ssm"][:, i],
                state_indices=slots,
                old_u=st_a["ou"][i],
                old_k=st_a["ok"][i],
                old_G=st_a["og"][i],
                old_beta=None,
                cache_buf_idx=st_a["meta"][:, 1],
                prev_num_accepted_tokens=st_a["meta"][:, 0],
                history_size=HIST,
                scale=None,
                use_qk_l2norm_in_kernel=True,
                A_log=a_logs[i],
                dt_bias=dt_biases[i],
                launch_with_pdl=True,
                packed_qkv=mq_o,
                replay_indices=ridx,
            )
            yo = rms_norm_gated_token_major(
                ro.reshape(-1, V),
                z.reshape(n * T, HV, V),
                weight=gnorms[i],
                eps=1e-6,
                gate_activation="sigmoid",
                pdl=True,
            ).reshape(n, T, HV, V)
            outs.append(yo)
        promote_conv_and_advance_replay_triton(
            st_a["conv"].permute(1, 0, 2, 3),
            st_a["snaps"],
            rows,
            acc,
            slots,
            num_accepted_tokens=acc,
            replay_pnat=st_a["meta"][:, 0],
            replay_cache_buf_idx=st_a["meta"][:, 1],
            dummy_request_mask=dummy,
            replay_step_width=T,
            replay_history_size=HIST,
            replay_indices=ridx,
            position_source_is_token_count=True,
        )
        return outs

    def run_cand():
        outs = []
        for i in range(layers):
            mq = projs[i][:, :c]
            z = projs[i][:, c : c + HV * V]
            a = projs[i][:, c + HV * V : c + HV * V + HV]
            b = projs[i][:, c + HV * V + HV : c + HV * V + 2 * HV]
            mq_o = conv_lean(
                mq,
                conv_ws[i],
                st_b["conv"][:, i],
                slots,
                rows,
                st_b["xsave"][i],
                T,
                pad_slot_id=PAD,
            )
            qv, kv, vv = torch.split(mq_o, [H * K, H * K, HV * V], 1)
            yo = cr.cached_replay_norm_update(
                norm=(z.reshape(n * T, HV, V), gnorms[i], 1e-6),
                q=qv.reshape(n, T, H, K),
                k=kv.reshape(n, T, H, K),
                v=vv.reshape(n, T, HV, V),
                g=a.reshape(n, T, HV),
                beta=b.reshape(n, T, HV),
                ssm_states=st_b["ssm"][:, i],
                state_indices=slots,
                old_u=st_b["ou"][i],
                old_k=st_b["ok"][i],
                old_G=st_b["og"][i],
                old_beta=None,
                cache_buf_idx=st_b["meta"][:, 1],
                prev_num_accepted_tokens=st_b["meta"][:, 0],
                history_size=HIST,
                scale=None,
                use_qk_l2norm_in_kernel=True,
                A_log=a_logs[i],
                dt_bias=dt_biases[i],
                launch_with_pdl=True,
                packed_qkv=mq_o,
                replay_indices=ridx,
            )
            outs.append(yo)
        promote_x(
            st_b["conv"].permute(1, 0, 2, 3),
            st_b["xsave"],
            rows,
            slots,
            acc,
            dummy,
            st_b["meta"][:, 0],
            st_b["meta"][:, 1],
            T,
            HIST,
            replay_slots=ridx,
            pad_slot_id=PAD,
        )
        return outs

    # Warmup / compile, then reset states before CUDA graph capture.
    for p_t in projs:
        p_t.copy_(torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16) * 0.4)
    acc.fill_(1)
    run_stock()
    run_cand()
    torch.cuda.synchronize()
    for st in (st_a, st_b):
        st["conv"].copy_(conv_p0)
        st["ssm"].copy_(ssm_p0)
        for i in range(layers):
            st["ou"][i].copy_(ou0[i])
            st["ok"][i].copy_(ok0[i])
            st["og"][i].copy_(og0[i])
        st["meta"].copy_(meta0)

    ga, gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(ga):
        oa = run_stock()
    with torch.cuda.graph(gb):
        ob = run_cand()

    for step in range(8):
        for p_t in projs:
            p_t.copy_(
                torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16) * 0.4
            )
        acc.copy_(
            torch.tensor(
                [((g_i + step) % T) + 1 for g_i in range(n)], dtype=torch.int32, device="cuda"
            )
        )
        ga.replay()
        gb.replay()
        torch.cuda.synchronize()
        for i in range(layers):
            assert torch.equal(ob[i], oa[i]), f"step {step} layer {i} output mismatch"
            assert torch.equal(st_b["ou"][i], st_a["ou"][i]), (
                f"step {step} layer {i} old_u mismatch"
            )
            assert torch.equal(st_b["ok"][i], st_a["ok"][i]), (
                f"step {step} layer {i} old_k mismatch"
            )
            assert torch.equal(st_b["og"][i], st_a["og"][i]), (
                f"step {step} layer {i} old_G mismatch"
            )
        assert torch.equal(st_b["conv"], st_a["conv"]), f"step {step} conv_state mismatch"
        assert torch.equal(st_b["ssm"], st_a["ssm"]), f"step {step} ssm_state mismatch"
        assert torch.equal(st_b["meta"], st_a["meta"]), f"step {step} meta mismatch"

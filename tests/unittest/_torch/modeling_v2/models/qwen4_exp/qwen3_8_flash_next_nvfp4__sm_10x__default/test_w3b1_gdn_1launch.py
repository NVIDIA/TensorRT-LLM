# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wave-3 Track W3-B1 unit tests: single-launch fused GDN conv1d + SiLU + xsave +
cached-replay + gated RMSNorm (`gdn_conv_replay_norm_fused`) vs Track T4 winner
(`conv_lean_v4` + `cached_replay_norm_update`) and stock chain across TEP8 (2k/6v)
and TEP4 (4k/12v), n=1..4, nonwrap + wrap, all acceptance lengths 1..4, pad slots,
dummy requests, separate replay slots, and multi-step CUDA graph replay.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen4_exp import archs
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.norm.rms_norm_gated_token_major import (
    rms_norm_gated_token_major,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm import (
    gdn_conv_replay_norm_fused as fused,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.causal_conv1d_triton_update import (
    causal_conv1d_triton_update,
)
from tensorrt_llm._torch.modeling_v2.models.qwen4_exp.ops.ssm.gdn_conv_lean import (
    conv_lean,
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
    reason="Wave-3 W3-B1 GPU tests require SM103 (GB300)",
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
def test_gdn_1launch_env_default_off(monkeypatch):
    assert fused.GDN_1LAUNCH_ENV == "TRTLLM_QWEN4_EXP_GDN_1LAUNCH"
    monkeypatch.delenv(fused.GDN_1LAUNCH_ENV, raising=False)
    assert fused.gdn_1launch_enabled() is False
    monkeypatch.setenv(fused.GDN_1LAUNCH_ENV, "0")
    assert fused.gdn_1launch_enabled() is False
    monkeypatch.setenv(fused.GDN_1LAUNCH_ENV, "1")
    assert fused.gdn_1launch_enabled() is True


@pytest.mark.cpu_only
def test_gdn_1launch_supported_geometries():
    for h, hv in ((2, 6), (4, 12), (8, 24), (16, 48)):
        for n in (1, 2, 3, 4):
            assert fused.gdn_1launch_supported(n, 4, h, hv) is True
            assert fused.gdn_1launch_supported(n, 2, h, hv) is True
    assert fused.gdn_1launch_supported(0, 4, 2, 6) is False
    assert fused.gdn_1launch_supported(5, 4, 2, 6, max_n=4) is False
    assert fused.gdn_1launch_supported(1, 3, 2, 6) is False
    assert fused.gdn_1launch_supported(1, 4, 3, 9) is False
    assert fused.gdn_1launch_supported(1, 4, 2, 6, history_size=8) is False


@pytest.mark.cpu_only
def test_default_config_is_whole_vhead_single_cluster():
    cfg = fused.default_config(1, 4, 2, True)
    assert cfg["tpc"] == 8 and cfg["warps"] == 8 and cfg["pf"] == 1
    assert cfg["spec_hist"] is True
    assert cfg["defer_non_qk"] is True
    assert cfg["v_in_step4"] is True
    assert cfg["prefetch_skh"] is True
    assert cfg["trigger_top"] is False


def _make_slots(n: int, slots_n: int, pad_last: bool = False) -> torch.Tensor:
    base = [slots_n - 1, 0, 17, 23][:n]
    assert len(set(base)) == n
    s = torch.tensor(base, dtype=torch.int32, device="cuda")
    if pad_last and n >= 2:
        s[n - 1] = PAD
    return s


@_GPU
@pytest.mark.parametrize("geom", _GEOMS)
@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("wrap_p", [0, 7, 12, 13, 14, 15, 16])
@pytest.mark.parametrize("pdl", [True, False])
def test_single_step_bitwise_vs_t4_nonwrap_and_wrap(geom, n, wrap_p, pdl):
    """Bitwise parity of single-launch `gdn_conv_replay_norm_fused` vs T4 (`conv_lean_v4` +
    `cached_replay_norm_update`) across fresh, non-wrap, boundary, and wrap histories, with
    PDL on/off and both separate and aliased replay slots."""
    H, HV, C, stride = geom
    slots_n = 32
    gen = torch.Generator(device="cuda").manual_seed(6100 + C + n * 23 + wrap_p * 5 + int(pdl))
    proj = torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16) * 0.4
    conv_p0 = torch.randn(slots_n, 2, C, 3, generator=gen, device="cuda").to(torch.bfloat16) * 0.3
    conv_w = torch.randn(C, 4, generator=gen, device="cuda").to(torch.bfloat16) * 0.25
    ssm0 = torch.randn(slots_n, HV, V, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    ou0 = (
        torch.randn(slots_n, 2, HIST, HV, V, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    )
    ok0 = torch.randn(slots_n, 2, HIST, H, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    og0 = torch.cumsum(
        (-torch.rand(slots_n, 2, HV, HIST, generator=gen, device="cuda") * 0.25).float(), dim=-1
    )
    a_log = (torch.randn(HV, generator=gen, device="cuda") * 0.3 - 1.0).float()
    dt_bias = (torch.randn(HV, generator=gen, device="cuda") * 0.3).float()
    gnorm = (torch.rand(V, generator=gen, device="cuda") + 0.5).to(torch.bfloat16)

    pnat = torch.full((slots_n,), wrap_p, dtype=torch.int32, device="cuda")
    cbi = torch.randint(0, 2, (slots_n,), generator=gen, device="cuda", dtype=torch.int32)
    sidx = _make_slots(n, slots_n, pad_last=False)
    xrows = torch.arange(n, dtype=torch.int32, device="cuda").flip(0)
    ridx = (
        torch.tensor([11, 22, 1, 18][:n], dtype=torch.int32, device="cuda")
        if (wrap_p % 2 == 0)
        else None
    )

    mq = proj[:, :C]
    z = proj[:, C : C + HV * V].reshape(n * T, HV, V)
    a = proj[:, C + HV * V : C + HV * V + HV].reshape(n, T, HV)
    b = proj[:, C + HV * V + HV : C + HV * V + 2 * HV].reshape(n, T, HV)

    conv_r, conv_f = conv_p0.clone(), conv_p0.clone()
    xs_r = torch.full((n, T, C), -2.0, dtype=torch.bfloat16, device="cuda")
    xs_f = torch.full((n, T, C), -2.0, dtype=torch.bfloat16, device="cuda")
    ssm_r, ou_r, ok_r, og_r = ssm0.clone(), ou0.clone(), ok0.clone(), og0.clone()
    ssm_f, ou_f, ok_f, og_f = ssm0.clone(), ou0.clone(), ok0.clone(), og0.clone()

    mq_o = conv_lean(
        mq, conv_w, conv_r[:, 1], sidx, xrows, xs_r, T, pad_slot_id=PAD, wait=pdl, release=pdl
    )
    qv, kv, vv = torch.split(mq_o, [H * K, H * K, HV * V], 1)
    ref_y = cr.cached_replay_norm_update(
        norm=(z, gnorm, 1e-6),
        q=qv.reshape(n, T, H, K),
        k=kv.reshape(n, T, H, K),
        v=vv.reshape(n, T, HV, V),
        g=a,
        beta=b,
        ssm_states=ssm_r,
        state_indices=sidx,
        old_u=ou_r,
        old_k=ok_r,
        old_G=og_r,
        old_beta=None,
        cache_buf_idx=cbi,
        prev_num_accepted_tokens=pnat,
        history_size=HIST,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        launch_with_pdl=pdl,
        packed_qkv=mq_o,
        replay_indices=ridx,
    )

    got_y = fused.gdn_conv_replay_norm_fused(
        x=mq,
        conv_weight=conv_w,
        conv_state=conv_f[:, 1],
        xrows=xrows,
        xsave=xs_f,
        z=z,
        norm_weight=gnorm,
        eps=1e-6,
        g=a,
        beta=b,
        ssm_states=ssm_f,
        state_indices=sidx,
        old_u=ou_f,
        old_k=ok_f,
        old_G=og_f,
        cache_buf_idx=cbi,
        prev_num_accepted_tokens=pnat,
        history_size=HIST,
        num_k_heads=H,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        launch_with_pdl=pdl,
        replay_indices=ridx,
        pad_slot_id=PAD,
        in_kernel_commit=True,
    )
    torch.cuda.synchronize()

    assert torch.equal(got_y, ref_y), "output y mismatch"
    assert torch.equal(xs_f, xs_r), "xsave mismatch"
    assert torch.equal(conv_f, conv_p0), "conv_state must remain untouched before promote_x"
    assert torch.equal(ssm_f, ssm_r), "ssm_states mismatch"
    assert torch.equal(ou_f, ou_r), "old_u mismatch"
    assert torch.equal(ok_f, ok_r), "old_k mismatch"
    assert torch.equal(og_f, og_r), "old_G mismatch"


@_GPU
@pytest.mark.parametrize("geom", _GEOMS)
@pytest.mark.parametrize("n", [2, 4])
def test_pad_slot_skipped_cleanly(geom, n):
    """Pad slot (-1) is skipped cleanly without modifying xsave, conv/ssm states, or history."""
    H, HV, C, stride = geom
    slots_n = 32
    gen = torch.Generator(device="cuda").manual_seed(6400 + C + n)
    proj = torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16) * 0.4
    conv_p0 = torch.randn(slots_n, 2, C, 3, generator=gen, device="cuda").to(torch.bfloat16) * 0.3
    conv_w = torch.randn(C, 4, generator=gen, device="cuda").to(torch.bfloat16) * 0.25
    ssm0 = torch.randn(slots_n, HV, V, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    ou0 = (
        torch.randn(slots_n, 2, HIST, HV, V, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    )
    ok0 = torch.randn(slots_n, 2, HIST, H, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    og0 = torch.cumsum(
        (-torch.rand(slots_n, 2, HV, HIST, generator=gen, device="cuda") * 0.2).float(), dim=-1
    )
    a_log = (torch.randn(HV, generator=gen, device="cuda") * 0.3 - 1.0).float()
    dt_bias = (torch.randn(HV, generator=gen, device="cuda") * 0.3).float()
    gnorm = (torch.rand(V, generator=gen, device="cuda") + 0.5).to(torch.bfloat16)

    pnat = torch.full((slots_n,), 14, dtype=torch.int32, device="cuda")
    cbi = torch.zeros(slots_n, dtype=torch.int32, device="cuda")
    sidx = _make_slots(n, slots_n, pad_last=True)
    xrows = torch.arange(n, dtype=torch.int32, device="cuda")
    ridx = torch.tensor([4, 11, 2, 19][:n], dtype=torch.int32, device="cuda")

    mq = proj[:, :C]
    z = proj[:, C : C + HV * V].reshape(n * T, HV, V)
    a = proj[:, C + HV * V : C + HV * V + HV].reshape(n, T, HV)
    b = proj[:, C + HV * V + HV : C + HV * V + 2 * HV].reshape(n, T, HV)

    xs_r = torch.full((n, T, C), 3.0, dtype=torch.bfloat16, device="cuda")
    xs_f = torch.full((n, T, C), 3.0, dtype=torch.bfloat16, device="cuda")
    ssm_r, ou_r, ok_r, og_r = ssm0.clone(), ou0.clone(), ok0.clone(), og0.clone()
    ssm_f, ou_f, ok_f, og_f = ssm0.clone(), ou0.clone(), ok0.clone(), og0.clone()

    mq_o = conv_lean(mq, conv_w, conv_p0[:, 0], sidx, xrows, xs_r, T, pad_slot_id=PAD)
    qv, kv, vv = torch.split(mq_o, [H * K, H * K, HV * V], 1)
    ref_y = cr.cached_replay_norm_update(
        norm=(z, gnorm, 1e-6),
        q=qv.reshape(n, T, H, K),
        k=kv.reshape(n, T, H, K),
        v=vv.reshape(n, T, HV, V),
        g=a,
        beta=b,
        ssm_states=ssm_r,
        state_indices=sidx,
        old_u=ou_r,
        old_k=ok_r,
        old_G=og_r,
        old_beta=None,
        cache_buf_idx=cbi,
        prev_num_accepted_tokens=pnat,
        history_size=HIST,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        launch_with_pdl=True,
        packed_qkv=mq_o,
        replay_indices=ridx,
    )

    got_y = fused.gdn_conv_replay_norm_fused(
        x=mq,
        conv_weight=conv_w,
        conv_state=conv_p0[:, 0],
        xrows=xrows,
        xsave=xs_f,
        z=z,
        norm_weight=gnorm,
        eps=1e-6,
        g=a,
        beta=b,
        ssm_states=ssm_f,
        state_indices=sidx,
        old_u=ou_f,
        old_k=ok_f,
        old_G=og_f,
        cache_buf_idx=cbi,
        prev_num_accepted_tokens=pnat,
        history_size=HIST,
        num_k_heads=H,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        launch_with_pdl=True,
        replay_indices=ridx,
        pad_slot_id=PAD,
        in_kernel_commit=True,
    )
    torch.cuda.synchronize()

    for b_i in range(n - 1):
        assert torch.equal(got_y[b_i], ref_y[b_i])
    assert torch.equal(xs_f, xs_r)
    assert torch.equal(xs_f[n - 1], torch.full((T, C), 3.0, dtype=torch.bfloat16, device="cuda"))
    assert torch.equal(ssm_f, ssm_r)
    assert torch.equal(ou_f, ou_r)
    assert torch.equal(ok_f, ok_r)
    assert torch.equal(og_f, og_r)


@_GPU
@pytest.mark.parametrize("geom", _GEOMS)
@pytest.mark.parametrize("n", [1, 2, 4])
def test_chained_multistep_graph_parity_all_accept_lengths_vs_t4_and_stock(geom, n):
    """8 consecutive CUDA-graph replayed verify steps of single-launch `gdn_conv_replay_norm_fused`
    + `promote_x` against BOTH T4 (`conv_lean_v4` + `cached_replay_norm_update` + `promote_x`) AND
    stock (`causal_conv1d_triton_update` + `cached_replay_update` + `rms_norm_gated_token_major` +
    `promote_conv_and_advance_replay_triton`) across ALL acceptance lengths {1, 2, 3, 4},
    nonwrap + wrap, dummy requests, flipped xrows, and separate replay slots."""
    H, HV, C, stride = geom
    layers, slots_n = 2, 32
    precompile_conv_lean(C, T, HIST, stride, torch.device("cuda"))
    fused.precompile(T, H, HV, max_requests=4, pdl=True, separate_replay_slots=True)
    gen = torch.Generator(device="cuda").manual_seed(7700 + C + n * 17)

    conv_p0 = (
        torch.randn(slots_n, layers, C, 3, generator=gen, device="cuda").to(torch.bfloat16) * 0.3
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
        torch.randn(C, 4, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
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
    rows = torch.arange(n, dtype=torch.int32, device="cuda").flip(0)
    ridx = torch.tensor([9, 3, 21, 14][:n], dtype=torch.int32, device="cuda")
    dummy = torch.zeros(n, dtype=torch.bool, device="cuda")
    if n >= 2:
        dummy[n - 1] = True
    meta0 = torch.zeros(slots_n, 2, dtype=torch.int32, device="cuda")
    meta0[:, 0] = 10  # guarantees nonwrap + wrap transitions across 8 steps

    def make_state():
        return dict(
            conv=conv_p0.clone(),
            ssm=ssm_p0.clone(),
            ou=[t.clone() for t in ou0],
            ok=[t.clone() for t in ok0],
            og=[t.clone() for t in og0],
            meta=meta0.clone(),
            xsave=torch.zeros(layers, n, T, C, dtype=torch.bfloat16, device="cuda"),
            snaps=torch.zeros(layers, n, T, C, 3, dtype=torch.bfloat16, device="cuda"),
        )

    st_stock, st_t4, st_1l = make_state(), make_state(), make_state()
    projs = [torch.empty(n * T, stride, dtype=torch.bfloat16, device="cuda") for _ in range(layers)]
    acc = torch.empty(n, dtype=torch.int32, device="cuda")

    def run_stock():
        outs = []
        for i in range(layers):
            mq = projs[i][:, :C]
            z = projs[i][:, C : C + HV * V]
            a = projs[i][:, C + HV * V : C + HV * V + HV]
            b = projs[i][:, C + HV * V + HV : C + HV * V + 2 * HV]
            x3 = torch.transpose(torch.reshape(mq, [n, T, C]), 1, 2)
            co = causal_conv1d_triton_update(
                x=x3,
                conv_state=st_stock["conv"][:, i],
                weight=conv_ws[i],
                bias=None,
                activation="silu",
                conv_state_indices=slots,
                pad_slot_id=PAD,
                num_accepted_tokens=None,
                intermediate_conv_window=st_stock["snaps"][i],
                intermediate_state_indices=rows,
                launch_dependent_kernels=True,
                launch_with_pdl_wait=False,
            )
            mq_o = torch.reshape(torch.transpose(co, 1, 2), [n * T, C])
            qv, kv, vv = torch.split(mq_o, [H * K, H * K, HV * V], 1)
            ro = cr.cached_replay_update(
                q=qv.reshape(n, T, H, K),
                k=kv.reshape(n, T, H, K),
                v=vv.reshape(n, T, HV, V),
                g=a.reshape(n, T, HV),
                beta=b.reshape(n, T, HV),
                ssm_states=st_stock["ssm"][:, i],
                state_indices=slots,
                old_u=st_stock["ou"][i],
                old_k=st_stock["ok"][i],
                old_G=st_stock["og"][i],
                old_beta=None,
                cache_buf_idx=st_stock["meta"][:, 1],
                prev_num_accepted_tokens=st_stock["meta"][:, 0],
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
            st_stock["conv"].permute(1, 0, 2, 3),
            st_stock["snaps"],
            rows,
            acc,
            slots,
            num_accepted_tokens=acc,
            replay_pnat=st_stock["meta"][:, 0],
            replay_cache_buf_idx=st_stock["meta"][:, 1],
            dummy_request_mask=dummy,
            replay_step_width=T,
            replay_history_size=HIST,
            replay_indices=ridx,
            position_source_is_token_count=True,
        )
        return outs

    def run_t4():
        outs = []
        for i in range(layers):
            mq = projs[i][:, :C]
            z = projs[i][:, C : C + HV * V]
            a = projs[i][:, C + HV * V : C + HV * V + HV]
            b = projs[i][:, C + HV * V + HV : C + HV * V + 2 * HV]
            mq_o = conv_lean(
                mq,
                conv_ws[i],
                st_t4["conv"][:, i],
                slots,
                rows,
                st_t4["xsave"][i],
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
                ssm_states=st_t4["ssm"][:, i],
                state_indices=slots,
                old_u=st_t4["ou"][i],
                old_k=st_t4["ok"][i],
                old_G=st_t4["og"][i],
                old_beta=None,
                cache_buf_idx=st_t4["meta"][:, 1],
                prev_num_accepted_tokens=st_t4["meta"][:, 0],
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
            st_t4["conv"].permute(1, 0, 2, 3),
            st_t4["xsave"],
            rows,
            slots,
            acc,
            dummy,
            st_t4["meta"][:, 0],
            st_t4["meta"][:, 1],
            T,
            HIST,
            replay_slots=ridx,
            pad_slot_id=PAD,
        )
        return outs

    def run_1l():
        outs = []
        for i in range(layers):
            mq = projs[i][:, :C]
            z = projs[i][:, C : C + HV * V]
            a = projs[i][:, C + HV * V : C + HV * V + HV]
            b = projs[i][:, C + HV * V + HV : C + HV * V + 2 * HV]
            yo = fused.gdn_conv_replay_norm_fused(
                x=mq,
                conv_weight=conv_ws[i],
                conv_state=st_1l["conv"][:, i],
                xrows=rows,
                xsave=st_1l["xsave"][i],
                z=z.reshape(n * T, HV, V),
                norm_weight=gnorms[i],
                eps=1e-6,
                g=a.reshape(n, T, HV),
                beta=b.reshape(n, T, HV),
                ssm_states=st_1l["ssm"][:, i],
                state_indices=slots,
                old_u=st_1l["ou"][i],
                old_k=st_1l["ok"][i],
                old_G=st_1l["og"][i],
                cache_buf_idx=st_1l["meta"][:, 1],
                prev_num_accepted_tokens=st_1l["meta"][:, 0],
                history_size=HIST,
                num_k_heads=H,
                scale=None,
                use_qk_l2norm_in_kernel=True,
                A_log=a_logs[i],
                dt_bias=dt_biases[i],
                launch_with_pdl=True,
                replay_indices=ridx,
                pad_slot_id=PAD,
                in_kernel_commit=True,
            )
            outs.append(yo)
        promote_x(
            st_1l["conv"].permute(1, 0, 2, 3),
            st_1l["xsave"],
            rows,
            slots,
            acc,
            dummy,
            st_1l["meta"][:, 0],
            st_1l["meta"][:, 1],
            T,
            HIST,
            replay_slots=ridx,
            pad_slot_id=PAD,
        )
        return outs

    for p_t in projs:
        p_t.copy_(torch.randn(n * T, stride, generator=gen, device="cuda").to(torch.bfloat16) * 0.4)
    acc.fill_(1)
    run_stock()
    run_t4()
    run_1l()
    torch.cuda.synchronize()
    for st in (st_stock, st_t4, st_1l):
        st["conv"].copy_(conv_p0)
        st["ssm"].copy_(ssm_p0)
        for i in range(layers):
            st["ou"][i].copy_(ou0[i])
            st["ok"][i].copy_(ok0[i])
            st["og"][i].copy_(og0[i])
        st["meta"].copy_(meta0)
        st["xsave"].zero_()

    gs, gt4, g1l = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(gs):
        os_out = run_stock()
    with torch.cuda.graph(gt4):
        ot4_out = run_t4()
    with torch.cuda.graph(g1l):
        o1l_out = run_1l()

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
        gs.replay()
        gt4.replay()
        g1l.replay()
        torch.cuda.synchronize()
        for i in range(layers):
            assert torch.equal(o1l_out[i], ot4_out[i]), f"step {step} L{i}: 1L vs T4 y mismatch"
            assert torch.equal(o1l_out[i], os_out[i]), f"step {step} L{i}: 1L vs stock y mismatch"
            assert torch.equal(st_1l["ou"][i], st_t4["ou"][i]), f"step {step} L{i}: old_u mismatch"
            assert torch.equal(st_1l["ok"][i], st_t4["ok"][i]), f"step {step} L{i}: old_k mismatch"
            assert torch.equal(st_1l["og"][i], st_t4["og"][i]), f"step {step} L{i}: old_G mismatch"
        assert torch.equal(st_1l["xsave"], st_t4["xsave"]), f"step {step}: xsave mismatch"
        assert torch.equal(st_1l["conv"], st_t4["conv"]), f"step {step}: conv_state vs T4 mismatch"
        assert torch.equal(st_1l["conv"], st_stock["conv"]), (
            f"step {step}: conv_state vs stock mismatch"
        )
        assert torch.equal(st_1l["ssm"], st_t4["ssm"]), f"step {step}: ssm_state vs T4 mismatch"
        assert torch.equal(st_1l["ssm"], st_stock["ssm"]), (
            f"step {step}: ssm_state vs stock mismatch"
        )
        assert torch.equal(st_1l["meta"], st_t4["meta"]), f"step {step}: meta vs T4 mismatch"
        assert torch.equal(st_1l["meta"], st_stock["meta"]), f"step {step}: meta vs stock mismatch"


@_GPU
@pytest.mark.parametrize("t_len", [2, 4])
@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(None, id="default"),
        pytest.param(dict(spec_hist=False), id="nosh"),
        pytest.param(dict(tpc=4, warps=4, pf=1), id="tpc4_cl2"),
        pytest.param(dict(tpc=2, warps=2, pf=1), id="tpc2_cl4"),
    ],
)
def test_t2_mtp1_and_alternate_configs_bitwise(t_len, cfg):
    """Bitwise parity at T=2 (MTP1) and alternate CTA/cluster mappings."""
    H, HV, C, stride = 2, 6, 1280, 2064
    n, slots_n = 2, 32
    gen = torch.Generator(device="cuda").manual_seed(8100 + t_len * 37)
    proj = torch.randn(n * t_len, stride, generator=gen, device="cuda").to(torch.bfloat16) * 0.4
    conv_p0 = torch.randn(slots_n, C, 3, generator=gen, device="cuda").to(torch.bfloat16) * 0.3
    conv_w = torch.randn(C, 4, generator=gen, device="cuda").to(torch.bfloat16) * 0.25
    ssm0 = torch.randn(slots_n, HV, V, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    ou0 = (
        torch.randn(slots_n, 2, HIST, HV, V, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    )
    ok0 = torch.randn(slots_n, 2, HIST, H, K, generator=gen, device="cuda").to(torch.bfloat16) * 0.2
    og0 = torch.cumsum(
        (-torch.rand(slots_n, 2, HV, HIST, generator=gen, device="cuda") * 0.2).float(), dim=-1
    )
    a_log = (torch.randn(HV, generator=gen, device="cuda") * 0.3 - 1.0).float()
    dt_bias = (torch.randn(HV, generator=gen, device="cuda") * 0.3).float()
    gnorm = (torch.rand(V, generator=gen, device="cuda") + 0.5).to(torch.bfloat16)
    pnat = torch.full(
        (slots_n,), 15, dtype=torch.int32, device="cuda"
    )  # wraps for both T=2 and T=4
    cbi = torch.ones(slots_n, dtype=torch.int32, device="cuda")
    sidx = _make_slots(n, slots_n)
    xrows = torch.arange(n, dtype=torch.int32, device="cuda")

    mq = proj[:, :C]
    z = proj[:, C : C + HV * V].reshape(n * t_len, HV, V)
    a = proj[:, C + HV * V : C + HV * V + HV].reshape(n, t_len, HV)
    b = proj[:, C + HV * V + HV : C + HV * V + 2 * HV].reshape(n, t_len, HV)

    xs_r = torch.zeros(n, t_len, C, dtype=torch.bfloat16, device="cuda")
    xs_f = torch.zeros(n, t_len, C, dtype=torch.bfloat16, device="cuda")
    ssm_r, ou_r, ok_r, og_r = ssm0.clone(), ou0.clone(), ok0.clone(), og0.clone()
    ssm_f, ou_f, ok_f, og_f = ssm0.clone(), ou0.clone(), ok0.clone(), og0.clone()

    mq_o = conv_lean(mq, conv_w, conv_p0, sidx, xrows, xs_r, t_len, pad_slot_id=PAD)
    qv, kv, vv = torch.split(mq_o, [H * K, H * K, HV * V], 1)
    ref_y = cr.cached_replay_norm_update(
        norm=(z, gnorm, 1e-6),
        q=qv.reshape(n, t_len, H, K),
        k=kv.reshape(n, t_len, H, K),
        v=vv.reshape(n, t_len, HV, V),
        g=a,
        beta=b,
        ssm_states=ssm_r,
        state_indices=sidx,
        old_u=ou_r,
        old_k=ok_r,
        old_G=og_r,
        old_beta=None,
        cache_buf_idx=cbi,
        prev_num_accepted_tokens=pnat,
        history_size=HIST,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        launch_with_pdl=True,
        packed_qkv=mq_o,
    )
    got_y = fused.gdn_conv_replay_norm_fused(
        x=mq,
        conv_weight=conv_w,
        conv_state=conv_p0,
        xrows=xrows,
        xsave=xs_f,
        z=z,
        norm_weight=gnorm,
        eps=1e-6,
        g=a,
        beta=b,
        ssm_states=ssm_f,
        state_indices=sidx,
        old_u=ou_f,
        old_k=ok_f,
        old_G=og_f,
        cache_buf_idx=cbi,
        prev_num_accepted_tokens=pnat,
        history_size=HIST,
        num_k_heads=H,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        A_log=a_log,
        dt_bias=dt_bias,
        launch_with_pdl=True,
        pad_slot_id=PAD,
        in_kernel_commit=True,
        config=cfg,
    )
    torch.cuda.synchronize()
    assert torch.equal(got_y, ref_y)
    assert torch.equal(xs_f, xs_r)
    assert torch.equal(ssm_f, ssm_r)
    assert torch.equal(ou_f, ou_r)
    assert torch.equal(ok_f, ok_r)
    assert torch.equal(og_f, og_r)


@_GPU
@pytest.mark.no_xdist
def test_single_launch_kernel_count_eliminates_36_launches():
    """36-layer GDN verify step + promote_x drops from 73 kernels (T4) to 37 kernels (-36 launches)."""
    H, HV, C, stride, NL, n, slots_n = 2, 6, 1280, 2064, 36, 1, 64
    dev = torch.device("cuda")
    precompile_conv_lean(C, T, HIST, stride, dev)
    cr.precompile(
        T, H, HV, 2, pdl=True, partition_from=16, separate_replay_slots=True, norm_counts=(1, 2)
    )
    fused.precompile(T, H, HV, max_requests=2, pdl=True, separate_replay_slots=True)

    projs = [torch.randn(n * T, stride, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
    conv_p = torch.randn(slots_n, NL, C, 3, dtype=torch.bfloat16, device=dev)
    ssm_p = torch.randn(slots_n, NL, HV, V, K, dtype=torch.bfloat16, device=dev)
    conv_ws = [torch.randn(C, 4, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
    a_logs = [torch.randn(HV, dtype=torch.float32, device=dev) for _ in range(NL)]
    dt_biases = [torch.randn(HV, dtype=torch.float32, device=dev) for _ in range(NL)]
    gnorms = [torch.ones(V, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
    ou = [torch.zeros(slots_n, 2, HIST, HV, V, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
    ok = [torch.zeros(slots_n, 2, HIST, H, K, dtype=torch.bfloat16, device=dev) for _ in range(NL)]
    og = [torch.zeros(slots_n, 2, HV, HIST, dtype=torch.float32, device=dev) for _ in range(NL)]
    xsave = torch.zeros(NL, n, T, C, dtype=torch.bfloat16, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    rows = torch.tensor([0], dtype=torch.int32, device=dev)
    ridx = torch.tensor([0], dtype=torch.int32, device=dev)
    acc = torch.tensor([3], dtype=torch.int32, device=dev)
    dummy = torch.zeros(n, dtype=torch.bool, device=dev)
    pnat = torch.full((slots_n,), 8, dtype=torch.int32, device=dev)
    cbi = torch.zeros(slots_n, dtype=torch.int32, device=dev)

    def run_t4():
        for i in range(NL):
            mq = projs[i][:, :C]
            z = projs[i][:, C : C + HV * V]
            a = projs[i][:, C + HV * V : C + HV * V + HV]
            b = projs[i][:, C + HV * V + HV : C + HV * V + 2 * HV]
            mq_o = conv_lean(
                mq, conv_ws[i], conv_p[:, i], slots, rows, xsave[i], T, pad_slot_id=PAD
            )
            qv, kv, vv = torch.split(mq_o, [H * K, H * K, HV * V], 1)
            cr.cached_replay_norm_update(
                norm=(z.reshape(n * T, HV, V), gnorms[i], 1e-6),
                q=qv.reshape(n, T, H, K),
                k=kv.reshape(n, T, H, K),
                v=vv.reshape(n, T, HV, V),
                g=a.reshape(n, T, HV),
                beta=b.reshape(n, T, HV),
                ssm_states=ssm_p[:, i],
                state_indices=slots,
                old_u=ou[i],
                old_k=ok[i],
                old_G=og[i],
                old_beta=None,
                cache_buf_idx=cbi,
                prev_num_accepted_tokens=pnat,
                history_size=HIST,
                scale=None,
                use_qk_l2norm_in_kernel=True,
                A_log=a_logs[i],
                dt_bias=dt_biases[i],
                launch_with_pdl=True,
                packed_qkv=mq_o,
                replay_indices=ridx,
            )
        promote_x(
            conv_p.permute(1, 0, 2, 3),
            xsave,
            rows,
            slots,
            acc,
            dummy,
            pnat,
            cbi,
            T,
            HIST,
            replay_slots=ridx,
            pad_slot_id=PAD,
        )

    def run_1l():
        for i in range(NL):
            mq = projs[i][:, :C]
            z = projs[i][:, C : C + HV * V]
            a = projs[i][:, C + HV * V : C + HV * V + HV]
            b = projs[i][:, C + HV * V + HV : C + HV * V + 2 * HV]
            fused.gdn_conv_replay_norm_fused(
                x=mq,
                conv_weight=conv_ws[i],
                conv_state=conv_p[:, i],
                xrows=rows,
                xsave=xsave[i],
                z=z.reshape(n * T, HV, V),
                norm_weight=gnorms[i],
                eps=1e-6,
                g=a.reshape(n, T, HV),
                beta=b.reshape(n, T, HV),
                ssm_states=ssm_p[:, i],
                state_indices=slots,
                old_u=ou[i],
                old_k=ok[i],
                old_G=og[i],
                cache_buf_idx=cbi,
                prev_num_accepted_tokens=pnat,
                history_size=HIST,
                num_k_heads=H,
                scale=None,
                use_qk_l2norm_in_kernel=True,
                A_log=a_logs[i],
                dt_bias=dt_biases[i],
                launch_with_pdl=True,
                replay_indices=ridx,
                pad_slot_id=PAD,
                in_kernel_commit=True,
            )
        promote_x(
            conv_p.permute(1, 0, 2, 3),
            xsave,
            rows,
            slots,
            acc,
            dummy,
            pnat,
            cbi,
            T,
            HIST,
            replay_slots=ridx,
            pad_slot_id=PAD,
        )

    run_t4()
    run_1l()
    torch.cuda.synchronize()

    def count_cuda_kernels(fn):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return len([e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA])

    k_t4 = count_cuda_kernels(run_t4)
    k_1l = count_cuda_kernels(run_1l)
    assert k_t4 == 73, f"expected 73 kernels for T4, got {k_t4}"
    assert k_1l == 37, f"expected 37 kernels for 1-launch fused, got {k_1l}"

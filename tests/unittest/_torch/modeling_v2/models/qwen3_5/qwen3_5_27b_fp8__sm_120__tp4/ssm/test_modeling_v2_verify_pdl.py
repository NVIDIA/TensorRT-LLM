# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PDL on the GDN cached replay of the verify step: the call site asks for it, and the launch changes no result."""

import types
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4 import modeling
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.cached_replay import (  # noqa: E501
    cached_replay,
)
from tensorrt_llm._torch.modeling_v2.models.qwen3_5.qwen3_5_27b_fp8__sm_120__tp4.ops.ssm.causal_conv1d_verify import (  # noqa: E501
    causal_conv1d_verify,
)
from tensorrt_llm._utils import get_sm_version

H, HV, K, V = 4, 12, 128, 128
KEY, VALUE = H * K, HV * V
CONV = 2 * KEY + VALUE


@pytest.mark.cpu_only
@pytest.mark.parametrize("pdl", [True, False], ids=["pdl_on", "pdl_off"])
def test_verify_launches_the_replay_with_pdl(monkeypatch, pdl):
    """`_gdn_verify` runs the conv with the trigger and the wait and the replay with PDL when the
    engine's `TRTLLM_ENABLE_PDL` is on (Modeling V1 does), and with none of the three when it is off."""
    n, t = 2, 4
    seen, conv_seen = {}, {}

    def fake_replay(*args, **kwargs):
        seen.update(kwargs)
        return "out"

    monkeypatch.setattr(modeling, "cached_replay", fake_replay)
    monkeypatch.setattr(
        modeling, "causal_conv1d_verify", lambda x, *a, **k: conv_seen.update(k) or x.clone()
    )
    layer_cache = SimpleNamespace(
        intermediate_conv_window=None,
        old_x=None,
        old_B=None,
        old_dt=None,
        cache_buf_idx=None,
        prev_num_accepted_tokens=None,
    )
    stub = SimpleNamespace(
        conv_dim=CONV,
        num_v_heads=HV,
        num_k_heads=H,
        key_dim=KEY,
        value_dim=VALUE,
        head_k_dim=K,
        head_v_dim=V,
        _layer_caches={0: layer_cache},
        _arange=torch.arange(8, dtype=torch.int32),
        _pdl=pdl,
    )
    stub._split_qkv = types.MethodType(modeling.Qwen3527BTp4ModelingV2._split_qkv, stub)
    step = SimpleNamespace(
        num_gen_seqs=n,
        gen_rows_per_seq=t,
        si_d=None,
        replay_meta=SimpleNamespace(replay_history_size=16),
        replay_idx=None,
    )
    rows = n * t
    out = torch.zeros(rows, HV, V)
    result = modeling.Qwen3527BTp4ModelingV2._gdn_verify(
        stub,
        0,
        torch.zeros(rows, CONV),
        torch.zeros(rows, HV),
        torch.zeros(rows, HV),
        None,
        None,
        None,
        None,
        None,
        step,
        out,
    )
    assert result == "out"
    output = seen["output"]
    assert output.shape == (n, t, HV, V) and output.data_ptr() == out.data_ptr()  # a view, no copy
    assert conv_seen == {"launch_dependent_kernels": pdl, "launch_with_pdl_wait": pdl}
    assert seen["launch_with_pdl"] is pdl
    assert seen["replay_value_tile"] == 32


# ------------------------------------------------------------------ GPU ---

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 120, reason="needs an sm_120 GPU"
)
DEV, SLOTS, HIST = "cuda", 8, 16


def _replay_inputs(n, t, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)

    def rnd(*shape, dtype=torch.bfloat16, scale=1.0):
        return (torch.randn(*shape, generator=g, device=DEV) * scale).to(dtype)

    return dict(
        q=rnd(n, t, H, K),
        k=rnd(n, t, H, K),
        v=rnd(n, t, HV, V),
        g=-rnd(n, t, HV, dtype=torch.float32, scale=0.1).abs(),
        beta=torch.rand(n, t, HV, generator=g, device=DEV).to(torch.bfloat16),
        ssm_states=rnd(SLOTS, HV, V, K, dtype=torch.float32, scale=0.1),
        state_indices=torch.arange(n, dtype=torch.int32, device=DEV),
        old_u=rnd(SLOTS, 2, HIST, HV, V, scale=0.1),
        old_k=rnd(SLOTS, 2, HIST, H, K, scale=0.1),
        old_G=-rnd(SLOTS, 2, HV, HIST, dtype=torch.float32, scale=0.05).abs().cumsum(-1),
        cache_buf_idx=torch.randint(0, 2, (SLOTS,), generator=g, device=DEV, dtype=torch.int32),
        # Half of the slots fill the history and commit the checkpoint; the others only append.
        prev_num_accepted_tokens=torch.where(
            torch.arange(SLOTS, device=DEV) % 2 == 0,
            torch.full((SLOTS,), HIST, device=DEV),
            torch.full((SLOTS,), 5, device=DEV),
        ).to(torch.int32),
        history_size=HIST,
    )


def _clone(args):
    return {k: (x.clone() if isinstance(x, torch.Tensor) else x) for k, x in args.items()}


@gpu
@pytest.mark.parametrize("n,t", [(1, 4), (4, 4), (5, 4), (8, 4), (2, 2)])
def test_pdl_replay_is_bitwise_equal_to_the_plain_launch(n, t):
    args = _replay_inputs(n, t, seed=10 * n + t)
    runs = []
    for pdl in (False, True):
        a = _clone(args)
        out = cached_replay(
            **a, replay_value_tile=32, use_qk_l2norm_in_kernel=True, launch_with_pdl=pdl
        )
        runs.append((out, a["ssm_states"], a["old_u"], a["old_k"], a["old_G"]))
    for name, plain, pdl in zip(("output", "ssm_states", "old_u", "old_k", "old_G"), *runs):
        assert torch.equal(plain, pdl), f"{name} differs with PDL"


@gpu
@pytest.mark.parametrize(
    "trigger,wait",
    [(False, False), (True, False), (True, True)],
    ids=["conv-plain", "conv-triggers", "conv-triggers-and-waits"],
)
@pytest.mark.parametrize("n", [1, 4, 8])
def test_pdl_verify_chain_is_bitwise_equal(n, trigger, wait):
    """The whole verify chain of one layer: a GEMM (the in-projection) -> the conv verify -> the replay.

    The conv is a PDL dependent of the GEMM and reads x after its wait. The replay is a PDL dependent of the
    conv and reads the conv output after its wait. With the flags on, every output (replay output, committed
    state, history, conv state, saved windows) must equal the plain chain bitwise. Many repeats make a read
    before a wait likely to show.
    """
    t = 4
    g = torch.Generator(device=DEV).manual_seed(n)
    weight = torch.randn(CONV, 4, generator=g, device=DEV).to(torch.bfloat16)
    inp = torch.randn(n * t, 256, generator=g, device=DEV).to(torch.bfloat16)
    proj = (torch.randn(CONV, 256, generator=g, device=DEV) * 0.1).to(torch.bfloat16)
    conv0 = torch.randn(SLOTS, CONV, 3, generator=g, device=DEV).to(torch.bfloat16)
    base = _replay_inputs(n, t, seed=n)
    for k in ("q", "k", "v"):
        del base[k]
    ab = torch.randn(n, t, HV, generator=g, device=DEV).to(torch.bfloat16)

    def chain(trigger, wait, pdl):
        conv = conv0.clone()
        window = torch.zeros(SLOTS, t, CONV, 3, device=DEV, dtype=torch.bfloat16)
        slots = torch.arange(n, dtype=torch.int32, device=DEV)
        a = _clone(base)
        raw = torch.nn.functional.linear(inp, proj)  # the producer of the conv input
        x = raw.reshape(n, t, CONV).transpose(1, 2)
        y = causal_conv1d_verify(
            x,
            conv,
            weight,
            slots,
            window,
            slots,
            launch_dependent_kernels=trigger,
            launch_with_pdl_wait=wait,
        )
        packed = y.transpose(1, 2).reshape(n * t, CONV)
        q, k, v = torch.split(packed, [KEY, KEY, VALUE], 1)
        out = cached_replay(
            q.reshape(n, t, H, K),
            k.reshape(n, t, H, K),
            v.reshape(n, t, HV, V),
            ab,
            ab,
            a["ssm_states"],
            a["state_indices"],
            a["old_u"],
            a["old_k"],
            a["old_G"],
            a["cache_buf_idx"],
            a["prev_num_accepted_tokens"],
            HIST,
            replay_value_tile=32,
            A_log=torch.zeros(HV, device=DEV),
            dt_bias=torch.zeros(HV, device=DEV),
            use_qk_l2norm_in_kernel=True,
            packed_qkv=packed,
            launch_with_pdl=pdl,
        )
        return out, a["ssm_states"], a["old_u"], a["old_k"], a["old_G"], conv, window

    names = ("output", "ssm_states", "old_u", "old_k", "old_G", "conv_state", "windows")
    want = chain(False, False, False)
    for _ in range(20):
        got = chain(trigger, wait, True)
        for name, w, o in zip(names, want, got):
            assert torch.equal(w, o), f"{name} differs with PDL"

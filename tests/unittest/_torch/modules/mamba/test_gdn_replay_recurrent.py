# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression tests for GDN normalization and MTP replay verification.

Checks recurrent Q/K normalization against the prefill epsilon convention.
Simulates several target-verify iterations with randomized acceptance and
checks cached replay plus PNAT/double-buffer bookkeeping mirroring
update_mamba_states against:
  1. the legacy path (fused_recurrent_gated_delta_rule_update with
     intermediate_states_buffer + accepted-state copy), and
  2. a sequential fp32 reference.
Checks that history addressed by replay slots other than the state slots, in
non-contiguous buffers with strided bookkeeping, replays and commits bit for
bit like history indexed by the state slots.
"""

import math
from types import SimpleNamespace
from typing import Literal, NamedTuple

import pytest
import torch

from tensorrt_llm._torch.modules.fla.cached_replay import (
    fused_recurrent_gated_delta_rule_cached_replay_update,
)
from tensorrt_llm._torch.modules.fla.fused_recurrent import fused_recurrent_gated_delta_rule_update


def _seq_ref_step(S, q, k, v, g, beta, scale):
    """Sequential fp32 reference over T steps for one request.

    S: [HV, V, K] fp32 (modified out-of-place). Returns (o [T, HV, V],
    per-step states list).
    """
    T = q.shape[0]
    HV = S.shape[0]
    H = k.shape[1]
    outs, states = [], []
    S = S.clone()
    for t in range(T):
        o_t = torch.empty(*S.shape[:1], S.shape[1], dtype=torch.float32, device=S.device)
        for hv in range(HV):
            h = hv // (HV // H)
            qt = q[t, h].float()
            kt = k[t, h].float()
            vt = v[t, hv].float()
            qt = qt / (qt.square().sum() + 1e-6).sqrt() * scale
            kt = kt / (kt.square().sum() + 1e-6).sqrt()
            St = S[hv] * torch.exp(g[t, hv].float())
            vt = (vt - (St * kt[None, :]).sum(-1)) * beta[t, hv].float()
            St = St + kt[None, :] * vt[:, None]
            o_t[hv] = (St * qt[None, :]).sum(-1)
            S[hv] = St
        outs.append(o_t)
        states.append(S.clone())
    return torch.stack(outs), states


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kernel", ["fused_gating", "recurrent", "cached_replay"])
@pytest.mark.parametrize("amplitude", [0.0, 1e-4, 0.1])
@pytest.mark.parametrize("nonzero_state", [False, True])
@torch.inference_mode()
def test_gdn_recurrent_matches_l2_reference(
    kernel: Literal["fused_gating", "recurrent", "cached_replay"],
    amplitude: float,
    nonzero_state: bool,
) -> None:
    from tensorrt_llm._torch.modules.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    torch.manual_seed(2026)
    batch, heads, value_heads, dim, slots = 2, 2, 4, 64, 4
    scale = dim**-0.5
    q = (torch.randn(batch, 1, heads, dim, device="cuda") * amplitude).bfloat16()
    k = (torch.randn_like(q.float()) * amplitude).bfloat16()
    v = torch.randn(batch, 1, value_heads, dim, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(slots, value_heads, dim, dim, device="cuda") * 0.01
    if not nonzero_state:
        state.zero_()
    original = state.clone()
    indices = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    a = torch.zeros(batch, 1, value_heads, device="cuda")
    b = torch.zeros_like(a)
    g = torch.full_like(a, -torch.log(torch.tensor(2.0)).item())
    beta = torch.full_like(a, 0.5)

    # Independent FP64 recurrence: epsilon is added to the squared norm,
    # matching l2norm_fwd and fused_gdn_post_conv on the prefill path.
    qr, kr = q.double(), k.double()
    qr = qr / (qr.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    kr = kr / (kr.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    qr = qr[:, 0].repeat_interleave(value_heads // heads, dim=1) * scale
    kr = kr[:, 0].repeat_interleave(value_heads // heads, dim=1)
    sr = original[indices.long()].double() * 0.5
    residual = (v[:, 0].double() - (sr * kr[:, :, None, :]).sum(-1)) * 0.5
    sr += residual[:, :, :, None] * kr[:, :, None, :]
    expected = (sr * qr[:, :, None, :]).sum(-1).unsqueeze(1)

    if kernel == "fused_gating":
        actual = fused_sigmoid_gating_delta_rule_update(
            A_log=torch.zeros(value_heads, device="cuda"),
            a=a,
            dt_bias=torch.zeros(value_heads, device="cuda"),
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            b=b,
            initial_state_source=state,
            initial_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
    elif kernel == "recurrent":
        actual = fused_recurrent_gated_delta_rule_update(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state_source=state,
            initial_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
    else:
        history = 16
        actual = fused_recurrent_gated_delta_rule_cached_replay_update(
            q,
            k,
            v,
            g,
            beta,
            state,
            indices,
            torch.zeros(slots, 2, history, value_heads, dim, device="cuda", dtype=v.dtype),
            torch.zeros(slots, 2, history, heads, dim, device="cuda", dtype=k.dtype),
            torch.zeros(slots, 2, value_heads, history, device="cuda"),
            torch.zeros(slots, 2, value_heads, history, device="cuda"),
            torch.zeros(slots, device="cuda", dtype=torch.int32),
            torch.zeros(slots, device="cuda", dtype=torch.int32),
            history_size=history,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
        )

    # BF16 outputs require room for final rounding. Cached replay additionally
    # rounds normalized Q/K to BF16 before the dot products.
    rtol = 0.015 if kernel == "cached_replay" else 0.005
    torch.testing.assert_close(actual.double(), expected, rtol=rtol, atol=3e-5)
    if kernel != "cached_replay":
        torch.testing.assert_close(state[indices.long()].double(), sr, rtol=3e-5, atol=2e-7)
        torch.testing.assert_close(state[[1, 3]], original[[1, 3]], rtol=0, atol=0)


@pytest.mark.parametrize("fused_gating", [False, True], ids=["pre_gated", "fused_gating"])
@pytest.mark.parametrize(
    "pool_dtype", [torch.bfloat16, torch.float32], ids=["bf16_pool", "fp32_pool"]
)
@pytest.mark.parametrize(
    "T,HIST,iters",
    [(2, 14, 16), (4, 12, 10), (5, 11, 12), (4, 16, 10)],
    ids=["T2_H14", "T4_H12", "T5_H11", "T4_H16"],
)
@pytest.mark.parametrize(
    "H,HV,K,V",
    [(4, 8, 128, 128), (2, 4, 64, 64), (4, 16, 128, 128)],
    ids=["qwen3_like", "small", "qwen3_5_like"],
)
def test_gdn_replay_vs_legacy_and_ref(H, HV, K, V, T, HIST, iters, pool_dtype, fused_gating):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(1234)
    device = "cuda"
    dtype = torch.bfloat16
    N = 4
    scale = K**-0.5
    slots = N + 2  # exercise non-trivial slot indices

    # Fused-gating mode: the replay kernel receives RAW a/b plus
    # A_log/dt_bias and applies g = -exp(A_log)*softplus(a + dt_bias),
    # beta = sigmoid(b) in-kernel; legacy + reference use the same gating
    # computed on the host.
    A_log_t = (torch.randn(HV, device=device, dtype=torch.float32) * 0.5) if fused_gating else None
    dt_bias_t = (
        (torch.randn(HV, device=device, dtype=torch.float32) * 0.5) if fused_gating else None
    )

    pool_init = torch.randn(slots, HV, V, K, device=device, dtype=torch.float32) * 0.5
    # Exercise a pool-backed (non-contiguous, padded slot stride) layout:
    # the kernel must commit through the real strides — a contiguous copy
    # would silently discard checkpoint commits (Qwen3.5 looping root
    # cause). Odd T uses the strided layout, even T stays dense.
    strided_pool = T % 2 == 1
    # .clone() everywhere: for fp32 pools .to(pool_dtype)/.float() are no-ops
    # returning the same tensor, which would alias pool/reference storage.
    if strided_pool:
        _pad = 1024
        _backing = torch.zeros(slots, HV * V * K + _pad, device=device, dtype=pool_dtype)
        pool_replay = _backing[:, : HV * V * K].view(slots, HV, V, K)
        pool_replay.copy_(pool_init.to(pool_dtype))
        assert not pool_replay.is_contiguous()
    else:
        pool_replay = pool_init.to(pool_dtype).clone()
    pool_legacy = pool_init.to(pool_dtype).clone()
    ref_S = pool_init.to(pool_dtype).float().clone()  # follow quantized init

    # Replay buffers + bookkeeping (per-layer slice shapes)
    old_v = torch.zeros(slots, 2, HIST, HV, V, device=device, dtype=dtype)
    old_k = torch.zeros(slots, 2, HIST, H, K, device=device, dtype=dtype)
    old_g = torch.zeros(slots, 2, HV, HIST, device=device, dtype=torch.float32)
    old_beta = torch.zeros(slots, 2, HV, HIST, device=device, dtype=torch.float32)
    buf_idx = torch.zeros(slots, dtype=torch.int32, device=device)
    pnat = torch.zeros(slots, dtype=torch.int32, device=device)
    # Non-identity slot mapping
    state_indices = torch.arange(1, N + 1, dtype=torch.int32, device=device)

    # Legacy intermediate buffer, indexed by [0..N)
    intermediate_ssm = torch.zeros(N, T, HV, V, K, device=device, dtype=pool_dtype)
    arange_n = torch.arange(N, dtype=torch.int32, device=device)

    n_checkpoints = 0
    prev_ref_S = ref_S.clone()
    for it in range(iters):
        q = torch.randn(N, T, H, K, device=device, dtype=dtype)
        k = torch.randn(N, T, H, K, device=device, dtype=dtype)
        v = torch.randn(N, T, HV, V, device=device, dtype=dtype) * 0.5
        packed_qkv = None
        if T == 4 and HIST == 16:
            packed_qkv = torch.cat((q.flatten(2), k.flatten(2), v.flatten(2)), dim=-1).reshape(
                N * T, -1
            )
            packed_qkv_3d = packed_qkv.view(N, T, -1)
            key_width = H * K
            q = packed_qkv_3d[..., :key_width].view(N, T, H, K)
            k = packed_qkv_3d[..., key_width : 2 * key_width].view(N, T, H, K)
            v = packed_qkv_3d[..., 2 * key_width :].view(N, T, HV, V)
            assert packed_qkv.is_contiguous()
            assert not q.is_contiguous() and not k.is_contiguous() and not v.is_contiguous()
        a_raw = b_raw = None
        if fused_gating:
            packed_ba = torch.randn(N * T, 2 * HV, device=device, dtype=dtype)
            packed_ba[:, HV:].mul_(0.5)
            b_raw = packed_ba[:, :HV].view(N, T, HV)
            a_raw = packed_ba[:, HV:].view(N, T, HV)
            assert not a_raw.is_contiguous() and not b_raw.is_contiguous()
            # Host reference of the in-kernel gating (fp32, same inputs).
            g = -(A_log_t.exp() * torch.nn.functional.softplus(a_raw.float() + dt_bias_t))
            beta = torch.sigmoid(b_raw.float())
        else:
            g = -torch.rand(N, T, HV, device=device, dtype=torch.float32) * 2.0
            beta = torch.rand(N, T, HV, device=device, dtype=torch.float32)
        num_accepted = torch.randint(1, T + 1, (N,))

        # --- replay path ---
        replay_kwargs = {}
        # Piggyback PDL coverage on the fused-gating arm: a PDL launch
        # without a producer signal is legal (waits resolve at predecessor
        # completion), so this exercises the gdc_wait code path.
        replay_kwargs["launch_with_pdl"] = fused_gating
        if packed_qkv is not None:
            replay_kwargs["packed_qkv"] = packed_qkv
        replay_output = torch.empty((N, T, HV, V), device=device, dtype=dtype)
        replay_kwargs["output"] = replay_output
        o_replay = fused_recurrent_gated_delta_rule_cached_replay_update(
            q,
            k,
            v,
            a_raw if a_raw is not None else g,
            b_raw if b_raw is not None else beta,
            pool_replay,
            state_indices,
            old_v,
            old_k,
            old_g,
            old_beta,
            buf_idx,
            pnat,
            history_size=HIST,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
            A_log=A_log_t,
            dt_bias=dt_bias_t,
            **replay_kwargs,
        )
        assert o_replay is replay_output

        # --- legacy path ---
        src = pool_legacy[state_indices]
        o_legacy = fused_recurrent_gated_delta_rule_update(
            q=q,
            k=k,
            v=v,
            g=g.to(dtype),
            beta=beta.to(dtype),
            scale=scale,
            initial_state_source=src,
            initial_state_indices=arange_n,
            use_qk_l2norm_in_kernel=True,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_ssm,
            cache_steps=T,
        )

        # --- reference outputs + acceptance ---
        for n in range(N):
            o_ref, states = _seq_ref_step(
                ref_S[state_indices[n]], q[n], k[n], v[n], g[n], beta[n], scale
            )
            torch.testing.assert_close(o_replay[n].float(), o_ref, atol=6e-3, rtol=2e-2)
            torch.testing.assert_close(o_legacy[n].float(), o_ref, atol=6e-3, rtol=2e-2)
            ref_S[state_indices[n]] = states[num_accepted[n] - 1]

        # replay vs legacy outputs directly (both bf16 outputs, tighter)
        torch.testing.assert_close(o_replay.float(), o_legacy.float(), atol=4e-3, rtol=2e-2)

        # --- legacy acceptance: copy accepted state ---
        pool_legacy[state_indices] = intermediate_ssm[
            arange_n.long(), (num_accepted - 1).to(device).long()
        ]

        # --- replay bookkeeping (mirrors update_mamba_states) ---
        pnat_h = pnat.cpu()
        buf_h = buf_idx.cpu()
        for n in range(N):
            slot = state_indices[n].item()
            if (pnat_h[slot] + T) > HIST:
                # Kernel committed the pre-iteration state this launch
                # (prev_ref_S = reference state before this iteration's
                # acceptance advance).
                err = (pool_replay[slot].float() - prev_ref_S[slot]).abs().max().item()
                assert err < 6e-3, f"checkpoint state err {err}"
                n_checkpoints += 1
                pnat_h[slot] = num_accepted[n]
                buf_h[slot] = 1 - buf_h[slot]
            else:
                pnat_h[slot] = pnat_h[slot] + num_accepted[n]
        pnat.copy_(pnat_h.to(device))
        buf_idx.copy_(buf_h.to(device))
        prev_ref_S = ref_S.clone()

    # Ensure the test exercised checkpoint commits and buffer flips.
    assert n_checkpoints >= N, f"only {n_checkpoints} checkpoints hit; increase iters"


def test_gdn_replay_negative_slot_skipped():
    """Padding requests (slot < 0) must not touch pool or history."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(0)
    device = "cuda"
    dtype = torch.bfloat16
    N, T, H, HV, K, V, HIST = 2, 4, 2, 4, 64, 64, 16

    pool = torch.randn(N, HV, V, K, device=device, dtype=dtype)
    pool_orig = pool.clone()
    old_v = torch.zeros(N, 2, HIST, HV, V, device=device, dtype=dtype)
    old_k = torch.zeros(N, 2, HIST, H, K, device=device, dtype=dtype)
    old_g = torch.zeros(N, 2, HV, HIST, device=device, dtype=torch.float32)
    old_beta = torch.zeros(N, 2, HV, HIST, device=device, dtype=torch.float32)
    buf_idx = torch.zeros(N, dtype=torch.int32, device=device)
    pnat = torch.full((N,), HIST, dtype=torch.int32, device=device)  # force write
    state_indices = torch.tensor([-1, -1], dtype=torch.int32, device=device)

    q = torch.randn(N, T, H, K, device=device, dtype=dtype)
    k = torch.randn(N, T, H, K, device=device, dtype=dtype)
    v = torch.randn(N, T, HV, V, device=device, dtype=dtype)
    g = -torch.rand(N, T, HV, device=device, dtype=torch.float32)
    beta = torch.rand(N, T, HV, device=device, dtype=torch.float32)

    fused_recurrent_gated_delta_rule_cached_replay_update(
        q,
        k,
        v,
        g,
        beta,
        pool,
        state_indices,
        old_v,
        old_k,
        old_g,
        old_beta,
        buf_idx,
        pnat,
        history_size=HIST,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(pool, pool_orig)
    assert old_v.abs().max().item() == 0
    assert old_k.abs().max().item() == 0


def _cached_replay_commit_reference(initial_states, old_u, old_k, old_G, work_items, n_writes):
    reference = initial_states.clone()
    num_layers, _, HV, _, _ = reference.shape
    H = old_k.shape[-2]
    rows = work_items[: int(n_writes.item())].cpu().tolist()
    for _, slot, pnat, active_buffer in rows:
        for layer in range(num_layers):
            for hv in range(HV):
                h = hv // (HV // H)
                history_k = old_k[layer, slot, active_buffer, :pnat, h]
                history_u = old_u[layer, slot, active_buffer, :pnat, hv]
                history_G = old_G[layer, slot, active_buffer, hv, :pnat]
                g_start = history_G[-1]
                commit_decay = torch.exp(g_start - history_G)
                scaled_u = history_u.float() * commit_decay[:, None]
                scaled_u_hi = scaled_u.to(history_u.dtype)
                scaled_u_lo = (scaled_u - scaled_u_hi.float()).to(history_u.dtype)
                delta = history_k.float().T @ scaled_u_hi.float()
                delta += history_k.float().T @ scaled_u_lo.float()
                committed = reference[layer, slot, hv].float() * torch.exp(g_start)
                reference[layer, slot, hv] = (committed + delta.T).to(reference.dtype)
    return reference


@pytest.mark.parametrize("state_layout", ["contiguous", "affine", "indirect"])
def test_gdn_cached_replay_all_layer_commit_matches_reference(state_layout):
    """The all-layer commit must match its direct mathematical reference."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from tensorrt_llm._torch.modules.fla.cached_replay import (
        commit_gdn_cached_replay_history_layers,
    )

    torch.manual_seed(1234)
    device = "cuda"
    dtype = torch.bfloat16
    num_layers, N, num_slots = 3, 16, 18
    H, HV, K, V, HIST = 2, 8, 128, 128, 16
    initial_states = torch.randn(num_layers, num_slots, HV, V, K, device=device, dtype=dtype)
    old_u = torch.randn(num_layers, num_slots, 2, HIST, HV, V, device=device, dtype=dtype)
    old_k = torch.randn(num_layers, num_slots, 2, HIST, H, K, device=device, dtype=dtype)
    old_G = -torch.cumsum(
        torch.rand(
            num_layers,
            num_slots,
            2,
            HV,
            HIST,
            device=device,
            dtype=torch.float32,
        )
        * 0.1,
        dim=-1,
    )

    positions = torch.arange(N, device=device, dtype=torch.int32)
    cache_slots = positions + 1
    pnat = positions.remainder(HIST - 1) + 1
    active_buffers = positions.remainder(2)
    work_items = torch.stack((positions, cache_slots, pnat, active_buffers), dim=1)
    n_writes = torch.tensor([N // 2], device=device, dtype=torch.int32)

    expected_states = _cached_replay_commit_reference(
        initial_states,
        old_u,
        old_k,
        old_G,
        work_items,
        n_writes,
    )
    state_descriptors = None
    state_num_layers = None
    state_layer_stride = None
    state_slot_stride = None
    state_views = None
    actual_states = None
    if state_layout == "indirect":
        state_numel = HV * V * K
        state_views = []
        for layer in range(num_layers):
            backing = torch.empty(
                num_slots,
                state_numel + layer + 1,
                device=device,
                dtype=dtype,
            )
            state = backing[:, :state_numel].view(num_slots, HV, V, K)
            state.copy_(initial_states[layer])
            state_views.append(state)
        state_descriptors = torch.tensor(
            [(state.data_ptr(), state.stride(0)) for state in state_views],
            device=device,
            dtype=torch.int64,
        )
        commit_states = state_views[0]
    elif state_layout == "affine":
        backing = torch.empty(
            num_slots,
            num_layers,
            HV,
            V,
            K,
            device=device,
            dtype=dtype,
        )
        state_views = [backing[:, layer] for layer in range(num_layers)]
        for layer, state in enumerate(state_views):
            state.copy_(initial_states[layer])
        commit_states = state_views[0]
        state_num_layers = num_layers
        state_layer_stride = backing.stride(1)
        state_slot_stride = backing.stride(0)
    else:
        actual_states = initial_states.clone()
        commit_states = actual_states
    commit_gdn_cached_replay_history_layers(
        ssm_states=commit_states,
        ssm_state_descriptors=state_descriptors,
        ssm_state_num_layers=state_num_layers,
        ssm_state_layer_stride=state_layer_stride,
        ssm_state_slot_stride=state_slot_stride,
        old_u=old_u,
        old_k=old_k,
        old_G=old_G,
        replay_work_items=work_items,
        n_writes=n_writes,
        history_size=HIST,
    )
    if state_views is not None:
        actual_states = torch.stack(state_views)

    torch.testing.assert_close(actual_states.float(), expected_states.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("batch_size", [8, 16], ids=["small_fused", "large_all_layer"])
def test_gdn_cached_replay_dispatch_cuda_graph_matches_eager(batch_size):
    """Both sides of the BS16 dispatch must be safe under CUDA graphs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from tensorrt_llm._torch.modules.fla.cached_replay import (
        CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE,
        commit_gdn_cached_replay_history_layers,
    )

    torch.manual_seed(1234)
    device = "cuda"
    dtype = torch.bfloat16
    num_layers, T, HIST = 2, 4, 16
    H, HV, K, V = 2, 4, 64, 64
    num_slots = batch_size + 1
    use_all_layer_commit = batch_size >= CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE

    initial_states = torch.randn(num_layers, num_slots, HV, V, K, device=device, dtype=dtype)
    initial_u = torch.randn(num_layers, num_slots, 2, HIST, HV, V, device=device, dtype=dtype)
    initial_k = torch.randn(num_layers, num_slots, 2, HIST, H, K, device=device, dtype=dtype)
    initial_G = -torch.cumsum(
        torch.rand(
            num_layers,
            num_slots,
            2,
            HV,
            HIST,
            device=device,
            dtype=torch.float32,
        ),
        dim=-1,
    )
    old_beta = torch.empty_like(initial_G)
    state_indices = torch.arange(1, batch_size + 1, device=device, dtype=torch.int32)
    cache_buf_idx = torch.zeros(num_slots, device=device, dtype=torch.int32)
    pnat = torch.full((num_slots,), HIST, device=device, dtype=torch.int32)
    q = torch.randn(num_layers, batch_size, T, H, K, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn(num_layers, batch_size, T, HV, V, device=device, dtype=dtype)
    g = -torch.rand(num_layers, batch_size, T, HV, device=device, dtype=torch.float32)
    beta = torch.rand_like(g)

    replay_work_items = None
    n_writes = None
    if use_all_layer_commit:
        positions = torch.arange(batch_size, device=device, dtype=torch.int32)
        replay_work_items = torch.stack(
            (
                positions,
                state_indices,
                torch.full_like(positions, HIST),
                torch.zeros_like(positions),
            ),
            dim=1,
        )
        n_writes = torch.tensor([batch_size], device=device, dtype=torch.int32)

    def run_replay(states, old_u, old_k, old_G):
        outputs = []
        for layer in range(num_layers):
            outputs.append(
                fused_recurrent_gated_delta_rule_cached_replay_update(
                    q[layer],
                    k[layer],
                    v[layer],
                    g[layer],
                    beta[layer],
                    states[layer],
                    state_indices,
                    old_u[layer],
                    old_k[layer],
                    old_G[layer],
                    old_beta[layer],
                    cache_buf_idx,
                    pnat,
                    history_size=HIST,
                    use_qk_l2norm_in_kernel=True,
                    replay_work_items=replay_work_items,
                    n_writes=n_writes,
                    use_all_layer_commit=use_all_layer_commit,
                )
            )
        return outputs

    def run_all_layer_commit(states, old_u, old_k, old_G):
        if use_all_layer_commit:
            commit_gdn_cached_replay_history_layers(
                ssm_states=states,
                old_u=old_u,
                old_k=old_k,
                old_G=old_G,
                replay_work_items=replay_work_items,
                n_writes=n_writes,
                history_size=HIST,
            )

    warmup_states = initial_states.clone()
    warmup_u = initial_u.clone()
    warmup_k = initial_k.clone()
    warmup_G = initial_G.clone()
    run_replay(warmup_states, warmup_u, warmup_k, warmup_G)
    run_all_layer_commit(warmup_states, warmup_u, warmup_k, warmup_G)
    torch.cuda.synchronize()

    eager_states = initial_states.clone()
    eager_u = initial_u.clone()
    eager_k = initial_k.clone()
    eager_G = initial_G.clone()
    eager_outputs = run_replay(eager_states, eager_u, eager_k, eager_G)
    run_all_layer_commit(eager_states, eager_u, eager_k, eager_G)

    graph_states = initial_states.clone()
    graph_u = initial_u.clone()
    graph_k = initial_k.clone()
    graph_G = initial_G.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_outputs = run_replay(graph_states, graph_u, graph_k, graph_G)
    graph_states.copy_(initial_states)
    graph_u.copy_(initial_u)
    graph_k.copy_(initial_k)
    graph_G.copy_(initial_G)
    torch.cuda.synchronize()
    graph.replay()
    run_all_layer_commit(graph_states, graph_u, graph_k, graph_G)
    torch.cuda.synchronize()

    for eager_output, graph_output in zip(eager_outputs, graph_outputs):
        torch.testing.assert_close(graph_output, eager_output, rtol=0, atol=0)
    torch.testing.assert_close(graph_states, eager_states, rtol=0, atol=0)
    torch.testing.assert_close(graph_u, eager_u, rtol=0, atol=0)
    torch.testing.assert_close(graph_k, eager_k, rtol=0, atol=0)
    torch.testing.assert_close(graph_G, eager_G, rtol=0, atol=0)


def _replay_slot_history(num_layers, num_slots, HIST, H, HV, K, V, device, dtype, layout):
    """Per-layer history views of ``num_slots`` rows, filled with NaN.

    ``contiguous``: one stacked ``[layers, slots, 2, ...]`` tensor per buffer.
    ``strided``: stacked views whose layer and slot strides differ from a
    contiguous tensor's, as when several layers' buffers share a pool slot.
    ``descriptors``: separately allocated, padded per-layer views that no
    layer stride relates, with their descriptor table.
    Returns ``(old_u, old_k, old_G, descriptors)``; with descriptors the buffers
    are lists of per-layer views.
    """
    from tensorrt_llm._torch.modules.fla.cached_replay import build_gdn_history_descriptors

    shapes = (
        ((2, HIST, HV, V), dtype),
        ((2, HIST, H, K), dtype),
        ((2, HV, HIST), torch.float32),
    )
    buffers = []
    for shape, buffer_dtype in shapes:
        if layout == "contiguous":
            buffers.append(
                torch.full((num_layers, num_slots, *shape), float("nan"), device=device).to(
                    buffer_dtype
                )
            )
        elif layout == "strided":
            backing = torch.full(
                (num_slots, num_layers + 1, *shape), float("nan"), device=device
            ).to(buffer_dtype)
            buffers.append(backing[:, 1:].transpose(0, 1))
        else:
            numel = math.prod(shape)
            buffers.append(
                [
                    torch.full((num_slots, numel + 8 * (layer + 1)), float("nan"), device=device)
                    .to(buffer_dtype)[:, :numel]
                    .view(num_slots, *shape)
                    for layer in range(num_layers)
                ]
            )
    descriptors = build_gdn_history_descriptors(*buffers) if layout == "descriptors" else None
    return (*buffers, descriptors)


@pytest.mark.parametrize("history_layout", ["strided", "descriptors"])
@pytest.mark.parametrize("N", [6, 16], ids=["small_fused", "large_all_layer"])
def test_gdn_cached_replay_with_separate_replay_slots_matches_coupled(N, history_layout):
    """Replay slots that differ from the state slots give, bit for bit, the coupled-index results.

    The coupled run keeps contiguous history indexed by the state slots. The
    other keeps the same history at a disjoint set of replay slots of larger,
    non-contiguous buffers (padded per-layer views with a descriptor table for
    the all-layer commit, or stacked views with foreign layer and slot strides)
    and the bookkeeping in strided rows; every other row holds NaN history. Both
    run verify steps with checkpoint wraps through the in-kernel commit
    (``small_fused``) or the work items and the all-layer commit
    (``large_all_layer``), then advance their bookkeeping with the same
    acceptance.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from tensorrt_llm._torch.modules.fla.cache_manager import (
        ReplayStateUpdateMetadata,
        _advance_replay_state,
    )
    from tensorrt_llm._torch.modules.fla.cached_replay import (
        CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE,
        commit_gdn_cached_replay_history_layers,
    )
    from tensorrt_llm._torch.modules.mamba.replay_metadata import (
        REPLAY_WORK_ITEM_WIDTH,
        _build_replay_work_items_torch,
    )

    torch.manual_seed(2024)
    device, dtype = "cuda", torch.bfloat16
    num_layers, T, HIST, steps = 2, 4, 16, 8
    H, HV, K, V = 2, 8, 64, 64
    num_state_slots = N + 3
    num_replay_slots = 2 * N + 5
    partitioned = N >= CACHED_REPLAY_PARTITION_MIN_BATCH_SIZE
    state_indices = torch.randperm(num_state_slots, device=device)[:N].int()
    # The replay slots never coincide with a state slot.
    replay_indices = (
        torch.randperm(num_replay_slots - num_state_slots, device=device)[:N] + num_state_slots
    ).int()
    state_rows, replay_rows = state_indices.long(), replay_indices.long()

    initial_states = (torch.randn(num_state_slots, num_layers, HV, V, K, device=device) * 0.5).to(
        dtype
    )
    initial_u = (torch.randn(num_layers, N, 2, HIST, HV, V, device=device) * 0.5).to(dtype)
    initial_k = torch.randn(num_layers, N, 2, HIST, H, K, device=device)
    initial_k = (initial_k / initial_k.norm(dim=-1, keepdim=True)).to(dtype)
    initial_G = -torch.cumsum(torch.rand(num_layers, N, 2, HV, HIST, device=device) * 0.1, dim=-1)
    initial_pnat = torch.randint(0, HIST + 1, (N,), device=device, dtype=torch.int32)
    initial_pnat[0] = HIST  # a wrap at the first step
    initial_buf = torch.randint(0, 2, (N,), device=device, dtype=torch.int32)
    A_log = torch.randn(num_layers, HV, device=device) * 0.5
    dt_bias = torch.randn(num_layers, HV, device=device) * 0.5

    def make_side(separate):
        backing = initial_states.clone()
        if separate:
            num_slots, rows, layout = num_replay_slots, replay_rows, history_layout
            meta = torch.full((num_slots, 4), 13, device=device, dtype=torch.int32)
            pnat, buf = meta[:, 0], meta[:, 1]
        else:
            num_slots, rows, layout = num_state_slots, state_rows, "contiguous"
            pnat = torch.zeros(num_slots, device=device, dtype=torch.int32)
            buf = torch.zeros_like(pnat)
        old_u, old_k, old_G, descriptors = _replay_slot_history(
            num_layers, num_slots, HIST, H, HV, K, V, device, dtype, layout
        )
        for layer in range(num_layers):
            old_u[layer][rows] = initial_u[layer]
            old_k[layer][rows] = initial_k[layer]
            old_G[layer][rows] = initial_G[layer]
        pnat[rows] = initial_pnat
        buf[rows] = initial_buf
        return SimpleNamespace(
            backing=backing,
            states=[backing[:, layer] for layer in range(num_layers)],
            old_u=old_u,
            old_k=old_k,
            old_G=old_G,
            descriptors=descriptors,
            meta=ReplayStateUpdateMetadata(pnat, buf, T, HIST),
            replay_indices=replay_indices if separate else None,
            rows=rows,
            work_items=torch.zeros(N, REPLAY_WORK_ITEM_WIDTH, device=device, dtype=torch.int32),
            n_writes=torch.zeros(1, device=device, dtype=torch.int32),
        )

    coupled, separate = make_side(False), make_side(True)
    wraps = 0
    for _ in range(steps):
        wraps += int((coupled.meta.prev_num_accepted_tokens[state_rows] + T > HIST).sum())
        if partitioned:
            for side in (coupled, separate):
                _build_replay_work_items_torch(
                    state_indices,
                    side.meta.prev_num_accepted_tokens,
                    side.meta.cache_buf_idx,
                    side.work_items,
                    side.n_writes,
                    T,
                    HIST,
                    side.replay_indices,
                )
            assert torch.equal(coupled.n_writes, separate.n_writes)
        for layer in range(num_layers):
            q = torch.randn(N, T, H, K, device=device, dtype=dtype)
            k = torch.randn(N, T, H, K, device=device, dtype=dtype)
            v = torch.randn(N, T, HV, V, device=device, dtype=dtype) * 0.5
            a = torch.randn(N, T, HV, device=device, dtype=dtype)
            b = torch.randn(N, T, HV, device=device, dtype=dtype)
            outputs = [
                fused_recurrent_gated_delta_rule_cached_replay_update(
                    q,
                    k,
                    v,
                    a,
                    b,
                    side.states[layer],
                    state_indices,
                    side.old_u[layer],
                    side.old_k[layer],
                    side.old_G[layer],
                    None,
                    side.meta.cache_buf_idx,
                    side.meta.prev_num_accepted_tokens,
                    history_size=HIST,
                    use_qk_l2norm_in_kernel=True,
                    A_log=A_log[layer],
                    dt_bias=dt_bias[layer],
                    replay_work_items=side.work_items if partitioned else None,
                    n_writes=side.n_writes if partitioned else None,
                    use_all_layer_commit=partitioned,
                    replay_indices=side.replay_indices,
                )
                for side in (coupled, separate)
            ]
            assert torch.equal(outputs[0], outputs[1])
        if partitioned:
            for side in (coupled, separate):
                history = (side.old_u, side.old_k, side.old_G)
                if side.descriptors is not None:
                    history = tuple(buffer[0] for buffer in history)
                commit_gdn_cached_replay_history_layers(
                    ssm_states=side.states[0],
                    ssm_state_num_layers=num_layers,
                    ssm_state_layer_stride=side.backing.stride(1),
                    ssm_state_slot_stride=side.backing.stride(0),
                    old_u=history[0],
                    old_k=history[1],
                    old_G=history[2],
                    replay_work_items=side.work_items,
                    n_writes=side.n_writes,
                    history_size=HIST,
                    history_descriptors=side.descriptors,
                )
        accepted = torch.randint(1, T + 1, (N,), device=device, dtype=torch.int32)
        _advance_replay_state(coupled.meta, state_indices, accepted)
        _advance_replay_state(separate.meta, replay_indices, accepted)

    assert wraps >= N, f"only {wraps} checkpoint wraps; increase the steps"
    assert torch.equal(coupled.backing, separate.backing)
    for name in ("prev_num_accepted_tokens", "cache_buf_idx"):
        assert torch.equal(
            getattr(coupled.meta, name)[state_rows], getattr(separate.meta, name)[replay_rows]
        )
    for layer in range(num_layers):
        for name in ("old_u", "old_k", "old_G"):
            assert torch.equal(
                getattr(coupled, name)[layer][state_rows],
                getattr(separate, name)[layer][replay_rows],
            ), f"layer {layer} {name}"


@pytest.mark.cpu_only
def test_gdn_commit_tune_applies_only_to_unspecified_args_and_derives_warps(monkeypatch) -> None:
    """Only opted-in callers get tuned defaults. The final block size determines the warp count."""
    from tensorrt_llm._torch.modules.fla import cached_replay

    N, num_layers, slots, H, HV, K, V, hist = 32, 2, 32, 8, 32, 128, 128, 8
    ssm_states = torch.empty((num_layers, slots, HV, V, K), dtype=torch.bfloat16)
    old_u = torch.empty((num_layers, slots, 2, hist, HV, V), dtype=torch.bfloat16)
    old_k = torch.empty((num_layers, slots, 2, hist, H, K), dtype=torch.bfloat16)
    old_G = torch.empty((num_layers, slots, 2, HV, hist), dtype=torch.float32)
    work_items = torch.zeros((N, 4), dtype=torch.int32)
    n_writes = torch.tensor([N], dtype=torch.int32)

    launches = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(**kwargs):
                launches.append((grid, kwargs))

            return _launch

    monkeypatch.setattr(cached_replay, "_cached_replay_layered_commit_kernel", _FakeKernel())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=132),
    )

    # Explicit BV=128, stages=1, waves=1 must be preserved, with num_warps=8 derived from BV=128.
    cached_replay.commit_gdn_cached_replay_history_layers(
        ssm_states=ssm_states,
        old_u=old_u,
        old_k=old_k,
        old_G=old_G,
        replay_work_items=work_items,
        n_writes=n_writes,
        history_size=hist,
        tune_small_batch_commit=True,
        persistent_waves=1,
        commit_block_v=128,
        commit_pipeline_stages=1,
    )
    grid, kw = launches[-1]
    assert kw["BV"] == 128
    assert kw["PIPE_STAGES"] == 1 and kw["num_stages"] == 1
    assert kw["num_warps"] == 8
    assert grid == (132,) and kw["NUM_PERSISTENT"] == 132

    # Unspecified args receive tuned defaults (BV=64, stages=3, waves=4), and num_warps=2 is
    # derived from the final BV=64 rather than the pre-tune BV=128.
    cached_replay.commit_gdn_cached_replay_history_layers(
        ssm_states=ssm_states,
        old_u=old_u,
        old_k=old_k,
        old_G=old_G,
        replay_work_items=work_items,
        n_writes=n_writes,
        history_size=hist,
        tune_small_batch_commit=True,
    )
    grid, kw = launches[-1]
    assert kw["USE_L2_STATE_CACHE"] and kw["USE_L2_STREAMING_INPUTS"]
    assert kw["BV"] == 64
    assert kw["PIPE_STAGES"] == 3 and kw["num_stages"] == 3
    assert kw["num_warps"] == 2
    assert grid == (528,) and kw["NUM_PERSISTENT"] == 528

    # With tuning disabled, unspecified args fall back to untuned defaults (BV=128, stages=1, waves=2).
    cached_replay.commit_gdn_cached_replay_history_layers(
        ssm_states=ssm_states,
        old_u=old_u,
        old_k=old_k,
        old_G=old_G,
        replay_work_items=work_items,
        n_writes=n_writes,
        history_size=hist,
    )
    grid, kw = launches[-1]
    assert kw["BV"] == 128
    assert kw["PIPE_STAGES"] == 1 and kw["num_stages"] == 1
    assert kw["num_warps"] == 8
    assert grid == (264,) and kw["NUM_PERSISTENT"] == 264
    assert not kw["USE_L2_STATE_CACHE"] and not kw["USE_L2_STREAMING_INPUTS"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "indirect,mode,fp8",
    [
        (False, "cached", False),
        (True, "cached", False),
        (False, "native", False),
        (False, "native", True),
        (False, "tcgen05", True),
    ],
    ids=["cached-affine", "cached-indirect", "native-bf16", "native-fp8", "tcgen05-fp8"],
)
@torch.inference_mode()
def test_gdn_replay_batch_schedule(
    indirect: bool,
    mode: Literal["cached", "native", "tcgen05"],
    fp8: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scheduled graph buckets share history across widths and commit strategies."""
    from tensorrt_llm._torch.modules.fla.cache_manager import GDNCachedReplayState
    from tensorrt_llm._torch.modules.fla.gdn_metadata import GDNMambaMetadata
    from tensorrt_llm._torch.modules.mamba.causal_conv1d_triton import causal_conv1d_update
    from tensorrt_llm._torch.modules.mamba.gdn_mixer import Qwen3NextGatedDeltaNet
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
        MambaAcceptanceBatch,
    )
    from tensorrt_llm._utils import is_sm_100f

    class _ReplayScheduleBucket(NamedTuple):
        """Store tensors and graph state for one batch size."""

        raw: torch.Tensor
        a: torch.Tensor
        b: torch.Tensor
        si: torch.Tensor
        ri: torch.Tensor
        accepted: torch.Tensor
        out: torch.Tensor
        processed: torch.Tensor
        z: torch.Tensor
        normed: torch.Tensor
        attn: SimpleNamespace
        acceptance: MambaAcceptanceBatch
        graph: torch.cuda.CUDAGraph | None

    fused = mode != "cached"
    if fused and not is_sm_100f():
        pytest.skip("Fused scheduled replay requires SM100-family hardware")
    torch.manual_seed(29)
    layers, max_batch, capacity, slots = 2, 17, 8, 35
    heads, value_heads, dim = 1, 2, 128 if fused else 32
    channels = (2 * heads + value_heads) * dim
    if indirect:
        states = [
            torch.zeros(slots, value_heads * dim * dim + 8 * (i + 1), device="cuda")
            .bfloat16()[:, : value_heads * dim * dim]
            .view(slots, value_heads, dim, dim)
            for i in range(layers)
        ]
        conv = [
            torch.zeros(slots, channels * 3 + 8 * (i + 1), device="cuda")
            .bfloat16()[:, : channels * 3]
            .view(slots, channels, 3)
            for i in range(layers)
        ]
    else:
        states = list(
            torch.zeros(layers, slots, value_heads, dim, dim, device="cuda").bfloat16().unbind()
        )
        conv = list(torch.zeros(layers, slots, channels, 3, device="cuda").bfloat16().unbind())
    context = SimpleNamespace(
        mamba_pp_layers=list(range(layers)),
        mapping=SimpleNamespace(tp_rank=0, pp_rank=0, rank=0),
        spec_config=SimpleNamespace(tokens_per_gen_step=capacity),
        max_batch_size=max_batch,
        ssm_state_shape=(value_heads, dim, dim),
        conv_state_shape=(channels, 3),
        n_groups_per_rank=heads,
        conv_state_dtype=torch.bfloat16,
    )
    state = GDNCachedReplayState(capacity)
    state.fused_verify = fused
    state.bind(context, states, conv)
    state.intermediate_conv.fill_(torch.nan)
    caches = [state.make_layer_cache(i, conv[i], states[i]) for i in range(layers)]
    mm = GDNMambaMetadata(max_batch_size=max_batch, chunk_size=64)
    manager = SimpleNamespace(
        supports_dynamic_draft_len=True,
        gdn_verify_mode=state.verify_mode,
        get_replay_state_update_metadata=state.get_replay_metadata,
        use_gdn_cached_replay_all_layer_commit=True,
        gdn_replay_partitioned=lambda n: not fused and n >= 16,
        is_speculative=lambda: True,
        mamba_layer_cache=lambda i: caches[i],
        intermediate_state_indices=state.intermediate_indices,
    )
    layer = Qwen3NextGatedDeltaNet.__new__(Qwen3NextGatedDeltaNet)
    torch.nn.Module.__init__(layer)
    layer.A_log = torch.full((value_heads,), -1.0, device="cuda")
    layer.dt_bias = torch.zeros(value_heads, device="cuda")
    layer.fused_verify = fused
    layer.verify_tcgen05_min_rows = 1 if mode == "tcgen05" else 0
    layer.verify_tcgen05_widths = (2, 3, 8)
    layer.activation = "silu"
    layer.head_v_dim, layer.value_dim_per_tp = dim, value_heads * dim
    layer._out_proj_fp8_per_token = False
    layer.out_proj = lambda result, **kwargs: result
    layer.norm = SimpleNamespace(
        weight=torch.ones(dim, device="cuda", dtype=torch.bfloat16),
        eps=1e-6,
        fp8_scale=torch.tensor(0.02, device="cuda") if fp8 else None,
    )
    weights = (torch.randn(layers, channels, 4, device="cuda") * 0.1).bfloat16()
    ref_states = [s.float().clone() for s in states]
    ref_conv = [c.clone() for c in conv]
    ref_lengths = torch.zeros(slots, device="cuda", dtype=torch.int32)
    ref_buffers = torch.zeros_like(ref_lengths)
    persistent = [*states, *conv]
    for buffer in (
        state.old_x,
        state.old_B,
        state.old_dt,
        state.prev_num_accepted_tokens,
        state.cache_buf_idx,
    ):
        assert isinstance(buffer, torch.Tensor)
        persistent.append(buffer)
    buckets: dict[int, _ReplayScheduleBucket] = {}
    flushes = 0
    tcgen05_launches = None
    if mode == "tcgen05":
        from unittest.mock import Mock

        from tensorrt_llm._torch.kernels.blackwell import gdn_verify_tcgen05 as tcgen05

        tcgen05_launches = Mock(wraps=tcgen05.gdn_verify_tcgen05)
        monkeypatch.setattr(tcgen05, "gdn_verify_tcgen05", tcgen05_launches)

    for step, batch_size in enumerate([2, 15, 3, 16, 2, 17] * 4):
        width = {2: 8, 3: 3, 15: 2, 16: 2, 17: 1}[batch_size]
        if batch_size not in buckets:
            si = torch.arange(1, batch_size + 1, device="cuda", dtype=torch.int32)
            ri = si + max_batch
            raw = torch.empty(
                layers, batch_size, channels, width, device="cuda", dtype=torch.bfloat16
            )
            a = torch.empty(
                layers, batch_size, width, value_heads, device="cuda", dtype=torch.bfloat16
            )
            b = torch.empty_like(a)
            accepted = torch.ones(batch_size, device="cuda", dtype=torch.int32)
            dummy = torch.zeros(batch_size, device="cuda", dtype=torch.bool)
            out = torch.empty(
                layers, batch_size, width, value_heads, dim, device="cuda", dtype=torch.bfloat16
            )
            processed = torch.empty_like(raw)
            z = torch.empty(
                layers, batch_size * width, value_heads, dim, device="cuda", dtype=torch.bfloat16
            )
            normed = torch.empty(
                layers,
                batch_size * width,
                value_heads * dim,
                device="cuda",
                dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,
            )
            attn = SimpleNamespace(
                seq_lens=torch.full((batch_size,), width, dtype=torch.int32),
                num_contexts=0,
                num_ctx_tokens=0,
                num_tokens=batch_size * width,
                kv_cache_manager=manager,
                mamba_metadata=mm,
            )
            acceptance = MambaAcceptanceBatch(
                attention_metadata=attn,
                num_contexts=0,
                num_generations=batch_size,
                num_accepted_tokens=accepted,
                accepted_positions=torch.zeros_like(accepted),
                source_state_indices=torch.arange(batch_size, device="cuda", dtype=torch.int32),
                destination_state_indices=si,
                is_dummy_request=dummy,
            )
            buckets[batch_size] = _ReplayScheduleBucket(
                raw,
                a,
                b,
                si,
                ri,
                accepted,
                out,
                processed,
                z,
                normed,
                attn,
                acceptance,
                None,
            )
        raw, a, b, si, ri, accepted, out, processed, z, normed, attn, acceptance, graph = buckets[
            batch_size
        ]
        raw.normal_(std=0.1)
        a.normal_(std=0.3)
        b.normal_(std=0.3)
        z.normal_(std=0.3)
        accepted.copy_(1 + (torch.arange(batch_size, device="cuda") + step) % width)
        acceptance.accepted_positions.copy_(accepted - 1)

        def run_step() -> None:
            mm.state_indices[:batch_size].copy_(si)
            mm.replay_state_indices = ri
            mm.prepare_steady_gen_step(attn)
            spec = SimpleNamespace(runtime_draft_len=width - 1)
            context = layer._iteration_context(attn, mm, spec, has_layer_cache=True)
            assert context.step_width == width
            for i in range(layers):
                if fused:
                    layer.layer_idx = i
                    layer.conv1d = SimpleNamespace(weight=weights[i], bias=None)
                    plan = layer._fused_verify_plan(attn, spec, batch_size * width)
                    assert (plan is None) == (width == 1)
                    if plan is not None:
                        normed[i].copy_(
                            layer._fused_verify(
                                raw[i].transpose(1, 2).reshape(batch_size * width, channels),
                                z[i],
                                a[i].reshape(-1, value_heads),
                                b[i].reshape(-1, value_heads),
                                None,
                                plan,
                            )
                        )
                        continue
                packed = (
                    causal_conv1d_update(
                        raw[i],
                        conv[i],
                        weights[i],
                        activation="silu",
                        conv_state_indices=si,
                        intermediate_conv_window=state.intermediate_conv[i],
                        intermediate_state_indices=acceptance.source_state_indices,
                    )
                    .transpose(1, 2)
                    .contiguous()
                )
                processed[i].copy_(packed.transpose(1, 2))
                q, k, v = packed.split([dim, dim, value_heads * dim], dim=-1)
                layer._replay_verify_recurrent(
                    q.view(batch_size, width, heads, dim),
                    k.view(batch_size, width, heads, dim),
                    v.view(batch_size, width, value_heads, dim),
                    a[i],
                    b[i],
                    states[i],
                    si,
                    batch_size,
                    context.step_width,
                    context.replay_metadata,
                    caches[i],
                    context.replay_work_items,
                    context.replay_n_writes,
                    output_d=out[i],
                    use_all_layer_commit=context.use_cached_replay_all_layer_commit,
                    replay_indices_d=ri,
                )
                if fused:
                    normed[i].copy_(layer._postprocess_gdn_output(out[i], z[i]))
            state.update(acceptance, replay_slots=ri)

        if graph is None:
            saved = [p.clone() for p in persistent]
            run_step()
            torch.cuda.synchronize()
            for actual, before in zip(persistent, saved):
                actual.copy_(before)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_step()
            for actual, before in zip(persistent, saved):
                actual.copy_(before)
            buckets[batch_size] = buckets[batch_size]._replace(graph=graph)
        graph.replay()
        sr, rr = si.long(), ri.long()
        flushed = ref_lengths[rr] + width > 16
        flushes += int(flushed.sum())
        ref_lengths[rr] = torch.where(flushed, accepted, ref_lengths[rr] + accepted)
        ref_buffers[rr] = torch.where(flushed, 1 - ref_buffers[rr], ref_buffers[rr])
        for i in range(layers):
            if fused:
                ref_processed = causal_conv1d_update(
                    raw[i],
                    ref_conv[i].clone(),
                    weights[i],
                    activation="silu",
                    conv_state_indices=si,
                ).transpose(1, 2)
            else:
                ref_processed = processed[i].transpose(1, 2)
            q, k, v = ref_processed.split([dim, dim, value_heads * dim], dim=-1)
            q = q.view(batch_size, width, heads, dim).float()
            k = k.view(batch_size, width, heads, dim).float()
            v = v.view(batch_size, width, value_heads, dim).float()
            q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() * dim**-0.5
            k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            q = q.repeat_interleave(value_heads, dim=2)
            k = k.repeat_interleave(value_heads, dim=2)
            g = -layer.A_log.exp() * torch.nn.functional.softplus(a[i].float())
            beta = b[i].float().sigmoid()
            current = ref_states[i][sr].clone()
            expected = torch.empty_like(out[i]).float()
            for token in range(width):
                current *= g[:, token].exp()[:, :, None, None]
                residual = beta[:, token, :, None] * (
                    v[:, token] - (current * k[:, token, :, None, :]).sum(-1)
                )
                current += residual[:, :, :, None] * k[:, token, :, None, :]
                expected[:, token] = (current * q[:, token, :, None, :]).sum(-1)
                rows = accepted == token + 1
                ref_states[i][sr[rows]] = current[rows]
            if fused:
                expected_normed = layer._postprocess_gdn_output(expected.bfloat16(), z[i]).float()
                relative_error = (
                    normed[i].float() - expected_normed
                ).norm() / expected_normed.norm().clamp_min(1e-20)
                assert relative_error < 5e-2
                assert normed[i].dtype == (torch.float8_e4m3fn if fp8 else torch.bfloat16)
            else:
                torch.testing.assert_close(out[i].float(), expected, rtol=3e-2, atol=6e-3)
            sequence = torch.cat((ref_conv[i][sr], raw[i]), dim=-1)
            offsets = accepted.long()[:, None, None] + torch.arange(3, device="cuda")
            ref_conv[i][sr] = sequence.gather(2, offsets.expand(-1, channels, -1))
            torch.testing.assert_close(conv[i], ref_conv[i], rtol=0, atol=0)
        torch.testing.assert_close(state.prev_num_accepted_tokens, ref_lengths)
        torch.testing.assert_close(state.cache_buf_idx, ref_buffers)
    assert flushes > 0
    if tcgen05_launches is not None:
        assert {
            call.args[0].shape[0] // call.args[10].numel()
            for call in tcgen05_launches.call_args_list
        } == {2, 3, 8}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_recurrent_large_batch_varlen_exceeds_griddim_z():
    """Varlen launch with N * HV > 65535 must not exceed CUDA's gridDim.z limit."""
    torch.manual_seed(0)
    N, H, HV, K, V = 1024, 16, 64, 16, 16
    scale = K**-0.5
    q = torch.randn(1, N, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, N, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, N, HV, V, device="cuda", dtype=torch.bfloat16)
    g = -0.1 * torch.rand(1, N, HV, device="cuda", dtype=torch.float32)
    beta = torch.sigmoid(torch.randn(1, N, HV, device="cuda", dtype=torch.float32))
    cu_seqlens = torch.arange(0, N + 1, device="cuda", dtype=torch.long)

    h0 = torch.randn(N, HV, V, K, device="cuda", dtype=torch.bfloat16).mul_(0.1)
    h0_ref_0 = h0[0].float().clone()
    h0_ref_last = h0[-1].float().clone()
    h0_indices = torch.arange(N, device="cuda", dtype=torch.int32)

    out = fused_recurrent_gated_delta_rule_update(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state_source=h0,
        initial_state_indices=h0_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    for seq_idx, init_s in ((0, h0_ref_0), (N - 1, h0_ref_last)):
        ref_o, ref_states = _seq_ref_step(
            init_s,
            q[0, seq_idx : seq_idx + 1],
            k[0, seq_idx : seq_idx + 1],
            v[0, seq_idx : seq_idx + 1],
            g[0, seq_idx : seq_idx + 1],
            beta[0, seq_idx : seq_idx + 1],
            scale,
        )
        torch.testing.assert_close(out[0, seq_idx].float(), ref_o[0], atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(h0[seq_idx].float(), ref_states[-1], atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.no_xdist
def test_fused_recurrent_large_batch_verify_int64_state_offsets():
    """Dense verify with N=1025, T=2, HV=64, K=V=128 passes gridDim.z and int32 offsets."""
    free, _ = torch.cuda.mem_get_info()
    if free < 8e9:
        pytest.skip(f"needs 8 GB of free GPU memory, {free / 1e9:.1f} GB free")
    torch.manual_seed(0)
    N, T, H, HV, K, V = 1025, 2, 16, 64, 128, 128
    scale = K**-0.5
    q = torch.randn(N, T, H, K, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(N, T, H, K, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(N, T, HV, V, device="cuda", dtype=torch.bfloat16)
    g = -0.1 * torch.rand(N, T, HV, device="cuda", dtype=torch.float32)
    beta = torch.sigmoid(torch.randn(N, T, HV, device="cuda", dtype=torch.float32))

    h0 = torch.randn(N, HV, V, K, device="cuda", dtype=torch.bfloat16).mul_(0.1)
    h0_ref_0 = h0[0].float().clone()
    h0_ref_last = h0[-1].float().clone()
    h0_indices = torch.arange(N, device="cuda", dtype=torch.int32)
    intermediate_states = torch.zeros(N, T, HV, V, K, device="cuda", dtype=torch.bfloat16)

    out = fused_recurrent_gated_delta_rule_update(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state_source=h0,
        initial_state_indices=h0_indices,
        use_qk_l2norm_in_kernel=True,
        disable_state_update=True,
        intermediate_states_buffer=intermediate_states,
        cache_steps=T,
    )

    for seq_idx, init_s in ((0, h0_ref_0), (N - 1, h0_ref_last)):
        ref_o, ref_states = _seq_ref_step(
            init_s, q[seq_idx], k[seq_idx], v[seq_idx], g[seq_idx], beta[seq_idx], scale
        )
        torch.testing.assert_close(out[seq_idx].float(), ref_o, atol=1e-2, rtol=1e-2)
        for step_idx, ref_s in enumerate(ref_states):
            torch.testing.assert_close(
                intermediate_states[seq_idx, step_idx].float(), ref_s, atol=1e-2, rtol=1e-2
            )
        torch.testing.assert_close(h0[seq_idx].float(), init_s, atol=0, rtol=0)

    # Also verify h0_source read and writeback past INT32_MAX (slot 2048 -> offset 2^31).
    del intermediate_states, h0, out
    slot_idx = 2048
    h0_pool = torch.empty(slot_idx + 1, HV, V, K, device="cuda", dtype=torch.bfloat16)
    h0_pool[slot_idx] = torch.randn(HV, V, K, device="cuda", dtype=torch.bfloat16).mul_(0.1)
    h0_slot_ref = h0_pool[slot_idx].float().clone()
    out_slot = fused_recurrent_gated_delta_rule_update(
        q=q[:1, :1].contiguous(),
        k=k[:1, :1].contiguous(),
        v=v[:1, :1].contiguous(),
        g=g[:1, :1].contiguous(),
        beta=beta[:1, :1].contiguous(),
        scale=scale,
        initial_state_source=h0_pool,
        initial_state_indices=torch.tensor([slot_idx], device="cuda", dtype=torch.int32),
        use_qk_l2norm_in_kernel=True,
    )
    ref_o, ref_states = _seq_ref_step(
        h0_slot_ref, q[0, :1], k[0, :1], v[0, :1], g[0, :1], beta[0, :1], scale
    )
    torch.testing.assert_close(out_slot[0].float(), ref_o, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(h0_pool[slot_idx].float(), ref_states[-1], atol=1e-2, rtol=1e-2)

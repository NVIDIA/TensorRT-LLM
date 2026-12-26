# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL KDA multi-token speculative verify (`trtllm::kda_mtp_decode`)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
import tensorrt_llm._torch.custom_ops.cute_dsl_kimi_k3_kda_mtp_ops  # noqa: F401 — registers trtllm::kda_mtp_decode

from .._op import Arch, Cell, OpWrapper

_HEAD_DIM = 128
_WINDOW = 3
_QK_NORM_EPS = 1e-6


class KdaMtpDecode(OpWrapper):
    """Fused KDA speculative verify: replay accepted drafts, conv+SiLU, delta-rule step, and gated norm.

    Commits the golden token's recurrent state and base conv window in place at
    ``ssm_state_indices``, stores the new spec drafts into the replay caches, and returns
    ``[1, batch * (1 + num_spec), H, 128]`` BF16 output.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="B=1 num_spec=3 bf16 pool, 16 heads",
            spec=dict(batch=1, heads=16, num_spec=3, pending=(2,), state_dtype=torch.bfloat16),
        ),
        Cell(
            why="B=8 num_spec=3 bf16 pool, 16 heads",
            spec=dict(
                batch=8,
                heads=16,
                num_spec=3,
                pending=(0, 1, 2, 3, 3, 2, 1, 0),
                state_dtype=torch.bfloat16,
            ),
        ),
        Cell(
            why="B=4 num_spec=5 fp32 pool, 24 heads",
            spec=dict(
                batch=4, heads=24, num_spec=5, pending=(0, 2, 5, 1), state_dtype=torch.float32
            ),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.kda_mtp_decode`` with ``packed_token_layout=True`` and
    ``fuse_output_norm=True``. ``ssm_state_indices`` (and ``replay_state_indices`` if given)
    must contain unique slot indices within their pool bounds, ``num_accepted_tokens`` entries
    must lie in ``[0, num_spec]``, and tensor operands must be 16-byte aligned.
    """

    def __call__(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.ops.trtllm.kda_mtp_decode(
            x_q=x_q,
            x_k=x_k,
            x_v=x_v,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            recurrent_state=recurrent_state,
            k_cache=k_cache,
            g_cache=g_cache,
            v_cache=v_cache,
            beta_cache=beta_cache,
            ssm_state_indices=ssm_state_indices,
            cu_seqlens=None,
            num_spec=num_spec,
            num_accepted_tokens=num_accepted_tokens,
            lower_bound=lower_bound,
            scale=scale,
            zero_accepted_hint=False,
            regular_metadata_hint=False,
            packed_token_layout=True,
            onorm_g=onorm_g,
            onorm_weight=onorm_weight,
            onorm_eps=onorm_eps,
            fuse_output_norm=True,
            replay_state_indices=replay_state_indices,
        )

    def reference(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, ...]:
        heads = A_log.shape[0]
        steps = 1 + num_spec
        rate = A_log.float().exp().reshape(heads, 1)
        bias = dt_bias.float().reshape(heads, _HEAD_DIM)
        weights = [w.float() for w in (w_q, w_k, w_v)]
        tokens = [x[0].float().reshape(x.shape[1], -1) for x in (x_q, x_k, x_v)]
        out = torch.zeros(x_v.shape[1:], dtype=torch.float32, device=x_v.device)
        state_after = recurrent_state.clone()
        convs_after = [cs.clone() for cs in (cs_q, cs_k, cs_v)]
        caches_after = [c.clone() for c in (k_cache, g_cache, v_cache, beta_cache)]
        counts = num_accepted_tokens.tolist()
        state_slots = ssm_state_indices.tolist()
        replay_slots = (
            state_slots if replay_state_indices is None else replay_state_indices.tolist()
        )

        def step(state, key, log_decay, value, b):
            state = state * log_decay.exp().unsqueeze(-2)
            err = (value - (state * key.unsqueeze(-2)).sum(-1)) * b.unsqueeze(-1)
            return state + err.unsqueeze(-1) * key.unsqueeze(-2)

        for n, (slot, replay) in enumerate(zip(state_slots, replay_slots)):
            accepted = min(counts[replay], num_spec)
            state = recurrent_state[slot].float()
            for t in range(accepted):
                state = step(
                    state,
                    k_cache[replay, t].float().reshape(heads, _HEAD_DIM),
                    g_cache[replay, t].float().reshape(heads, _HEAD_DIM),
                    v_cache[replay, t].float().reshape(heads, _HEAD_DIM),
                    beta_cache[replay, t].float(),
                )
            rows = slice(n * steps, (n + 1) * steps)
            raw = [
                torch.cat([cs[replay, :, : _WINDOW + accepted].float().t(), x[rows]], dim=0)
                for cs, x in zip((cs_q, cs_k, cs_v), tokens)
            ]
            for j in range(steps):
                t = accepted + j
                conv = [
                    F.silu(sum(seq[t + tap] * w[:, tap] for tap in range(_WINDOW + 1))).reshape(
                        heads, _HEAD_DIM
                    )
                    for seq, w in zip(raw, weights)
                ]
                q, key, value = conv
                q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + _QK_NORM_EPS) * scale
                key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + _QK_NORM_EPS)
                row = n * steps + j
                log_decay = lower_bound * torch.sigmoid(rate * (g[0, row].float() + bias))
                b = beta[0, row].float().sigmoid()
                state = step(state, key, log_decay, value, b)
                o = (state * q.unsqueeze(-2)).sum(-1)
                o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + onorm_eps)
                out[row] = o * onorm_weight.float() * onorm_g[0, row].float().sigmoid()
                if j == 0:
                    state_after[slot] = state.to(state_after.dtype)
                    for cs_after, seq in zip(convs_after, raw):
                        cs_after[replay, :, :_WINDOW] = (
                            seq[t + 1 : t + 1 + _WINDOW].t().to(cs_after.dtype)
                        )
                else:
                    for cs_after, seq in zip(convs_after, raw):
                        cs_after[replay, :, _WINDOW + j - 1] = seq[t + _WINDOW].to(cs_after.dtype)
                    for cache, value_row in zip(caches_after, (key, log_decay, value, b)):
                        cache[replay, j - 1] = value_row.reshape(cache.shape[2:]).to(cache.dtype)
        return (out.unsqueeze(0).to(x_v.dtype), state_after, *convs_after, *caches_after)

    def is_valid(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        cs_q: torch.Tensor,
        cs_k: torch.Tensor,
        cs_v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        recurrent_state: torch.Tensor,
        k_cache: torch.Tensor,
        g_cache: torch.Tensor,
        v_cache: torch.Tensor,
        beta_cache: torch.Tensor,
        ssm_state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        num_spec: int,
        lower_bound: float,
        scale: float,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        onorm_eps: float,
        replay_state_indices: Optional[torch.Tensor] = None,
    ) -> None:
        del beta, lower_bound, scale, onorm_eps
        slots = ssm_state_indices.tolist()
        assert len(set(slots)) == len(slots), "ssm_state_indices must name unique slots"
        assert all(0 <= s < recurrent_state.shape[0] for s in slots), (
            "ssm_state_indices out of recurrent_state bounds"
        )
        replay_slots = slots if replay_state_indices is None else replay_state_indices.tolist()
        assert len(replay_slots) == len(slots) and len(set(replay_slots)) == len(replay_slots)
        replay_pool = min(
            t.shape[0] for t in (cs_q, cs_k, cs_v, k_cache, g_cache, v_cache, beta_cache)
        )
        assert all(0 <= s < replay_pool for s in replay_slots), (
            "replay_state_indices out of replay cache bounds"
        )
        counts = num_accepted_tokens.tolist()
        assert all(0 <= counts[s] <= num_spec for s in replay_slots if s < len(counts)), (
            f"num_accepted_tokens must be in [0, {num_spec}]"
        )
        for name, t in (
            ("x_q", x_q),
            ("x_k", x_k),
            ("x_v", x_v),
            ("w_q", w_q),
            ("w_k", w_k),
            ("w_v", w_v),
            ("cs_q", cs_q),
            ("cs_k", cs_k),
            ("cs_v", cs_v),
            ("g", g),
            ("A_log", A_log),
            ("dt_bias", dt_bias),
            ("recurrent_state", recurrent_state),
            ("k_cache", k_cache),
            ("g_cache", g_cache),
            ("v_cache", v_cache),
            ("onorm_g", onorm_g),
            ("onorm_weight", onorm_weight),
        ):
            assert t.data_ptr() % 16 == 0, f"{name} must be 16-byte aligned"


kda_mtp_decode = KdaMtpDecode()

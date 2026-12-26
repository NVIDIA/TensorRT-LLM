# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One-token KDA decode with fused causal conv, gated delta rule, and gated RMS output norm."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper

_HEAD_DIM = 128
_QK_NORM_EPS = 1e-6


class KdaDecode(OpWrapper):
    """Run one-step KDA decode across `B` requests, updating `state` and conv pools in place.

    Per request `b` on pool row `r` (`ssm_state_indices[b]` or `b` when None) and head `h`:
    convolves `[conv_state_*[r], x_*[0, b]]` with `w_*_t` + `bias_*` + SiLU (and shifts the
    3-tap conv window in place when `update_conv_cache=True`); L2-normalizes `q` (scaled) and
    `k`; evaluates `decay = exp(lower_bound * sigmoid(exp(a_log[h]) * (g + dt_bias)))`; updates
    V-first state `S <- S * decay + beta * (v - S k) k^T`; computes `o = S q` followed by the
    gated output RMSNorm into `output` (`[B, 1, H, 128]` bf16). Returns `output`.

    Fusion boundary: causal conv + SiLU, Q/K L2 norm, gate/beta activation, delta recurrence,
    and gated output RMSNorm.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="small batch B=2 on indexed fp32 state pool (4-CTA cluster dispatch at 16 heads)",
            spec=dict(heads=16, batch=2, layout="indexed", pool=12, update_conv=True),
        ),
        Cell(
            why="compact-heads dispatch B=8 at 6 heads on indexed pool",
            spec=dict(heads=6, batch=8, layout="indexed", pool=16, update_conv=True),
        ),
        Cell(
            why="single-CTA cp.async dispatch B=39 at 16 heads on indexed pool",
            spec=dict(heads=16, batch=39, layout="indexed", pool=48, update_conv=True),
        ),
        Cell(
            why="dense staged decode B=16 without ssm_state_indices",
            spec=dict(heads=16, batch=16, layout="dense", pool=16, update_conv=True),
        ),
        Cell(
            why="many-heads dispatch B=64 at 16 heads without conv cache update",
            spec=dict(heads=16, batch=64, layout="indexed", pool=70, update_conv=False),
        ),
    )

    note = """
    Preconditions enforced by `kdaDecodeOp.cpp`: `apply_onorm`, `use_lower_bound`, and
    `apply_beta_sigmoid` must all be True; `H == HV` in `{1, 2, 3, 4, 6, 8, 12, 16, 24, 32,
    48, 64, 96}`; `K == V == 128`; bf16 activations/conv pools and fp32 `state` (`[slots, H, 128, 128]`)
    with 16-byte aligned slot stride (`stride(0) % 4 == 0`); when `update_conv_cache=True`,
    `conv_state_{q,k,v}` must be section views of a packed `[slots, 3*H*128, 3]` pool.

    Silent hazards guarded in `is_valid`:
    - duplicate slot indices in `ssm_state_indices` race on the same state/conv rows
    - out-of-range slot indices `< 0` or `>= state.shape[0]` access out of bounds
    """

    def __call__(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q_t: torch.Tensor,
        w_k_t: torch.Tensor,
        w_v_t: torch.Tensor,
        bias_q: torch.Tensor,
        bias_k: torch.Tensor,
        bias_v: torch.Tensor,
        conv_state_q: torch.Tensor,
        conv_state_k: torch.Tensor,
        conv_state_v: torch.Tensor,
        a_log: torch.Tensor,
        g: torch.Tensor,
        dt_bias: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        ssm_state_indices: Optional[torch.Tensor],
        state: torch.Tensor,
        apply_onorm: bool,
        update_conv_cache: bool,
        use_lower_bound: bool,
        apply_beta_sigmoid: bool,
        lower_bound: float,
        scale: float,
        onorm_eps: float,
        output: torch.Tensor,
    ) -> torch.Tensor:
        torch.ops.trtllm.kda_decode(
            x_q,
            x_k,
            x_v,
            w_q_t,
            w_k_t,
            w_v_t,
            bias_q,
            bias_k,
            bias_v,
            conv_state_q,
            conv_state_k,
            conv_state_v,
            a_log,
            g,
            dt_bias,
            beta,
            onorm_g,
            onorm_weight,
            ssm_state_indices,
            state,
            apply_onorm,
            update_conv_cache,
            use_lower_bound,
            apply_beta_sigmoid,
            lower_bound,
            scale,
            onorm_eps,
            output=output,
        )
        return output

    def reference(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q_t: torch.Tensor,
        w_k_t: torch.Tensor,
        w_v_t: torch.Tensor,
        bias_q: torch.Tensor,
        bias_k: torch.Tensor,
        bias_v: torch.Tensor,
        conv_state_q: torch.Tensor,
        conv_state_k: torch.Tensor,
        conv_state_v: torch.Tensor,
        a_log: torch.Tensor,
        g: torch.Tensor,
        dt_bias: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        ssm_state_indices: Optional[torch.Tensor],
        state: torch.Tensor,
        apply_onorm: bool,
        update_conv_cache: bool,
        use_lower_bound: bool,
        apply_beta_sigmoid: bool,
        lower_bound: float,
        scale: float,
        onorm_eps: float,
        output: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Return `(output, state, conv_state_q, conv_state_k, conv_state_v)` without mutating inputs."""
        batch, heads = x_q.shape[1], x_q.shape[2]
        rows = (
            torch.arange(batch, device=state.device)
            if ssm_state_indices is None
            else ssm_state_indices.long()
        )
        conv_rows = rows if update_conv_cache else torch.arange(batch, device=state.device)
        acts, windows = [], []
        for x, w_t, bias, conv in (
            (x_q, w_q_t, bias_q, conv_state_q),
            (x_k, w_k_t, bias_k, conv_state_k),
            (x_v, w_v_t, bias_v, conv_state_v),
        ):
            full = torch.cat([conv[conv_rows].float(), x[0].reshape(batch, -1, 1).float()], dim=-1)
            act = (full * w_t.float().t()).sum(-1) + bias.float()
            acts.append(torch.nn.functional.silu(act).reshape(batch, heads, _HEAD_DIM))
            windows.append(full[..., 1:])
        q, k, v = acts
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + _QK_NORM_EPS) * scale
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + _QK_NORM_EPS)
        rate = a_log.float().exp().reshape(heads, 1)
        gate_in = g[0].float() + dt_bias.float().reshape(heads, _HEAD_DIM)
        gate = (
            lower_bound * torch.sigmoid(rate * gate_in)
            if use_lower_bound
            else -rate * torch.nn.functional.softplus(gate_in)
        )
        b = beta[0].float().sigmoid() if apply_beta_sigmoid else beta[0].float()
        s = state[rows].float() * gate.exp().unsqueeze(-2)
        err = (v - (s * k.unsqueeze(-2)).sum(-1)) * b.unsqueeze(-1)
        s = s + err.unsqueeze(-1) * k.unsqueeze(-2)
        o = (s * q.unsqueeze(-2)).sum(-1)
        if apply_onorm:
            o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + onorm_eps)
            o = o * onorm_weight.float() * onorm_g[0].float().sigmoid()
        new_state = state.clone()
        new_state[rows] = s.to(state.dtype)
        new_convs = []
        for conv, window in zip((conv_state_q, conv_state_k, conv_state_v), windows):
            updated = conv.clone()
            if update_conv_cache:
                updated[conv_rows] = window.to(conv.dtype)
            new_convs.append(updated)
        return (o.unsqueeze(1).to(output.dtype), new_state, *new_convs)

    def is_valid(
        self,
        x_q: torch.Tensor,
        x_k: torch.Tensor,
        x_v: torch.Tensor,
        w_q_t: torch.Tensor,
        w_k_t: torch.Tensor,
        w_v_t: torch.Tensor,
        bias_q: torch.Tensor,
        bias_k: torch.Tensor,
        bias_v: torch.Tensor,
        conv_state_q: torch.Tensor,
        conv_state_k: torch.Tensor,
        conv_state_v: torch.Tensor,
        a_log: torch.Tensor,
        g: torch.Tensor,
        dt_bias: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        onorm_weight: torch.Tensor,
        ssm_state_indices: Optional[torch.Tensor],
        state: torch.Tensor,
        apply_onorm: bool,
        update_conv_cache: bool,
        use_lower_bound: bool,
        apply_beta_sigmoid: bool,
        lower_bound: float,
        scale: float,
        onorm_eps: float,
        output: torch.Tensor,
    ) -> None:
        if ssm_state_indices is not None:
            slots = ssm_state_indices.tolist()
            assert len(set(slots)) == len(slots), (
                "ssm_state_indices must name each slot once; duplicate slots race on state"
            )
            assert all(0 <= slot < state.shape[0] for slot in slots), (
                f"ssm_state_indices outside [0, {state.shape[0]})"
            )


kda_decode = KdaDecode()

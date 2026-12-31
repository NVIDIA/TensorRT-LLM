# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN replay of the cached history (MTP verify steps), with the 32-wide value tile.

The replay kernel advances a request's recurrent-state checkpoint by the tokens the last step accepted (from the
cached ``u``/``k``/``G`` history) and then computes the outputs of this step's ``T`` tokens. Its launch splits the
128-wide value dimension into tiles. For few-request decode steps (``N * HV <= 64`` head tiles, K = V = 128, the
TP4 Qwen3.5-27B shape with 12 value heads per rank) the stock launch takes one 128-wide tile per (request, head),
a grid too small to fill the GPU. This op takes a 32-wide tile instead (4x the CTAs, same arithmetic per output
element): outputs and committed states equal the 128-wide launch bitwise.

The kernel and its launch heuristics live in ``_cached_replay`` (a self-contained copy; the history/commit layout is
the one ``Qwen35HybridCacheManager`` serves).
"""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._cached_replay import fused_recurrent_gated_delta_rule_cached_replay_update

REPLAY_VALUE_TILE = 32


def _cell(why: str, n: int, t: int) -> Cell:
    return Cell(why=why, spec=dict(n=n, t=t, h=4, hv=12, k=128, v=128, hist=16))


class CachedReplay(OpWrapper):
    """GDN cached replay update: ``q``/``k`` ``[N, T, H, 128]``, ``v`` ``[N, T, HV, 128]``, gates ``g``/``beta``
    ``[N, T, HV]``; returns the output ``[N, T, HV, 128]`` and commits the checkpoint in ``ssm_states``.
    ``replay_value_tile`` is 32 (the tuned tile for few-request steps) or ``None`` (the stock launch)."""

    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        _cell("one request, MTP-3 verify (T=4)", 1, 4),
        _cell("four requests, MTP-3 verify", 4, 4),
        _cell("five requests, last few-request row (60 head tiles)", 5, 4),
        _cell("one request, T=2", 1, 2),
        _cell("two requests, DFlash-7 verify (T=8)", 2, 8),
    )

    note = """
    Metadata consumed: the replay history (`old_u`, `old_k`, `old_G`), `cache_buf_idx`, `prev_num_accepted_tokens`,
    `state_indices` from the cache manager.

    Preconditions: K = V = 128, T <= 8, history_size >= T. The 32-wide tile applies when `N * HV <= 64` and the
    state is not the tuned bf16 4:1 mapping; otherwise the launch is the stock one and the argument has no effect.

    Numerics: the tile only changes how work is split; every output element and committed state is bitwise equal to
    the stock launch's.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        old_u: torch.Tensor,
        old_k: torch.Tensor,
        old_G: torch.Tensor,
        cache_buf_idx: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
        history_size: int,
        replay_value_tile: Optional[int] = None,
        **launch_kwargs,
    ) -> torch.Tensor:
        return fused_recurrent_gated_delta_rule_cached_replay_update(
            q,
            k,
            v,
            g,
            beta,
            ssm_states,
            state_indices,
            old_u,
            old_k,
            old_G,
            None,
            cache_buf_idx,
            prev_num_accepted_tokens,
            history_size,
            replay_value_tile=replay_value_tile,
            **launch_kwargs,
        )

    def reference(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        ssm_states: torch.Tensor,
        state_indices: torch.Tensor,
        old_u: torch.Tensor,
        old_k: torch.Tensor,
        old_G: torch.Tensor,
        cache_buf_idx: torch.Tensor,
        prev_num_accepted_tokens: torch.Tensor,
        history_size: int,
        replay_value_tile: Optional[int] = None,
        *,
        scale: Optional[float] = None,
        use_qk_l2norm_in_kernel: bool = False,
        replay_indices: Optional[torch.Tensor] = None,
        **launch_kwargs,
    ) -> torch.Tensor:
        """Plain PyTorch in fp64, independent of the fused kernel. Per request: the state at the current position is
        the checkpoint decayed by the history's total gate plus the history's rank-one updates
        (``exp(G_last - G_j) * u_j k_j^T``); the ``T`` new tokens then run the gated delta rule recurrence from it.
        Like `__call__` it writes the new updates, keys and cumulative gates into the history (a step that overflows
        ``history_size`` starts the other buffer and commits the replayed state into ``ssm_states``) and returns
        the output. The caller passes the same copies it gave `__call__`. ``replay_value_tile`` and the launch
        keywords do not change the result and are ignored, except ``A_log`` and ``dt_bias``: with them ``g`` and
        ``beta`` are the raw projections and the reference applies the gating itself."""
        A_log, dt_bias = launch_kwargs.get("A_log"), launch_kwargs.get("dt_bias")
        N, T, H, K = k.shape
        HV, V = v.shape[2], v.shape[3]
        group = HV // H
        scale = K**-0.5 if scale is None else scale
        replay = state_indices if replay_indices is None else replay_indices
        out = torch.zeros(N, T, HV, V, dtype=torch.float64, device=q.device)
        for n in range(N):
            slot = int(state_indices[n])
            if slot < 0:
                continue
            r = int(replay[n])
            pnat = int(prev_num_accepted_tokens[r])
            buf = int(cache_buf_idx[r])
            is_write = pnat + T > history_size
            w_buf, w_off = (1 - buf, 0) if is_write else (buf, pnat)
            # The kernel rounds the normalized keys and scaled queries to the input dtype; the history keeps them.
            if use_qk_l2norm_in_kernel:
                kn = k[n].float() * (k[n].float().pow(2).sum(-1, keepdim=True) + 1e-6).rsqrt()
                qn = (
                    q[n].float()
                    * (q[n].float().pow(2).sum(-1, keepdim=True) + 1e-6).rsqrt()
                    * scale
                )
            else:
                kn, qn = k[n].float(), q[n].float() * scale
            kn, qn = kn.to(k.dtype), qn.to(q.dtype)
            kt_all = kn.double().repeat_interleave(group, dim=1)  # [T, HV, K]
            qt_all = qn.double().repeat_interleave(group, dim=1)
            gates, betas, vals = g[n].double(), beta[n].double(), v[n].double()
            if (
                A_log is not None
            ):  # raw projections: g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
                gates = -A_log.double().exp() * torch.nn.functional.softplus(
                    gates + dt_bias.double()
                )
                betas = betas.sigmoid()

            hist_G = old_G[r, buf, :, :pnat].double()  # [HV, pnat]
            g_start = (
                hist_G[:, pnat - 1]
                if pnat > 0
                else torch.zeros(HV, dtype=torch.float64, device=q.device)
            )
            state = ssm_states[slot].double() * g_start.exp()[:, None, None]  # [HV, V, K]
            if pnat > 0:
                hist_u = old_u[r, buf, :pnat].double()  # [pnat, HV, V]
                hist_k = (
                    old_k[r, buf, :pnat].double().repeat_interleave(group, dim=1)
                )  # [pnat, HV, K]
                decay = (g_start[:, None] - hist_G).exp()  # [HV, pnat]
                state = state + torch.einsum("hj,jhv,jhk->hvk", decay, hist_u, hist_k)
            replayed = state.clone()

            updates = torch.empty(T, HV, V, dtype=torch.float64, device=q.device)
            for t in range(T):
                state = state * gates[t].exp()[:, None, None]
                kt = kt_all[t]
                update = betas[t][:, None] * (vals[t] - torch.einsum("hvk,hk->hv", state, kt))
                state = state + update[:, :, None] * kt[:, None, :]
                out[n, t] = torch.einsum("hvk,hk->hv", state, qt_all[t])
                updates[t] = update
            local_G = gates.cumsum(0).t()  # [HV, T]
            old_u[r, w_buf, w_off : w_off + T] = updates.to(old_u.dtype)
            old_k[r, w_buf, w_off : w_off + T] = kn.to(old_k.dtype)
            old_G[r, w_buf, :, w_off : w_off + T] = (
                local_G if is_write else g_start[:, None] + local_G
            ).to(old_G.dtype)
            if is_write:
                ssm_states[slot] = replayed.to(ssm_states.dtype)
        return out.to(q.dtype)

    def is_valid(
        self,
        q,
        k,
        v,
        g,
        beta,
        ssm_states,
        state_indices=None,
        old_u=None,
        old_k=None,
        old_G=None,
        cache_buf_idx=None,
        prev_num_accepted_tokens=None,
        history_size=None,
        replay_value_tile=None,
        **kw,
    ) -> None:
        assert q.shape[-1] == 128 and v.shape[-1] == 128, (
            "the value tile is certified for K = V = 128"
        )
        assert replay_value_tile in (None, REPLAY_VALUE_TILE), (
            "replay_value_tile must be 32 or None"
        )


cached_replay = CachedReplay()

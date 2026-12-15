# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""fp64 token-by-token gated-delta-rule recurrence (the reference for the prefill and decode ops)."""

import torch


def gdn_recurrence_reference(q, k, v, a, b, A_log, dt_bias, state, use_qk_l2norm, scale=None):
    """One sequence. ``q/k`` ``[T, H, K]``, ``v`` ``[T, HV, V]``, ``a/b`` ``[T, HV]``, ``state``
    ``[HV, V, K]`` (fp64, copied).
    Returns ``(out [T, HV, V] fp64, final_state [HV, V, K] fp64)``."""
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    scale = K**-0.5 if scale is None else scale
    q, k, v = q.double(), k.double(), v.double()
    if use_qk_l2norm:
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    g = -A_log.double().exp() * torch.nn.functional.softplus(
        a.double() + dt_bias.double()
    )  # [T, HV]
    beta = torch.sigmoid(b.double())
    h = state.double().clone()  # [HV, V, K]
    out = torch.empty(T, HV, V, dtype=torch.float64, device=q.device)
    rep = HV // H
    for t in range(T):
        kt = k[t].repeat_interleave(rep, 0)  # [HV, K]
        qt = q[t].repeat_interleave(rep, 0) * scale
        h = h * torch.exp(g[t])[:, None, None]
        vt = v[t] - torch.einsum("hvk,hk->hv", h, kt)
        vt = vt * beta[t][:, None]
        h = h + vt[:, :, None] * kt[:, None, :]
        out[t] = torch.einsum("hvk,hk->hv", h, qt)
    return out, h

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN recurrent update for decode rows (and short verify blocks without the replay history): fp32 state pool.

Call signature::

    gdn_decode(A_log, a, dt_bias, q, k, v, b, state_pool, state_indices, use_qk_l2norm=True) -> out

``q/k`` ``[N, T, H, K]``, ``v`` ``[N, T, HV, V]`` (token-major column views allowed), ``a/b`` ``[N,
T, HV]`` raw (pre-gate)
projections, ``A_log/dt_bias`` ``[HV]``, ``state_pool`` ``[slots, HV, V, K]`` (K innermost),
``state_indices`` int ``[N]``
(a negative index skips the row). The state slots are updated in place; returns ``out [N, T, HV, V]``.
With ``output`` (a contiguous ``[N * T, HV, V]`` or ``[N, T, HV, V]`` tensor) the kernel writes into it and the
return value is a view of it.
Per-rank TP4 shape: H = 4 key heads, HV = 12 value heads, K = V = 128.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._gdn_decode_kernel import fused_sigmoid_gating_delta_rule_update
from ._gdn_reference import gdn_recurrence_reference


class GdnDecode(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(why="decode 1 request", spec=dict(n=1, t=1, h=4, hv=12, k=128, v=128)),
        Cell(why="decode 8 requests", spec=dict(n=8, t=1, h=4, hv=12, k=128, v=128)),
        Cell(why="decode 33 requests", spec=dict(n=33, t=1, h=4, hv=12, k=128, v=128)),
        Cell(
            why="MTP-3 verify block without replay history (T=4)",
            spec=dict(n=2, t=4, h=4, hv=12, k=128, v=128),
        ),
    )

    note = """
    Metadata consumed: `state_indices` (cache-manager slots). Preconditions: K = V = 128 (BK = 128, 32-wide value
    tile), pool `[slots, HV, V, K]` with K innermost, distinct live slots.
    Numerics: fp32 state; outputs within the default bf16 band of the fp64 reference, state within fp32 band.
    """

    def __call__(
        self,
        A_log,
        a,
        dt_bias,
        q,
        k,
        v,
        b,
        state_pool,
        state_indices,
        use_qk_l2norm: bool = True,
        output=None,
    ):
        N, T = q.shape[:2]
        cu = torch.arange(0, (N + 1) * T, T, dtype=torch.int32, device=q.device)
        out = fused_sigmoid_gating_delta_rule_update(
            A_log,
            a.reshape(1, N * T, -1),
            dt_bias,
            1.0,
            20.0,
            q.reshape(1, N * T, *q.shape[2:]),
            k.reshape(1, N * T, *k.shape[2:]),
            v.reshape(1, N * T, *v.shape[2:]),
            b.reshape(1, N * T, -1),
            state_pool,
            state_indices.to(torch.int32),
            use_qk_l2norm_in_kernel=use_qk_l2norm,
            cu_seqlens=cu,
            output=None if output is None else output.reshape(1, N * T, *output.shape[-2:]),
        )
        return out.reshape(N, T, *out.shape[2:])

    def reference(
        self,
        A_log,
        a,
        dt_bias,
        q,
        k,
        v,
        b,
        state_pool,
        state_indices,
        use_qk_l2norm: bool = True,
        output=None,
    ):
        """`(out fp64 [N, T, HV, V], state_pool fp64 after)`; mutates nothing."""
        pool = state_pool.double().clone()
        outs = []
        for n, slot in enumerate(state_indices.tolist()):
            st = pool[slot] if slot >= 0 else torch.zeros_like(pool[0])
            o, fin = gdn_recurrence_reference(
                q[n], k[n], v[n], a[n], b[n], A_log, dt_bias, st, use_qk_l2norm
            )
            outs.append(o)
            if slot >= 0:
                pool[slot] = fin
        return torch.stack(outs), pool

    def is_valid(
        self,
        A_log,
        a,
        dt_bias,
        q,
        k,
        v,
        b,
        state_pool,
        state_indices,
        use_qk_l2norm: bool = True,
        output=None,
    ) -> None:
        assert q.shape[-1] == 128 and v.shape[-1] == 128, "certified for K = V = 128"
        live = [s for s in state_indices.tolist() if s >= 0]
        assert len(set(live)) == len(live), "two rows naming one state slot race"
        assert all(s < state_pool.shape[0] for s in live)


gdn_decode = GdnDecode()

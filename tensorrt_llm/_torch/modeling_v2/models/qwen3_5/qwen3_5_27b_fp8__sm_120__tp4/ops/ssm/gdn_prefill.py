# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN chunked prefill (varlen) over packed context tokens, with state read from / written to a slot pool.

Call signature::

    gdn_prefill(A_log, a, dt_bias, q, k, v, b, state_pool, state_indices, cu_seqlens, use_qk_l2norm=True) -> out

``q/k`` ``[1, T, H, K]``, ``v`` ``[1, T, HV, V]``, ``a/b`` ``[1, T, HV]`` raw projections,
``state_pool`` ``[slots, HV, V, K]``
fp32 (K innermost), ``state_indices`` int32 ``[N]``, ``cu_seqlens`` int64 ``[N+1]``. A sequence
starting from nothing must
have its slot zeroed by the caller; every sequence's final state is written back to its slot in place. Returns
``out [1, T, HV, V]`` in the input dtype. Chunk size 64 (the FLA chunked algorithm, Triton). With ``output`` (a
contiguous ``[1, T, HV, V]`` tensor of the input dtype) the kernel writes into it and returns it.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._fla.chunk import chunk_gated_delta_rule
from ._gdn_gating import gdn_gating
from ._gdn_reference import gdn_recurrence_reference


class GdnPrefill(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one 100-token context, zero state",
            spec=dict(seqlens=(100,), h=4, hv=12, k=128, v=128),
        ),
        Cell(
            why="three contexts of mixed length",
            spec=dict(seqlens=(70, 1, 130), h=4, hv=12, k=128, v=128),
        ),
        Cell(why="one 1024-token chunk", spec=dict(seqlens=(1024,), h=4, hv=12, k=128, v=128)),
        Cell(
            why="chunk continuing a prior state",
            spec=dict(seqlens=(96,), h=4, hv=12, k=128, v=128, prior=True),
        ),
    )

    note = """
    Metadata consumed: `cu_seqlens`, `state_indices` (the step's context rows). Preconditions: K = V = 128, fp32 pool,
    distinct slots, batch dimension 1 (varlen).
    Numerics: fp32 accumulation; outputs within the bf16 default band of the fp64 recurrence, states within an fp32
    band (the chunked algorithm reassociates the sum).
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
        cu_seqlens,
        use_qk_l2norm: bool = True,
        output=None,
    ):
        g = gdn_gating(A_log, a[0], dt_bias).unsqueeze(0)
        beta = torch.sigmoid(b.float())
        out, _ = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state_pool,
            initial_state_indices=state_indices,
            inplace_indexed_state_update=True,
            # The indexed kernel updates the pool in place; gathering the slots back would copy them for nothing.
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
            output=output,
        )
        return out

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
        cu_seqlens,
        use_qk_l2norm: bool = True,
        output=None,
    ):
        """`(out fp64 [1, T, HV, V], state_pool fp64 after)`; mutates nothing."""
        pool = state_pool.double().clone()
        outs = []
        cs = cu_seqlens.tolist()
        for n, (s, e) in enumerate(zip(cs[:-1], cs[1:])):
            slot = int(state_indices[n])
            o, fin = gdn_recurrence_reference(
                q[0, s:e],
                k[0, s:e],
                v[0, s:e],
                a[0, s:e],
                b[0, s:e],
                A_log,
                dt_bias,
                pool[slot],
                use_qk_l2norm,
            )
            outs.append(o)
            pool[slot] = fin
        return torch.cat(outs).unsqueeze(0), pool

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
        cu_seqlens,
        use_qk_l2norm: bool = True,
        output=None,
    ) -> None:
        assert q.shape[0] == 1 and q.shape[-1] == 128 and v.shape[-1] == 128
        assert state_pool.dtype == torch.float32
        slots = state_indices.tolist()
        assert len(set(slots)) == len(slots), "two sequences naming one state slot race"


gdn_prefill = GdnPrefill()

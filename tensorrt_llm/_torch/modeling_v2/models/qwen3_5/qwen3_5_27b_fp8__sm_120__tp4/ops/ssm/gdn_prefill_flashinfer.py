# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN chunked prefill (varlen) on FlashInfer's kernel, with the state read from and written to a slot pool.

Call signature::

    gdn_prefill_flashinfer(q, k, v, alpha, beta, state_pool, state_indices, cu_seqlens,
                           state_workspace=None, cu_seqlens_cpu=None) -> out

The operands are the outputs of `gdn_post_conv`: ``q/k`` ``[1, T, H, K]`` already L2-normalized, ``v``
``[1, T, HV, V]``, ``alpha = exp(g)`` and ``beta`` ``[1, T, HV]`` fp32. ``state_pool`` ``[slots, HV, V, K]`` fp32,
``state_indices`` int32 or int64 ``[N]``, ``cu_seqlens`` ``[N+1]``. A sequence starting from nothing must have its slot
zeroed by the caller; every sequence's final state is written back to its slot. Returns ``out [1, T, HV, V]``.
With ``output`` (contiguous, ``[T, HV, V]`` or ``[1, T, HV, V]``) the kernel writes there and
the result is a view of it.
The call follows the Modeling V1 FlashInfer prefill adapter on SM120 (`modules/fla/flashinfer_chunk.py`):

1. The slots named by `state_indices` are gathered into a packed fp32 buffer. `flashinfer.chunk_gated_delta_rule`
   runs with `use_cp="auto"` and writes the final states to a second packed buffer. The final states are scattered
   back into the same slots. The two buffers are slices of `state_workspace` when it is given.
2. A batch with more sequences than the workspace holds runs in consecutive groups of equal size (it needs
   `cu_seqlens_cpu`, the host copy of `cu_seqlens`, so no device read is needed).

FlashInfer is imported at the first call, so importing this file needs no FlashInfer.
"""

from __future__ import annotations

import math

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modules.fla.fused_state_io import (
    cast_scatter_fp32_vk_to_vk,
    gather_cast_vk_to_fp32_vk,
)

#: Upper bound for each of the two state buffers of the workspace. Only context sequences use them, so the size
#: does not grow with the engine's batch size.
PREFILL_STATE_WORKSPACE_BYTES = 32 * 2**20


def state_workspace_capacity(
    state_shape: tuple[int, ...], max_sequences: int, max_tokens: int
) -> int:
    """Sequences the state workspace holds for one pool shape (the shape without the slot dimension): the engine's
    sequence limit, capped by its token limit and by `PREFILL_STATE_WORKSPACE_BYTES`, and at least 1."""
    state_bytes = math.prod(state_shape) * torch.float32.itemsize
    return min(max_sequences, max_tokens, max(1, PREFILL_STATE_WORKSPACE_BYTES // state_bytes))


def make_state_workspace(
    state_shape: tuple[int, ...], device: torch.device, capacity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The (input, output) fp32 state buffers `[capacity, HV, V, K]`."""
    state_in = torch.empty((capacity, *state_shape), dtype=torch.float32, device=device)
    return state_in, torch.empty_like(state_in)


def _aligned_rows(tensor: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Rows `[start, end)` of `tensor`, copied when the view is not 16-byte aligned (FlashInfer needs it)."""
    rows = tensor[start:end]
    return rows if rows.data_ptr() % 16 == 0 else rows.clone()


class GdnPrefillFlashinfer(OpWrapper):
    ARCHS = frozenset({Arch.SM_120})

    # spec: seqlens, h, hv, k, v (the TP4 geometry); prior (the pool holds a state); workspace (the capacity of
    # the state workspace in sequences: the batch runs in groups when it holds fewer than the batch).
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
        Cell(
            why="two contexts staged through a workspace that holds both",
            spec=dict(seqlens=(70, 130), h=4, hv=12, k=128, v=128, prior=True, workspace=2),
        ),
        Cell(
            why="five contexts through a workspace of two: three groups",
            spec=dict(
                seqlens=(70, 1, 130, 33, 64), h=4, hv=12, k=128, v=128, prior=True, workspace=2
            ),
        ),
    )

    note = """
    Metadata consumed: `cu_seqlens`, `state_indices` (the step's context rows), and with a workspace smaller than
    the batch `cu_seqlens_cpu`. Preconditions: K = V = 128, bf16 q/k/v with q and k normalized by the caller, fp32
    alpha and beta, fp32 pool, distinct slots, batch dimension 1 (varlen), slot indices int32 or int64.
    Numerics: fp32 state; the kernel works on bf16 operands in 64-token chunks. Outputs are within the bf16 default
    band of the fp64 recurrence and the final states within an fp32 band. A sequence starting from nothing must have
    its slot zeroed by the caller. FlashInfer keeps one workspace per device, so two streams must not run this op at
    the same time.
    """

    def __call__(
        self,
        q,
        k,
        v,
        alpha,
        beta,
        state_pool,
        state_indices,
        cu_seqlens,
        state_workspace=None,
        cu_seqlens_cpu=None,
        output=None,
    ):
        import flashinfer

        # q, k and v are contiguous already; FlashInfer reads contiguous tiles.
        q3, k3, v3 = q.squeeze(0).contiguous(), k.squeeze(0).contiguous(), v.squeeze(0).contiguous()
        g2 = alpha.squeeze(0)
        g2 = g2 if g2.is_contiguous() else g2.contiguous()
        beta2 = beta.squeeze(0).to(torch.float32)

        total = q3.shape[0]
        if output is None:
            output = q3.new_empty(total, max(q3.shape[1], v3.shape[1]), q3.shape[2])
        else:
            output = output.view(
                total, *output.shape[-2:]
            )  # a view of the caller's rows, never a copy
        num_seqs = cu_seqlens.shape[0] - 1
        if state_workspace is None or num_seqs <= state_workspace[0].shape[0]:
            groups = [(0, num_seqs, 0, total)]
        else:
            capacity = state_workspace[0].shape[0]
            num_groups = -(-num_seqs // capacity)
            size, extra = divmod(num_seqs, num_groups)
            bounds = [0]
            for group in range(num_groups):
                bounds.append(bounds[-1] + size + (group < extra))
            offsets = cu_seqlens_cpu.tolist()
            groups = [(lo, hi, offsets[lo], offsets[hi]) for lo, hi in zip(bounds[:-1], bounds[1:])]

        for seq_lo, seq_hi, tok_lo, tok_hi in groups:
            group_seqs = seq_hi - seq_lo
            if len(groups) == 1:
                group_indices, group_cu = state_indices, cu_seqlens
            else:
                group_indices = state_indices[seq_lo:seq_hi]
                group_cu = cu_seqlens[seq_lo : seq_hi + 1] - tok_lo
            initial = gather_cast_vk_to_fp32_vk(
                state_pool,
                group_indices,
                out_dtype=torch.float32,
                output=state_workspace[0][:group_seqs] if state_workspace is not None else None,
            )
            final = (
                state_workspace[1][:group_seqs]
                if state_workspace is not None
                else q3.new_empty(group_seqs, *state_pool.shape[1:], dtype=torch.float32)
            )
            flashinfer.chunk_gated_delta_rule(
                q=q3[tok_lo:tok_hi],
                k=k3[tok_lo:tok_hi],
                v=v3[tok_lo:tok_hi],
                g=_aligned_rows(g2, tok_lo, tok_hi),
                beta=_aligned_rows(beta2, tok_lo, tok_hi),
                scale=None,
                initial_state=initial,
                cu_seqlens=group_cu,
                use_qk_l2norm_in_kernel=False,  # q and k are already normalized
                use_cp="auto",
                output=output[tok_lo:tok_hi],
                output_final_state=True,
                output_state=final,
            )
            cast_scatter_fp32_vk_to_vk(final, state_pool, group_indices)
        return output.unsqueeze(0)

    def reference(
        self,
        q,
        k,
        v,
        alpha,
        beta,
        state_pool,
        state_indices,
        cu_seqlens,
        state_workspace=None,
        cu_seqlens_cpu=None,
        output=None,
    ):
        """`(out fp64 [1, T, HV, V], state_pool fp64 after)`; mutates nothing. A token-by-token recurrence in fp64
        on the given (normalized) q and k, `scale = K ** -0.5`. The workspace changes where the states are staged,
        not the result."""
        dt = torch.float64
        pool = state_pool.double().clone()
        scale = q.shape[-1] ** -0.5
        rep = v.shape[2] // q.shape[2]
        outs = []
        bounds = cu_seqlens.tolist()
        for n, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            slot = int(state_indices[n])
            h = pool[slot]
            for t in range(start, end):
                kt = k[0, t].to(dt).repeat_interleave(rep, 0)
                qt = q[0, t].to(dt).repeat_interleave(rep, 0) * scale
                h = h * alpha[0, t].to(dt)[:, None, None]
                u = (v[0, t].to(dt) - torch.einsum("hvk,hk->hv", h, kt)) * beta[0, t].to(dt)[
                    :, None
                ]
                h = h + u[:, :, None] * kt[:, None, :]
                outs.append(torch.einsum("hvk,hk->hv", h, qt))
            pool[slot] = h
        return torch.stack(outs).unsqueeze(0), pool

    def is_valid(
        self,
        q,
        k,
        v,
        alpha,
        beta,
        state_pool,
        state_indices,
        cu_seqlens,
        state_workspace=None,
        cu_seqlens_cpu=None,
        output=None,
    ) -> None:
        assert q.shape[0] == 1 and q.shape[-1] == 128 and v.shape[-1] == 128
        assert q.dtype == torch.bfloat16 and k.dtype == q.dtype and v.dtype == q.dtype
        assert alpha.dtype == torch.float32
        assert state_pool.dtype == torch.float32
        assert state_indices.dtype in (torch.int32, torch.int64)
        slots = state_indices.tolist()
        assert len(set(slots)) == len(slots), "two sequences naming one state slot race"
        if state_workspace is not None:
            assert state_workspace[0].shape == state_workspace[1].shape
            assert state_workspace[0].shape[1:] == state_pool.shape[1:]
            assert state_workspace[0].dtype == torch.float32
            if cu_seqlens.shape[0] - 1 > state_workspace[0].shape[0]:
                assert cu_seqlens_cpu is not None and cu_seqlens_cpu.shape == cu_seqlens.shape, (
                    "a batch larger than the workspace needs the host copy of cu_seqlens"
                )


gdn_prefill_flashinfer = GdnPrefillFlashinfer()

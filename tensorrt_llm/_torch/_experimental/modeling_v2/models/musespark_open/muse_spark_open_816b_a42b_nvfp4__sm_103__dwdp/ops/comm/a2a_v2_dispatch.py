# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One rank's part of a decode-sized MoE dispatch over the one-sided NVLink workspace, in one kernel.

The stock fence protocol runs three kernels per dispatch (prepare, dispatch with global
send-counter atomics, last-CTA election and a ``fence.release.sys``, then a separate sanitize
kernel). This one (``a2a_v2.cuh``, ``v2ll_dispatch_kernel`` / ``v2_dispatch_kernel``) is a single
kernel of ``runtime_max_tokens_per_rank`` CTAs on every rank: every CTA recomputes the routing of
all local tokens in shared memory (target ranks de-duplicated per token exactly as the stock
``route_dispatch_token``; the send slot of a token is the number of earlier tokens to the same
target, i.e. token order -- deterministic, no atomics), writes the combine's
``topk_target_ranks`` / ``topk_send_indices``, sends its token's payload row to each target as LL
words (8 payload bytes + the round's epoch per 16-B store, no sender fence) into the target's sync
region, then receives slot ``c`` of every source into the standard receive layout of the
workspace and sanitizes the expert ids of a slot the source left empty (the stock sanitize
kernel's job). Same workspace buffers and layouts as the stock kernels; the round's epoch is a
word of the separate symmetric sync region that the kernels themselves advance.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper


def target_ranks(
    token_selected_slots: torch.Tensor, num_experts: int, ep_size: int
) -> torch.Tensor:
    """The rank owning each selected expert: contiguous ownership, the first ``num_experts % ep``
    ranks one expert more (the kernels' ``v2_target_rank``)."""
    base, rem = divmod(num_experts, ep_size)
    slots = token_selected_slots.long()
    if rem == 0:
        return slots // base
    split = rem * (base + 1)
    return torch.where(slots < split, slots // (base + 1), rem + (slots - split) // base)


class A2AV2Dispatch(OpWrapper):
    """This rank's dispatch of one decode-sized round (the v2 protocol), written into ``workspace``.

    Every rank of the EP group calls it in the same round with the same
    ``runtime_max_tokens_per_rank``; it returns when this rank holds every source's rows for its
    experts. Writes, on this rank: the receive region of payload ``p`` at ``payload_offsets[p]``
    (``[ep_size, runtime_max_tokens_per_rank, row]``, source-major, slot ``j`` of source ``s`` the
    ``j``-th of ``s``'s tokens routed here, in token order), the expert ids of every empty slot set
    to ``invalid_token_expert_id``, and the combine's ``topk_target_ranks`` / ``topk_send_indices``
    at their workspace offsets; on every target: its sync region's LL rows and headers.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # The dep8 caller sends the flat MoE chain's four payloads (NVFP4 rows 2,048 B, their block
    # scales 256 B, the top-8 ids 32 B, the BF16 routing scales 16 B: 2,352 B per token) at every
    # decode batch size 1..32 and at the prefill-graph buckets up to 128 tokens per rank (the
    # envelope's edge). Routing is what moves the bytes: the cells span uniform routing, every
    # token to one rank, and uneven counts with zero-token ranks.
    CELLS: tuple[Cell, ...] = (
        Cell(why="decode, one token per rank", spec=dict(tokens=1, routing="uniform")),
        Cell(
            why="decode batch 32 per rank (the served decode graph)",
            spec=dict(tokens=32, routing="uniform"),
        ),
        Cell(
            why="the envelope's edge: 128 tokens per rank", spec=dict(tokens=128, routing="uniform")
        ),
        Cell(
            why="every token's 8 experts on one rank (the hot-rank receive, 1 row per token)",
            spec=dict(tokens=32, routing="one_rank"),
        ),
        Cell(
            why="uneven counts with zero-token ranks (the scheduler pads, the kernel sees L < rmax and L = 0)",
            spec=dict(tokens="uneven", routing="uniform"),
        ),
    )

    note = """
    Collective: every rank of the group must launch it in the same round, with the same
    runtime_max_tokens_per_rank, else the receive waits spin until the timeout trap. The round's
    combine must be ``a2a_v2_combine``: it reads the epoch this kernel advanced. A dispatch whose
    combine never runs is abandoned with the transport's epoch resync on every rank.

    The fence-protocol variant (``ll=False``: plain rows, one ``fence.acq_rel.sys`` per CTA and a
    per-(source, slot) flag) is the same contract; the target ships the LL rows (measured faster).
    Rows above 4,096 payload bytes do not fit an LL row and are refused by the LL launch; the dep8
    BF16-expert layers (8,240 B rows) stay on the stock kernels unless the gen lever ``a2a_bf16_rows``
    sends them through the fence variant (no row limit: plain rows into the workspace).
    """

    def __call__(
        self,
        token_selected_slots: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        workspace: torch.Tensor,
        sync: torch.Tensor,
        payload_offsets: Sequence[int],
        topk_target_offset: int,
        topk_send_offset: int,
        ep_rank: int,
        ep_size: int,
        num_experts: int,
        runtime_max_tokens_per_rank: int,
        expert_id_payload_index: int,
        invalid_token_expert_id: int,
        timeout_cycles: int,
        ll: bool = True,
        real_rows: Optional[torch.Tensor] = None,
    ) -> None:
        """``workspace`` / ``sync`` are the symmetric MNNVL views ``[ep_size, bytes]`` (row ``r`` is rank ``r``'s
        memory); ``payloads`` are this rank's ``[L, row]`` rows, 16-B aligned and contiguous; ``timeout_cycles`` is the
        spin budget before the kernel traps. ``real_rows`` (gen lever ``gen_pad_route``; None: off) is a device int32
        word read at run time: the rows at and past it (CUDA-graph padding, a suffix of the ``L`` rows) route nowhere --
        no payload is sent for them, their combine rows are zero."""
        from ._a2a import library

        v2 = library.a2a_v2()
        a = v2.DispatchArgs()
        a.experts = token_selected_slots.data_ptr()
        begin = [0]
        for i, payload in enumerate(payloads):
            nbytes = payload.shape[1] * payload.element_size()
            a.src[i] = payload.data_ptr()
            a.bytes[i] = nbytes
            a.recv_off[i] = int(payload_offsets[i])
            begin.append(begin[-1] + nbytes // 16)
        for i in range(5):
            a.vec_begin[i] = begin[min(i, len(payloads))]
        a.ws0, a.ws_stride = workspace.data_ptr(), workspace.stride(0)
        a.sy0, a.sy_stride = sync.data_ptr(), sync.stride(0)
        a.off_topk_target, a.off_topk_send = int(topk_target_offset), int(topk_send_offset)
        a.np, a.ep, a.me = len(payloads), int(ep_size), int(ep_rank)
        a.L, a.rmax = int(token_selected_slots.shape[0]), int(runtime_max_tokens_per_rank)
        a.ep_base, a.ep_rem = divmod(int(num_experts), int(ep_size))
        a.expert_payload, a.invalid_id = int(expert_id_payload_index), int(invalid_token_expert_id)
        a.timeout = int(timeout_cycles)
        a.stamps = 0
        a.real_rows = 0 if real_rows is None else real_rows.data_ptr()
        rc = v2.lib.dep8_a2a_v2_dispatch(
            v2.ctypes.byref(a), 1 if ll else 0, torch.cuda.current_stream().cuda_stream
        )
        if rc != 0:
            raise RuntimeError(
                f"a2a_v2_dispatch: launch failed (rc={rc}; < 0: outside the kernel's envelope)"
            )

    def reference(
        self,
        per_rank_slots: Sequence[torch.Tensor],
        per_rank_payloads: Sequence[Sequence[torch.Tensor]],
        ep_size: int,
        num_experts: int,
        runtime_max_tokens_per_rank: int,
        expert_id_payload_index: int,
        invalid_token_expert_id: int,
        per_rank_real_rows: Optional[Sequence[int]] = None,
    ) -> Dict[str, List[Any]]:
        """What every rank holds after the round, from the group's inputs in rank order.

        The documented exception to mirroring ``__call__`` (a collective): it takes every rank's
        ids and payloads. Returns, per receiving rank ``r``: ``recv[r][p]`` (``[ep, rmax, cols]`` in
        payload ``p``'s dtype; rows of empty slots zero except the sanitized ids) and
        ``valid[r]`` (``[ep, rmax]`` bool, the slots a source filled); per source rank ``s``:
        ``topk_target[s]`` / ``topk_send[s]`` (``[L_s, 8]`` int32, -1 for a repeated target).
        Slots are in token order, which is what this kernel writes (the stock kernel's slot order
        is its atomics' order, so its receive layout equals this one only as a set per source).
        ``per_rank_real_rows`` (``gen_pad_route``): source ``s``'s rows at and past ``per_rank_real_rows[s]`` route
        nowhere (their ``topk_target`` / ``topk_send`` stay -1).
        """
        rmax = int(runtime_max_tokens_per_rank)
        first = per_rank_payloads[0]
        recv = [
            [torch.zeros((ep_size, rmax, p.shape[1]), dtype=p.dtype) for p in first]
            for _ in range(ep_size)
        ]
        valid = [torch.zeros((ep_size, rmax), dtype=torch.bool) for _ in range(ep_size)]
        for r in range(ep_size):
            recv[r][expert_id_payload_index].fill_(int(invalid_token_expert_id))
        topk_target, topk_send = [], []
        for s in range(ep_size):
            slots = per_rank_slots[s].cpu()
            payloads = [p.cpu() for p in per_rank_payloads[s]]
            targets = target_ranks(slots, num_experts, ep_size)
            count = [0] * ep_size
            tt = torch.full(slots.shape, -1, dtype=torch.int32)
            ts = torch.full(slots.shape, -1, dtype=torch.int32)
            routed = (
                slots.shape[0]
                if per_rank_real_rows is None
                else max(0, min(slots.shape[0], int(per_rank_real_rows[s])))
            )
            for t in range(routed):
                seen = []
                for k in range(slots.shape[1]):
                    r = int(targets[t, k])
                    if r in seen:
                        continue
                    seen.append(r)
                    tt[t, k] = r
                    ts[t, k] = count[r]
                    for p, payload in enumerate(payloads):
                        recv[r][p][s, count[r]] = payload[t]
                    valid[r][s, count[r]] = True
                    count[r] += 1
            topk_target.append(tt)
            topk_send.append(ts)
        return dict(recv=recv, valid=valid, topk_target=topk_target, topk_send=topk_send)

    def is_valid(
        self,
        token_selected_slots: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        workspace: torch.Tensor,
        sync: torch.Tensor,
        payload_offsets: Sequence[int],
        topk_target_offset: int,
        topk_send_offset: int,
        ep_rank: int,
        ep_size: int,
        num_experts: int,
        runtime_max_tokens_per_rank: int,
        expert_id_payload_index: int,
        invalid_token_expert_id: int,
        timeout_cycles: int,
        ll: bool = True,
        real_rows: Optional[torch.Tensor] = None,
    ) -> None:
        # Each guard is an input the launch accepts and the kernel answers wrongly (it reads or
        # writes memory it was not given); what the launch refuses loudly is not restated.
        from ._a2a import library

        assert payloads[expert_id_payload_index] is token_selected_slots, (
            "the expert-id payload must be token_selected_slots itself: the kernel routes from the "
            "ids it is given and sanitizes payload expert_id_payload_index, so another tensor there "
            "routes by one and blanks the other"
        )
        for payload in payloads:
            assert payload.is_contiguous() and payload.data_ptr() % 16 == 0, (
                "every payload must be contiguous and 16-B aligned: rows are read as 8-B words at "
                "row * bytes, so a strided or misaligned view is sent from the wrong bytes"
            )
        if token_selected_slots.numel():
            low, high = int(token_selected_slots.min()), int(token_selected_slots.max())
            assert 0 <= low and high < num_experts, (
                f"expert ids {low}..{high} outside 0..{num_experts - 1}: the target rank is computed "
                "from the id, so an out-of-range id sends the row into another rank's memory"
            )
        rmax = int(runtime_max_tokens_per_rank)
        end = 0
        for offset, payload in zip(payload_offsets, payloads):
            nbytes = payload.shape[1] * payload.element_size()
            assert offset % 16 == 0 and offset >= end, (
                "receive regions must be 16-B aligned, in payload order and disjoint"
            )
            end = offset + ep_size * rmax * nbytes
        assert end <= workspace.shape[1], (
            f"the receive regions end at {end} B, past the {workspace.shape[1]} B workspace row"
        )
        if real_rows is not None:
            assert (
                real_rows.dtype == torch.int32 and real_rows.numel() >= 1 and real_rows.is_cuda
            ), "real_rows must be a CUDA int32 word: the kernel reads one int32 at its address"
        report = library.a2a_v2().sizes(ep_size)
        need = report[2] if not ll else report[3] - ep_size * report[4] * report[7]
        assert sync.shape[1] >= need, (
            f"the sync region holds {sync.shape[1]} B per rank, the {'LL' if ll else 'fence'} dispatch "
            f"writes up to {need} B at {ep_size} ranks"
        )


a2a_v2_dispatch = A2AV2Dispatch()

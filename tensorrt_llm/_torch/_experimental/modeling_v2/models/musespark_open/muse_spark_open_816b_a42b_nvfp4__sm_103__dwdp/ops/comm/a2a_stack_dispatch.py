# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One rank's part of a decode-sized MoE dispatch straight into the experts' input, with their routing metadata.

``as_kernels.cuh``'s ``lxm_dispatch_kernel<META>``, one kernel of ``ep x rmax`` CTAs on every rank: CTA ``(c, j)``
sends this rank's token ``c`` to target ``j`` when one of its 8 experts lives on ``j`` -- its NVFP4 row, block
scales, BF16 routing scales and top-8 ids, as 16-B stores straight into row ``me * rmax + c`` of ``j``'s LX region
(the expert input layout: ``ep x rmax`` rows, source-major) -- and always the ids chunk (-1 when not routed), plus
the routing metadata's per-row ranks (the rank of token ``c`` among this source's tokens choosing the same expert)
and, from CTA ``(0, j)``, this source's histogram of ``j``'s 32 local experts. Every 32-bit word carries its own
validity (the sentinel ``0x80000000`` until written); the receiving CTA of row ``(j, c)`` polls its chunks in place,
then every receiving CTA polls all histograms and writes the TRTLLM-Gen routing metadata of its row (expanded to
permuted index, permuted to token index) and, from the CTAs of source 0, the per-expert CTA tables and totals --
the routing kernel's job, so the experts run without it. CTAs of source 0 also write the combine's
``topk_target_ranks`` / ``topk_send_indices`` (the send slot of token ``c`` is ``c``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, Cell, OpWrapper

#: The LX row of one token: NVFP4 2,048 B + block scales 256 B + BF16 scales 16 B + ids 32 B (+ 16 B META ranks).
ROW_BYTES = (2048, 256, 32, 16)
SENTINEL = 0x80000000


def canonical(words: torch.Tensor) -> torch.Tensor:
    """The dispatch's word rewrite: a 32-bit payload word equal to the sentinel ``0x80000000`` arrives as 0."""
    w = words.view(torch.int32)
    return torch.where(w == torch.iinfo(torch.int32).min, torch.zeros_like(w), w).view(words.dtype)


def routing_metadata(ids: torch.Tensor, loc_off: int, nloc: int, tile: int) -> Dict[str, Any]:
    """The routing metadata of a receive layout ``ids [n, 8]`` (rows source-major, -1 rows not routed) for this
    rank's experts ``[loc_off, loc_off + nloc)``, in the expanded order the dispatch writes: a local (row, k) gets
    ``ctaoff[e] * tile + (its rank among the earlier local (row, k) of expert e)``, row-major."""
    rows = ids.shape[0]
    ids = ids.cpu().long()
    el = ids - loc_off
    local = (ids >= 0) & (el >= 0) & (el < nloc)
    count = [int((local & (el == e)).sum()) for e in range(nloc)]
    ncta = [(c + tile - 1) // tile for c in count]
    ctaoff = [sum(ncta[:e]) for e in range(nloc)]
    e2p = torch.full((rows, 8), -1, dtype=torch.int32)
    p2t: Dict[int, int] = {}
    run = [0] * nloc
    for r in range(rows):
        for k in range(8):
            if local[r, k]:
                e = int(el[r, k])
                p = ctaoff[e] * tile + run[e]
                run[e] += 1
                e2p[r, k] = p
                p2t[p] = r
    cta_batch, cta_mnlim = [], []
    for e in range(nloc):
        for j in range(ncta[e]):
            cta_batch.append(e)
            cta_mnlim.append(min((ctaoff[e] + j + 1) * tile, ctaoff[e] * tile + count[e]))
    total = sum(ncta)
    return dict(
        e2p=e2p,
        p2t=p2t,
        cta_batch=torch.tensor(cta_batch, dtype=torch.int32),
        cta_mnlim=torch.tensor(cta_mnlim, dtype=torch.int32),
        num_nonexit=total,
        perm_size=total * tile,
    )


class A2AStackDispatch(OpWrapper):
    """This rank's dispatch of one stack round, written into every target's LX region (copy ``parity``) and this
    rank's routing-metadata buffers.

    Collective: every rank of the EP group calls it in the same round with the same
    ``runtime_max_tokens_per_rank`` and ``parity``; it returns when this rank's LX copy holds every source's rows
    for its experts and the routing metadata of its rows is written.
    """

    ARCHS = frozenset({Arch.SM_103, Arch.SM_107})

    # The dep8 caller is the flat MoE chain of the 60 NVFP4 layers at the rounds the stack takes: 20..128 tokens per
    # rank at EP8 (the finalize's sparse band starts at 160 dispatched rows), the metadata at the tactic's tile
    # (bucket 16: tile 8, 32: tile 32, 64: tile 16, 128: tile 128). Routing moves the bytes and the metadata:
    # uniform, every token's experts on one rank, uneven counts with a zero-token rank. Words equal to the sentinel
    # in the payload are the value-exact class's only difference.
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="the smallest round the stack takes at EP8 (20 tokens per rank, 160 rows), tile 8",
            spec=dict(tokens=20, routing="uniform"),
        ),
        Cell(
            why="decode batch 32 per rank (the served decode graph), tile 32",
            spec=dict(tokens=32, routing="uniform"),
        ),
        Cell(
            why="the prefill-graph bucket of 64 tokens per rank, tile 16",
            spec=dict(tokens=64, routing="uniform"),
        ),
        Cell(
            why="128 tokens per rank (bucket 128), tile 128",
            spec=dict(tokens=128, routing="uniform"),
        ),
        Cell(
            why="161 tokens per rank: more tokens than the dispatch block's 160 threads (the META "
            "counts' second pass)",
            spec=dict(tokens=161, routing="uniform"),
        ),
        Cell(
            why="a DFlash verify step: 32 requests x 8 rows = 256 tokens per rank (the envelope's edge), tile 128",
            spec=dict(tokens=256, routing="uniform"),
        ),
        Cell(
            why="every token's 8 experts on one rank at 256 tokens per rank (within-source ranks up to 255 over both "
            "META passes, the hot histogram)",
            spec=dict(tokens=256, routing="one_rank"),
        ),
        Cell(
            why="every token's 8 experts on one rank (one target per token, hot histogram)",
            spec=dict(tokens=32, routing="one_rank"),
        ),
        Cell(
            why="uneven counts with a zero-token rank (L < rmax, L = 0)",
            spec=dict(tokens="uneven", routing="uniform"),
        ),
        Cell(
            why="payload words equal to the sentinel 0x80000000 (NVFP4 -0 in nibble 7, e4m3 -0, BF16 -0): arrive as 0",
            spec=dict(tokens=32, routing="uniform", inject_sentinel=True),
        ),
    )

    note = """
    Numerics: the received payload equals the sent payload except that a 32-bit word equal to 0x80000000 arrives
    as 0 (``canonical``): in an NVFP4 word that is element 8i+7 = -0 with elements 8i..8i+6 = +0, received as +0;
    in the block scales the fourth e4m3 scale -0 (the quantizer's scales are non-negative: never), in the BF16
    routing scales an odd -0 weight next to a +0 (never: the weights are non-negative); ids are never INT_MIN. So
    the expert input can differ from the sent rows only in the sign of a zero.

    Collective, and the first kernel of the stack's round: the round's experts must read the LX copy ``parity``
    and this call's metadata buffers; its finalize resets the consumed chunks and its combine advances the epoch.
    ``parity`` is the host's round counter mod 2; the kernel traps if the device epochs disagree. The trigger is
    late (after the metadata stores) unless ``trigger_late`` is False (the tests' positive control).
    """

    def __call__(
        self,
        token_selected_slots: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        lx: torch.Tensor,
        workspace: torch.Tensor,
        hop: torch.Tensor,
        topk_target_offset: int,
        topk_send_offset: int,
        metadata: Sequence[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        num_experts: int,
        runtime_max_tokens_per_rank: int,
        parity: int,
        tile: int,
        timeout_cycles: int,
        trigger_late: bool = True,
        pdl: bool = True,
        token_grid: bool = False,
        stamps: Optional[torch.Tensor] = None,
        lean: bool = False,
    ) -> None:
        """``lx`` / ``workspace`` / ``hop`` are the symmetric MNNVL views ``[ep_size, bytes]``; ``payloads`` are this
        rank's NVFP4 rows ``[L, 2048]``, block scales ``[L, 256]``, top-8 ids (``token_selected_slots`` itself) and BF16
        scales ``[L, 8]``; ``metadata`` = (expanded-to-permuted ``[ep * rmax * 8]``, permuted-to-token, CTA batch, CTA
        limit, non-exiting CTAs ``[1]``, permuted size ``[1]``), int32, for the experts' ``tile`` (a power of two: the
        tactic's). ``token_grid`` (G2a v1) launches the same dispatch on the token grid (``lxm_dispatch_tok_kernel``:
        rmax CTAs, each over the ep peers; the same writes). ``stamps`` (lab only, stack16; token grid): an int64 tensor
        of ``rmax x 32`` per-CTA phase clocks the dispatch's STAMP instantiation writes; served rounds pass None.
        ``lean`` (r25a, gen lever ``a2a_dispatch_lean``; token grid only): the LEAN instantiation -- the same writes and
        values, the receive / histogram polls issued per group of sources."""
        from ._a2a import library

        lib = library.a2a_stack()
        a = lib.DispatchArgs()
        a.experts = token_selected_slots.data_ptr()
        a.q, a.qs, a.sc = payloads[0].data_ptr(), payloads[1].data_ptr(), payloads[3].data_ptr()
        a.lx0, a.lx_stride = lx.data_ptr(), lx.stride(0)
        a.ws0, a.ws_stride = workspace.data_ptr(), workspace.stride(0)
        a.sy0, a.sy_stride = hop.data_ptr(), hop.stride(0)
        a.off_topk_target, a.off_topk_send = int(topk_target_offset), int(topk_send_offset)
        a.e2p, a.p2t, a.cta_batch, a.cta_mnlim = (t.data_ptr() for t in metadata[:4])
        a.num_nonexit, a.perm_size = metadata[4].data_ptr(), metadata[5].data_ptr()
        a.timeout, a.spin_pre_ns, a.spin_post_ns, a.stamps = int(timeout_cycles), 0, 0, 0
        a.ep, a.me = int(ep_size), int(ep_rank)
        a.L, a.rmax = int(token_selected_slots.shape[0]), int(runtime_max_tokens_per_rank)
        a.ep_base, a.ep_rem = divmod(int(num_experts), int(ep_size))
        a.par, a.loc_off, a.nloc = int(parity), int(ep_rank) * a.ep_base, a.ep_base
        a.tile_log2 = int(tile).bit_length() - 1
        a.trig_mode = 1 if trigger_late else 0
        if lean and not token_grid:
            raise ValueError(
                "a2a_stack_dispatch: lean needs the token grid (gen lever a2a_dispatch_tok)"
            )
        if lean:
            entry = lib.lib.dep8_a2a_stack_dispatch_tok_lean
        else:
            entry = (
                lib.lib.dep8_a2a_stack_dispatch_tok
                if token_grid
                else lib.lib.dep8_a2a_stack_dispatch
            )
        if stamps is not None:
            if not token_grid or stamps.dtype != torch.int64 or stamps.numel() < a.rmax * 32:
                raise ValueError(
                    "a2a_stack_dispatch: stamps need the token grid and an int64 rmax x 32 tensor"
                )
            a.stamps = stamps.data_ptr()
            entry = (
                lib.lib.dep8_a2a_stack_dispatch_tok_lean_stamp
                if lean
                else lib.lib.dep8_a2a_stack_dispatch_tok_stamp
            )
        rc = entry(lib.ctypes.byref(a), 1 if pdl else 0, torch.cuda.current_stream().cuda_stream)
        if rc != 0:
            raise RuntimeError(
                f"a2a_stack_dispatch: launch failed (rc={rc}; < 0: outside the kernel's envelope)"
            )

    def reference(
        self,
        per_rank_slots: Sequence[torch.Tensor],
        per_rank_payloads: Sequence[Sequence[torch.Tensor]],
        ep_size: int,
        num_experts: int,
        runtime_max_tokens_per_rank: int,
        tile: int = 32,
    ) -> Dict[str, List[Any]]:
        """What every rank holds after the round, from the group's inputs in rank order (the collectives'
        exception to mirroring ``__call__``).

        Per receiving rank ``r``: ``rows[r][p]`` (``[ep * rmax, cols]`` of payload ``p`` in its dtype, the rows of
        ``r``'s experts' sources, canonical words; ``None`` where a row is not routed to ``r``: the kernel leaves
        those chunks at the sentinel except the ids, -1), ``ids[r]`` (``[ep * rmax, 8]``, -1 rows not routed),
        ``meta[r]`` (``routing_metadata``); per source ``s``: ``topk_target[s]`` / ``topk_send[s]`` (``[L_s, 8]``:
        the first k of each target rank keeps it, the send slot is the token itself; -1 otherwise).
        """
        from .a2a_v2_dispatch import target_ranks

        rmax = int(runtime_max_tokens_per_rank)
        n = ep_size * rmax
        base = num_experts // ep_size
        rows = [
            [torch.zeros((n, p.shape[1]), dtype=p.dtype) for p in per_rank_payloads[0]]
            for _ in range(ep_size)
        ]
        routed = [torch.zeros(n, dtype=torch.bool) for _ in range(ep_size)]
        ids = [torch.full((n, 8), -1, dtype=torch.int32) for _ in range(ep_size)]
        topk_target, topk_send = [], []
        for s in range(ep_size):
            slots = per_rank_slots[s].cpu()
            payloads = [canonical(p.cpu().contiguous()) for p in per_rank_payloads[s]]
            targets = target_ranks(slots, num_experts, ep_size)
            tt = torch.full(slots.shape, -1, dtype=torch.int32)
            ts = torch.full(slots.shape, -1, dtype=torch.int32)
            for t in range(slots.shape[0]):
                seen = []
                for k in range(slots.shape[1]):
                    r = int(targets[t, k])
                    if r in seen:
                        continue
                    seen.append(r)
                    tt[t, k], ts[t, k] = r, t
                    row = s * rmax + t
                    for p, payload in enumerate(payloads):
                        rows[r][p][row] = payload[t]
                    routed[r][row] = True
                    ids[r][row] = slots[t]
            topk_target.append(tt)
            topk_send.append(ts)
        meta = [routing_metadata(ids[r], r * base, base, tile) for r in range(ep_size)]
        return dict(
            rows=rows,
            routed=routed,
            ids=ids,
            meta=meta,
            topk_target=topk_target,
            topk_send=topk_send,
        )

    def is_valid(
        self,
        token_selected_slots: torch.Tensor,
        payloads: Sequence[torch.Tensor],
        lx: torch.Tensor,
        workspace: torch.Tensor,
        hop: torch.Tensor,
        topk_target_offset: int,
        topk_send_offset: int,
        metadata: Sequence[torch.Tensor],
        ep_rank: int,
        ep_size: int,
        num_experts: int,
        runtime_max_tokens_per_rank: int,
        parity: int,
        tile: int,
        timeout_cycles: int,
        trigger_late: bool = True,
        pdl: bool = True,
        token_grid: bool = False,
        stamps: Optional[torch.Tensor] = None,
        lean: bool = False,
    ) -> None:
        # Each guard is an input the launch accepts and the kernel answers wrongly; what the launch refuses
        # loudly (rmax, ep, L > rmax, the local-expert window, parity) is not restated.
        from ._a2a import library

        assert len(payloads) == 4 and payloads[2] is token_selected_slots, (
            "payloads must be (NVFP4 rows, block scales, token_selected_slots itself, BF16 scales): the kernel "
            "reads the ids from token_selected_slots and the other three at fixed widths"
        )
        for payload, width in zip(payloads, ROW_BYTES):
            assert payload.dim() == 2 and payload.shape[1] * payload.element_size() == width, (
                f"a payload row of {tuple(payload.shape[1:])} {payload.dtype} is not the {width}-B "
                f"row the kernel copies"
            )
            assert payload.is_contiguous() and payload.data_ptr() % 16 == 0, (
                "every payload must be contiguous and 16-B aligned: rows are read as 16-B words at row * bytes"
            )
        assert token_selected_slots.dtype == torch.int32, "the ids are read as int32"
        assert not lean or token_grid, (
            "lean is an instantiation of the token-grid dispatch: it needs token_grid"
        )
        assert int(tile) > 0 and int(tile) & (int(tile) - 1) == 0, (
            f"tile {tile} is not a power of two: the kernel takes its log2 and pads every expert to a multiple of it"
        )
        if token_selected_slots.numel():
            low, high = int(token_selected_slots.min()), int(token_selected_slots.max())
            assert 0 <= low and high < num_experts, (
                f"expert ids {low}..{high} outside 0..{num_experts - 1}: the target rank is computed from the id"
            )
        report = library.a2a_stack().sizes(ep_size)
        assert lx.shape[1] >= report[3] and hop.shape[1] >= report[5], (
            f"the LX / hop regions hold {lx.shape[1]} / {hop.shape[1]} B per rank, the kernels address up to "
            f"{report[3]} / {report[5]} B"
        )
        n = ep_size * int(runtime_max_tokens_per_rank)
        assert metadata[0].numel() >= n * 8 and all(t.dtype == torch.int32 for t in metadata), (
            "the metadata buffers are int32 and the expanded-to-permuted one holds ep * rmax * 8 entries"
        )


a2a_stack_dispatch = A2AStackDispatch()

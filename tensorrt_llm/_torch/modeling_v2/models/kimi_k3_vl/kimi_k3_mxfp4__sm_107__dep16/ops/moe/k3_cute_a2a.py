# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 decode MoE all-to-all over CFT counted writes (``kernels/moe/comm.py``, ``kernels/moe/tail.py``): the
dispatch, and the combine fused with the latent RMSNorm (over the counted-write receive region, or over the Lamport
inbox)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe import tail as _tail
from ...kernels.moe.comm import CuteA2A

#: The receive row of the expert ids (payload order: activation, scales, expert ids, routing weights).
EXPERT_ID_PAYLOAD_INDEX = 2


def _per_rank(counts: Sequence[int], why: str, **extra) -> Cell:
    return Cell(why=why, spec=dict(world=len(counts), all_rank_num_tokens=tuple(counts), **extra))


#: Per-rank token counts of one decode exchange. Four ranks (one tray) stand for DEP16: the kernels' per-row work does
#: not depend on the group size, and the 896 experts split evenly at both.
_EXCHANGE_CELLS: tuple[Cell, ...] = (
    _per_rank((1, 1, 1, 1), "one token per rank"),
    _per_rank((16, 16, 16, 16), "16 tokens per rank: the last count of the router's MMA N 16"),
    _per_rank((64, 64, 64, 64), "64 tokens per rank: the last count of the mix_latent window"),
    _per_rank((128, 128, 128, 128), "MAX_TOKENS_PER_RANK"),
    _per_rank((37, 5, 64, 1), "ragged per-rank counts"),
    _per_rank((3, 0, 2, 1), "a rank without tokens (a dispatch with no local CTA work)"),
)


class K3CuteDispatch(OpWrapper):
    """The counted-write dispatch on ``a2a``: each token of this rank goes once to every rank owning one of its experts
    (expert ``e`` on rank ``e // (num_experts / ep)``). Returns this rank's receive views ``[ep * T, width]`` (``T =
    max(all_rank_num_tokens)``) of ``x`` (E4M3 ``[n, 3584]``), ``x_sf`` (UE8M0 ``[n, 112]``), ``ids`` (int32 ``[n,
    16]``) and ``weights`` (``[n, 16]``, BF16 or FP32): row ``src * T + j`` holds the ``j``-th token of rank ``src``
    routed here, in the source's token order; the expert ids of the rows past each source's count are -1.

    One CTA per local token stages its payloads in shared memory, sends them to itself with a bulk store and to its
    peers with ``fabric.try_put`` counted writes; CTA 0 publishes the send counts and waits until each peer's byte
    counter reaches its baseline plus the bytes that peer sends. Collective: every rank calls it with the same
    ``all_rank_num_tokens``; a dispatch and a combine alternate on ``a2a``."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = _EXCHANGE_CELLS
    note = """
    The receive slot of a token is its order among this rank's tokens sent to that rank, so the row order is
    deterministic. Launched with PDL. Under a CUDA graph the expert ids of the receive rows are rewritten on every
    replay (the -1 padding of unused rows is part of the kernel).
    """

    def __call__(
        self,
        a2a: CuteA2A,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        all_rank_num_tokens: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return a2a.dispatch(x, x_sf, ids, weights, all_rank_num_tokens)

    def reference(
        self,
        payloads_in_rank_order: Sequence[Sequence[torch.Tensor]],
        ep_rank: int,
        ep_size: int,
        num_experts: int,
    ) -> List[List[torch.Tensor]]:
        """Per source rank, its payload rows this rank receives, in the source's token order (the first rows of the
        source's receive block). Collective: takes every rank's ``(x, x_sf, ids, weights)`` in rank order."""
        per_rank = num_experts // ep_size
        received = []
        for payloads in payloads_in_rank_order:
            ids = payloads[EXPERT_ID_PAYLOAD_INDEX]
            here = ((ids >= 0) & (torch.div(ids, per_rank, rounding_mode="floor") == ep_rank)).any(
                1
            )
            received.append([p[here] for p in payloads])
        return received

    def is_valid(
        self,
        a2a: CuteA2A,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        all_rank_num_tokens: List[int],
    ) -> None:
        """The workspace has rows for ``a2a.lay.max_tokens`` tokens per source; a larger step overruns it."""
        assert max(all_rank_num_tokens) <= a2a.lay.max_tokens, (
            "more tokens per rank than the workspace holds"
        )


def rmsnorm_reference(y: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """FP32 RMSNorm of BF16 rows, the weight applied to the BF16-rounded normalized value, rounded once."""
    yf = y.float()
    normed = (yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16)
    return (normed.float() * weight.float()).to(torch.bfloat16)


class K3CuteCombineNorm(OpWrapper):
    """The combine of the pending dispatch on ``a2a`` with the latent RMSNorm fused into its reduce: each of this
    rank's tokens sums, in FP32, the expert-output rows of its distinct destination ranks (``y``, BF16 ``[ep * T,
    3584]``, the payload the experts wrote), rounds the row to BF16 and normalizes it with ``norm_weight``; written
    into ``out`` ``[n, 3584]`` and returned. With ``a2a.lpc`` the rows travel as E4M3 (unscaled, saturating).

    ``inbox`` False: the counted-write combine (prepare, a counted-write push per received row into its source's
    receive region, a reduce that waits for its slot counters). ``inbox`` True (``moe.recv_norm``): the push stores
    each row by TMA into the source's -0 armed Lamport inbox (``inbox[round parity]``), and the reduce loads each
    remote row with a TMA ``report_valid`` load, reloads a row that landed with sentinel data, and stores the sentinel
    back over what it read. Collective."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        *(
            Cell(why=f"{c.why}, counted-write combine", spec=dict(c.spec, inbox=False))
            for c in _EXCHANGE_CELLS
        ),
        *(
            Cell(why=f"{c.why}, Lamport inbox", spec=dict(c.spec, inbox=True))
            for c in _EXCHANGE_CELLS
        ),
        _per_rank((16, 16, 16, 16), "16 tokens per rank, E4M3 wire", inbox=False, lpc=True),
        _per_rank(
            (16, 16, 16, 16), "16 tokens per rank, E4M3 wire, Lamport inbox", inbox=True, lpc=True
        ),
    )
    note = """
    The k contributions are summed in the order of the engine's one-sided combine (two sources add directly, more in a
    fixed tree), which can differ from a plain FP32 sum in the last bit before the BF16 rounding; the RMSNorm then
    follows the FlashInfer kernel's per-thread columns and reduction order. Own rows are read from `y`. Launched with
    PDL; the inbox reduce releases its dependents at entry.
    """

    def __call__(
        self,
        a2a: CuteA2A,
        y: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: torch.Tensor,
        inbox: bool,
    ) -> torch.Tensor:
        return _tail.combine_norm(a2a, y, norm_weight, eps, out, inbox="lamport" if inbox else None)

    def reference(
        self,
        contributions: torch.Tensor,
        expert_ids: torch.Tensor,
        num_experts: int,
        norm_weight: torch.Tensor,
        eps: float,
        lpc: bool,
    ) -> torch.Tensor:
        """RMSNorm of the FP32 sum, rounded to BF16, over each token's distinct destination ranks of their row.

        Collective: ``contributions [ep, n, hidden]`` holds, for each destination rank, the BF16 row it computed for
        each of this rank's ``n`` tokens (``expert_ids [n, 16]``); with ``lpc`` each row is first cast to E4M3."""
        ep = contributions.shape[0]
        ranks = torch.div(expert_ids.long(), num_experts // ep, rounding_mode="floor")
        hit = torch.stack([(ranks == r).any(1) for r in range(ep)])
        rows = contributions.float()
        if lpc:
            rows = rows.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        combined = (rows * hit.unsqueeze(-1)).sum(0).to(torch.bfloat16)
        return rmsnorm_reference(combined, norm_weight, eps)

    def is_valid(
        self,
        a2a: CuteA2A,
        y: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        out: torch.Tensor,
        inbox: bool,
    ) -> None:
        """The inbox holds ``a2a.lamport_rows`` rows per source; a larger step overruns it."""
        if inbox:
            assert a2a.side is not None, "the Lamport inbox needs a side buffer"
            assert y.shape[0] <= a2a.ep * a2a.lamport_rows, "more rows than the Lamport inbox holds"


k3_cute_dispatch = K3CuteDispatch()
k3_cute_combine_norm = K3CuteCombineNorm()

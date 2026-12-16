# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 fused QKV projection + QK RMSNorm + partial RoPE that stores into the head owners.

The PUSH form of ``h3_qkv_qk_norm_rope`` for sync Ulysses with the peer-write exchange: the GEMM
of every rank writes each (row, head) of Q, K and V straight into the receive planes of the rank
that owns the head, so the exchange needs no Q/K/V transport launch. The values are those of
``h3_qkv_qk_norm_rope``; only the store addresses differ. A target calls it in place of the
projection and the Q/K/V exchange:

    planes = h3_qkv_qk_norm_rope_push(exchange, x, weight, wq, wk, cos, sin)
    out = attention(*planes.unbind(0))
    out = ulysses_peer_write_output(exchange, out)

The result is a borrowed view of the rank's symmetric receive buffers, valid until the rank's
next ``ulysses_peer_write_output``.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite

from ....catalog.comm.ulysses_peer_write import ulysses_peer_write_qkv
from ..kernels.qkv_qk_rope_cute import HEAD_DIM, NUM_HEADS
from ..kernels.qkv_qk_rope_push_cute import PUSH_GROUP_SIZES, qkv_qk_rope_push, warm_push_kernel
from .qkv_qk_rope import h3_qkv_qk_norm_rope


class H3QkvQkNormRopePush(OpWrapper):
    """Fused H3 QKV projection whose epilogue stores Q/K/V into the Ulysses head owners.

    A collective: every rank of the exchange's group must exchange Q/K/V for the same call,
    with this entry or with ``ulysses_peer_write_qkv`` (which kernel stores a rank's rows is
    that rank's business). The caller owns the exchange and its preparation and asks
    ``decline_reason`` first, which reads only facts all ranks share. A rank that has made this
    call and cannot run the kernel raises (its peers wait for it in a barrier); it never takes
    another path on its own.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="Two ranks with 28 heads each and a partial last 128-row block",
            spec=dict(ranks=2, rows=257),
        ),
        Cell(
            why="Eight ranks with 7 heads each, so tiles hold heads of two owners",
            spec=dict(ranks=8, rows=130),
        ),
    )

    def layer_decline_reason(
        self, *, group_size: int, local_heads: int, head_dim: int
    ) -> str | None:
        """Why an attention layer of this geometry cannot push, from load-time facts.

        Args:
            group_size: Ranks of the Ulysses group.
            local_heads: Heads one rank attends over.
            head_dim: Head dimension.
        """
        if group_size not in PUSH_GROUP_SIZES:
            return (
                f"the PUSH kernel is built for {PUSH_GROUP_SIZES} ranks, the group has {group_size}"
            )
        if local_heads * group_size != NUM_HEADS or head_dim != HEAD_DIM:
            return (
                f"the PUSH kernel projects {NUM_HEADS} heads of {HEAD_DIM}, the layer has "
                f"{local_heads * group_size} of {head_dim}"
            )
        return None

    def warm(self, *, group_size: int) -> bool:
        """Compile the kernel for a group of ``group_size`` ranks, at load time.

        Call it once the group's exchange is available, for a group with a layer that passed
        ``layer_decline_reason``: a group that keeps the all-to-all exchange needs no kernel.
        Without it the first call compiles the kernel between its stores and the exchange's
        barrier, where an error leaves the peers waiting. Returns False when the kernel cannot
        run on the current device: the group's layers then do not push. A compile error
        propagates.
        """
        return warm_push_kernel(group_size)

    def decline_reason(
        self,
        exchange: UlyssesPeerWrite,
        *,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> str | None:
        """Why this call cannot push, from facts every rank shares; ``None`` when it can.

        For a layer that runs the local fused kernel: that kernel's per-call gate
        ``h3_qkv_qk_norm_rope.can_use`` decides first. The group size and the exchange follow.

        Plain comparisons only: a compiled block traces this method.
        """
        if not h3_qkv_qk_norm_rope.can_use(
            enabled=True,
            weight=weight,
            norm_q_weight=norm_q_weight,
            norm_k_weight=norm_k_weight,
            hidden_states=hidden_states,
            rotary_emb=rotary_emb,
        ):
            return "the fused QKV kernel cannot take this call"
        if exchange.size not in PUSH_GROUP_SIZES:
            return (
                f"the PUSH kernel is built for {PUSH_GROUP_SIZES} ranks, the group has "
                f"{exchange.size}"
            )
        return exchange.push_decline_reason(
            hidden_states.shape[0], hidden_states.shape[1], NUM_HEADS, HEAD_DIM
        )

    def __call__(
        self,
        exchange: UlyssesPeerWrite,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_q_weight: torch.Tensor,
        norm_k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Project this rank's ``[rows, 5376]`` rows and store Q/K/V into every head owner.

        Returns BF16 ``[3, 1, size * rows, 56 / size, 128]``: Q, K and V of this rank's heads
        over the whole sequence, contiguous and borrowed.
        """
        return qkv_qk_rope_push(
            x,
            weight,
            norm_q_weight,
            norm_k_weight,
            cos,
            sin,
            exchange.identifier,
            exchange.size,
        )

    def reference(
        self,
        per_rank_inputs: list[tuple[torch.Tensor, ...]],
        rank: int,
    ) -> torch.Tensor:
        """Project every rank's rows, take the destination rank's heads, concatenate the rows.

        A collective: takes ``(x, weight, norm_q_weight, norm_k_weight, cos, sin)`` of every
        rank in rank order instead of the exchange.
        """
        per_rank_qkv = []
        for x, weight, norm_q_weight, norm_k_weight, cos, sin in per_rank_inputs:
            qkv = h3_qkv_qk_norm_rope.reference(x, weight, norm_q_weight, norm_k_weight, cos, sin)
            per_rank_qkv.append(tuple(t.view(1, x.shape[0], NUM_HEADS, HEAD_DIM) for t in qkv))
        return ulysses_peer_write_qkv.reference(per_rank_qkv, rank)


h3_qkv_qk_norm_rope_push = H3QkvQkNormRopePush()

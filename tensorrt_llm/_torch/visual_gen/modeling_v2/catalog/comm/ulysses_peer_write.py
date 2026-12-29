# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catalog contract for the peer-write Ulysses exchange: rows to heads and heads back to rows.

A target calls the two entries around its attention on the heads the rank owns:

    qkv = ulysses_peer_write_qkv(exchange, q, k, v)
    out = attention(*qkv.unbind(0))
    out = ulysses_peer_write_output(exchange, out)

Both results are borrowed views of the rank's symmetric receive buffers. The Q/K/V view is valid
until the rank's next ``ulysses_peer_write_output`` and the output view until its next
``ulysses_peer_write_qkv``: queue every kernel that reads them on the exchange's compute stream
before that call and keep no reference afterwards.
"""

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import UlyssesPeerWrite

__all__ = ["ulysses_peer_write_output", "ulysses_peer_write_qkv"]


class UlyssesPeerWriteQKV(OpWrapper):
    """Store this rank's Q/K/V rows into the ranks that own their heads.

    The caller owns the exchange and its preparation, and calls ``decline_reason`` (or
    ``can_use``) first: every rank of the group must take the same decision. The exchange
    raises on an input it declines, so there is no input it accepts and answers wrongly.
    """

    ARCHS = frozenset({Arch.SM_100})
    CELLS = (
        Cell(
            why="Two ranks with 28 heads of 128 each, padded projection rows and a wide V",
            spec=dict(ranks=2, rows=130, local_heads=28, dim=128, row_padding=64, wide_v=True),
        ),
    )

    def decline_reason(
        self, exchange: UlyssesPeerWrite, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> str | None:
        """Why this call cannot use the exchange, from facts all ranks share; ``None`` if it can."""
        return exchange.decline_reason(q, k, v)

    def can_use(
        self, exchange: UlyssesPeerWrite, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> bool:
        return exchange.decline_reason(q, k, v) is None

    def __call__(
        self, exchange: UlyssesPeerWrite, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """Exchange BF16 ``[1, rows, heads, dim]`` Q/K/V of any row stride.

        Returns ``[3, 1, size * rows, heads / size, dim]``, contiguous and borrowed.
        """
        return exchange.exchange_qkv(q, k, v)

    def reference(
        self, per_rank_qkv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], rank: int
    ) -> torch.Tensor:
        """Take the destination rank's heads from every source rank, then concatenate rows.

        A collective: takes every rank's Q/K/V in rank order instead of the exchange.
        """
        size = len(per_rank_qkv)

        def gather(part: int) -> torch.Tensor:
            shards = [qkv[part].chunk(size, dim=2)[rank] for qkv in per_rank_qkv]
            return torch.cat(shards, dim=1)

        return torch.stack([gather(0), gather(1), gather(2)])


class UlyssesPeerWriteOutput(OpWrapper):
    """Store this rank's attention output into the ranks that own its rows.

    The exchange rejects an output whose shape or dtype does not match the pending Q/K/V
    exchange, so there is no input it accepts and answers wrongly.
    """

    ARCHS = frozenset({Arch.SM_100})
    # One test drives both entries through the same exchanges.
    CELLS = UlyssesPeerWriteQKV.CELLS

    def __call__(self, exchange: UlyssesPeerWrite, output: torch.Tensor) -> torch.Tensor:
        """Exchange the BF16 attention output of the last ``ulysses_peer_write_qkv``.

        ``output`` is ``[1, size * rows, heads / size, dim]`` and must not alias the exchanged
        Q/K/V. Returns ``[1, rows, heads, dim]``, contiguous and borrowed.
        """
        return exchange.exchange_output(output)

    def reference(self, per_rank_output: list[torch.Tensor], rank: int) -> torch.Tensor:
        """Take the destination rank's rows from every source rank, then concatenate heads.

        A collective: takes every rank's attention output in rank order instead of the exchange.
        """
        size = len(per_rank_output)
        return torch.cat([output.chunk(size, dim=1)[rank] for output in per_rank_output], dim=2)


ulysses_peer_write_qkv = UlyssesPeerWriteQKV()
ulysses_peer_write_output = UlyssesPeerWriteOutput()

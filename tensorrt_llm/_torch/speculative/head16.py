# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The TEP16 layout's target LM head and DSpark draft head: each attention replica streams half of its rank's TP8
shard and the exchange runs over all 16 ranks, matching the replica's 8-rank tokens bit for bit."""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping

NUM_REPLICAS = 2
REPLICA_TP = 8


def replica_layout(mapping: Optional[Mapping]) -> Optional[tuple]:
    """``(replica, replica TP rank, 16-rank mapping)`` where ``mapping`` is one of the TEP16 layout's two 8-rank
    attention replicas, else None."""
    if mapping is None or not (
        mapping.tp_size == REPLICA_TP
        and mapping.world_size == NUM_REPLICAS * REPLICA_TP
        and mapping.pp_size == NUM_REPLICAS
        and not mapping.has_pp()
        and not mapping.enable_attention_dp
        and not mapping.has_cp()
    ):
        return None
    world = Mapping(**mapping._world_args(), tp_size=mapping.world_size)
    return mapping.pp_rank, mapping.tp_rank, world


def replicas_agree(mapping: Optional[Mapping], ok: bool) -> bool:
    """Whether ``ok`` holds on all 16 ranks where ``mapping`` is a TEP16 attention replica (one all-gather, collective
    over them), else ``ok``: both replicas then take the same path."""
    layout = replica_layout(mapping)
    if layout is None:
        return ok
    from ..distributed.communicator import Distributed

    return all(Distributed.get(layout[2]).tp_allgather(bool(ok), small_payload=True))


def half_rows(local_rows: int, replica: int) -> tuple:
    """``(first row, rows)`` of replica ``replica``'s half of a ``local_rows`` shard."""
    half = local_rows // NUM_REPLICAS
    return replica * half, half


def replica_offset(replica: int, tp_rank: int, local_rows: int) -> int:
    """The first global vocabulary id of the half of ``tp_rank``'s shard that replica ``replica`` streams."""
    first, _ = half_rows(local_rows, replica)
    return tp_rank * local_rows + first


def replica_shape_ok(local_rows: int, vocab: int) -> bool:
    """Unpadded TP8 shards whose halves are whole 16-row tiles (every rank runs the same binaries)."""
    return local_rows * REPLICA_TP == vocab and local_rows % (16 * NUM_REPLICAS) == 0


def _mnnvl_class():
    from ..distributed.mnnvl_memory import TpMnnvlMemory

    class Head16MnnvlMemory(TpMnnvlMemory):
        """Fabric memory of the 16-rank group (ordered by world rank): its own cached communicator and address
        window (per-class state), so the replica's 8-rank ``TpMnnvlMemory`` state is never rebuilt."""

    return Head16MnnvlMemory


_MNNVL_CLS: list = []


def peer_buffers16(world: Mapping, nbytes: int):
    """``(peer pointers [16], keepalive)`` of zeroed fabric buffers of ``nbytes`` per rank of the 16-rank group, or
    None on every rank if any rank failed. Collective over the 16 ranks."""
    if not _MNNVL_CLS:
        _MNNVL_CLS.append(_mnnvl_class())
    cls = _MNNVL_CLS[0]
    comm = cls.get_comm(world)
    try:
        mem = cls(world, nbytes)
        mem.as_torch_strided_tensor(torch.uint8)[world.tp_rank].zero_()
    except RuntimeError as e:
        logger.warning(f"TEP16 verify head: no 16-rank fabric buffers ({e})")
        mem = None
    if not all(comm.allgather(mem is not None)):
        return None
    torch.cuda.synchronize()
    comm.barrier()
    return [mem.ptr + r * mem.rank_stride for r in range(world.tp_size)], mem


class Head16Sampler:
    """The replica's ``VocabShardedSampler`` (``stock``: :meth:`sample` and every logits path) plus a 16-rank sampler
    over both replicas for :meth:`sample_head` over this replica's half of the rank's head shard."""

    def __init__(self, stock, replica_sampler, first_row: int, rows: int):
        self.stock = stock
        self.replica_sampler = replica_sampler
        self.first_row = first_row
        self.rows = rows

    # The replica sampler's shard geometry.
    rank = property(lambda self: self.stock.rank)
    nranks = property(lambda self: self.stock.nranks)
    local_vocab = property(lambda self: self.stock.local_vocab)
    vocab_offset = property(lambda self: self.stock.vocab_offset)
    valid_vocab = property(lambda self: self.stock.valid_vocab)
    num_chunks = property(lambda self: self.stock.num_chunks)

    def _half(self, weight: torch.Tensor) -> Optional[torch.Tensor]:
        if weight.dim() != 2 or weight.shape[0] != self.rows * NUM_REPLICAS:
            return None
        return weight[self.first_row : self.first_row + self.rows]

    def sample(self, *args, **kwargs):
        return self.stock.sample(*args, **kwargs)

    def supports_head(self, weight: torch.Tensor, rows: int) -> bool:
        half = self._half(weight)
        return half is not None and self.replica_sampler.supports_head(half, rows)

    def sample_head(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        temperatures: Optional[torch.Tensor] = None,
        seeds: Optional[torch.Tensor] = None,
        offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.replica_sampler.sample_head(x, self._half(weight), temperatures, seeds, offsets)


def build_replica_sampler(
    rank: int, peers: Sequence[int], first_id: int, rows: int, vocab: int, keepalive=None
):
    """A 16-rank ``VocabShardedSampler`` whose rank ``rank`` (its exchange column) holds global ids
    ``[first_id, first_id + rows)``."""
    from .sharded_sampling import VocabShardedSampler

    sampler = VocabShardedSampler(rank, len(peers), peers, rows, vocab, keepalive=keepalive)
    # Logits depend only on their own rows and the exchange orders (value, global id) totally, so the split is exact.
    sampler.vocab_offset = first_id
    # the half shard streams once per verify step: keep it out of L2
    sampler.head_evict_first = True
    valid = min(rows, vocab - first_id)
    if valid != sampler.valid_vocab:
        raise ValueError(
            f"TEP16 replica sampler rank {rank}: {valid} valid rows, built for {sampler.valid_vocab}"
        )
    return sampler


def maybe_head16_sampler(stock, lm_head):
    """``stock`` with the 16-rank fused verify head over both TEP16 replicas where it serves, else ``stock`` (None on
    every rank if a replica has none). Collective over the 16 ranks at that layout."""
    from .sharded_sampling import VocabShardedSampler, head_gemv_available

    layout = replica_layout(lm_head.mapping)
    if layout is None:
        return stock
    # Both replicas run the same verify head, and enter the 16-rank setup below together or not at all.
    if not replicas_agree(lm_head.mapping, stock is not None):
        if stock is not None:
            logger.warning(
                "TEP16 verify head: the other replica has no sharded sampler; neither keeps one"
            )
        return None
    if not head_gemv_available():
        return stock
    replica, tp_rank, world = layout
    local, vocab = lm_head.out_features, lm_head.num_embeddings
    if not replica_shape_ok(local, vocab):
        logger.info(
            f"TEP16 verify head: shard {local} of {vocab} unsupported; the replica sampler stays"
        )
        return stock
    made = peer_buffers16(world, VocabShardedSampler.buffer_bytes(world.tp_size))
    if made is None:
        logger.warning("TEP16 verify head: no 16-rank buffers; the replica sampler stays")
        return stock
    peers, keepalive = made
    first_row, rows = half_rows(local, replica)
    first_id = replica_offset(replica, tp_rank, local)
    sampler = build_replica_sampler(world.tp_rank, peers, first_id, rows, vocab, keepalive)
    logger.info(
        f"TEP16 verify head: 16-rank exchange, rank {world.tp_rank} (replica {replica}, TP8 rank {tp_rank}): "
        f"shard rows [{first_row}, {first_row + rows}) = global ids [{first_id}, {first_id + rows})"
    )
    return Head16Sampler(stock, sampler, first_row, rows)


__all__ = [
    "Head16Sampler",
    "build_replica_sampler",
    "half_rows",
    "maybe_head16_sampler",
    "peer_buffers16",
    "replica_layout",
    "replica_offset",
    "replica_shape_ok",
    "replicas_agree",
]

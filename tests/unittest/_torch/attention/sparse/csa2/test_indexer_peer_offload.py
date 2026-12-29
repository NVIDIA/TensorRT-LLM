# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP2 prefill indexer peer offload: two ranks, real fused selection kernels, the same rows as without it."""

import os
import socket
from datetime import timedelta

import pytest
import torch

from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.mapping import Mapping

ROWS, WIDTH, TILE = 4096, 32768, 1536


def _broadcast_allgather(rank):
    """``allgather`` over torch.distributed: each rank with rows broadcasts them, concatenated in rank order."""
    dist = torch.distributed

    def allgather(tensors, mapping, dim=0, sizes=None):
        assert dim == 0 and sizes is not None
        gathered = []
        for tensor in tensors:
            parts = []
            for src, size in enumerate(sizes):
                if size:
                    shape = (size, *tensor.shape[1:])
                    part = (
                        tensor.contiguous()
                        if src == rank
                        else torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
                    )
                    dist.broadcast(part, src)
                    parts.append(part)
            gathered.append(torch.cat(parts) if parts else tensor[:0])
        return gathered

    return allgather


def _run_rank(rank: int, port: int, light_prefix: int, declines: bool) -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import indexer as indexing
    from tensorrt_llm._torch.attention.backends.sparse.csa2 import metadata as planning
    from tensorrt_llm._torch.attention.backends.sparse.csa2.indexer import prewarm_full_prefill_topk

    from ._utils import _plan_indexer
    from .test_indexer import _full_prefill_case

    torch.cuda.set_device(rank)
    dist = torch.distributed
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=300),
    )
    os.environ["TRTLLM_DISAGG_ROLE"] = "context"
    os.environ.pop("TRTLLM_THROWAWAY_TOPK", None)
    planning.FULL_PREFILL_MIN_ROWS = 128
    planning._FULL_PREFILL_MIN_SCORES = 0
    planning.PEER_OFFLOAD_MIN_GAIN_US = 1.0
    planning._PEER_OFFLOAD_FIXED_US = 0.0
    indexing.allgather = _broadcast_allgather(rank)
    torch.manual_seed(5150 + rank)
    with torch.inference_mode():
        # Rank 0 prefills one chunk after a long cached prefix, rank 1 a short request.
        rows = ROWS if rank == 0 else 256
        indexer, state, manager = _full_prefill_case(rows, WIDTH)
        metadata = state.metadata
        metadata.mapping = Mapping(world_size=2, rank=rank, tp_size=2, enable_attention_dp=True)
        metadata.indexer_max_chunk_size = TILE
        if rank == 1:
            metadata.csa2_request_start_positions = [light_prefix]
            metadata.csa2_visible_lengths = {
                0: (torch.arange(rows, device="cuda") + light_prefix + 1) // 2
            }
        runner = prewarm_full_prefill_topk(manager)
        assert runner is not None
        # What CSA2CacheManager.attach_fused_prefill decides on an SM103 DEP2 context server.
        manager.throwaway_topk, manager.indexer_peer_offload = runner, True
        calls, redone = [], []
        run_chunk = runner.run_chunk
        run_packed_group = indexer._run_packed_group

        def record(*args, **kwargs):
            calls.append(kwargs["kv_prefix_len"])
            return run_chunk(*args, **kwargs)

        def record_group(*args, fused_ok=True, **kwargs):
            redone.append(not fused_ok)
            return run_packed_group(*args, fused_ok=fused_ok, **kwargs)

        runner.run_chunk = record
        indexer._run_packed_group = record_group
        _plan_indexer(metadata)
        expected = indexer(state, 0, rows)
        alone = list(calls)
        calls.clear()

        # The offer runs a prepare deferred to the first layer, so it names this pass's groups.
        def deferred_tables():
            metadata._csa2_pending_owner_tables = None
            _plan_indexer(metadata)

        metadata.csa2_indexer_groups = {}
        metadata._csa2_pending_owner_tables = ("deferred",)
        metadata._prepare_pending_owner_tables = deferred_tables
        offer = torch.tensor([rows, rows, 0, *metadata._peer_offload_offer()], device="cuda")
        columns = [torch.empty_like(offer) for _ in range(2)]
        dist.all_gather(columns, offer)
        metadata.set_adp_token_counts(torch.stack(columns).T.tolist())
        plan = metadata.csa2_indexer_offload
        assert plan is not None and (plan.sender, plan.receiver) == (0, 1)
        assert plan.split % planning.PEER_OFFLOAD_ROW_QUANTUM == 0 and plan.split < ROWS
        if declines and rank == 1:
            # The light rank cannot take the tail: the heavy rank redoes its group locally.
            runner.can_run = lambda keys: False
        actual = indexer(state, 0, rows)
        assert torch.equal(actual, expected)
        heavy_prefix = 2 * WIDTH - ROWS + 1
        if rank == 0:
            assert any(redone) == declines
            assert alone == list(range(heavy_prefix, heavy_prefix + ROWS, TILE))
            assert calls == list(range(heavy_prefix, heavy_prefix + plan.split, TILE))
        else:
            assert alone == []
            first = heavy_prefix + plan.split
            assert calls == ([] if declines else list(range(first, heavy_prefix + ROWS, TILE)))
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
@pytest.mark.skipif(
    not torch.cuda.is_available() or get_sm_version() != 103, reason="SM103 fused selection"
)
@pytest.mark.parametrize(
    ("light_prefix", "declines"),
    [(2048, False), (0, False), (2048, True)],
    ids=["scored", "short_skip", "light_rank_declines"],
)
def test_peer_offload_matches_local_selection(light_prefix, declines):
    """The heavy rank ships its chunk's tail to the light rank, or redoes the group when the light rank declines;
    both ranks' selections stay bit for bit."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    torch.multiprocessing.spawn(_run_rank, args=(port, light_prefix, declines), nprocs=2)

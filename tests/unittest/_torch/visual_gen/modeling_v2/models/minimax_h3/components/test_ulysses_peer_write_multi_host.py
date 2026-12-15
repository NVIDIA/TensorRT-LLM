# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3 peer-write Ulysses exchange across two hosts of one multi-node NVLink domain.

A standalone multi-node case: an external launcher starts one process per GPU on every host,
each running this file, for example on two nodes of four GPUs

    torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint HOST:29500 \\
        -m pytest -q -p no:cacheprovider test_ulysses_peer_write_multi_host.py

with ``TRTLLM_ULYSSES_PEER_WRITE_MULTI_NODE=1`` on every rank. Without such a launch, or when
the ranks share one host, it skips.
"""

import faulthandler
import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.attention_adapters.runtime import (
    H3AttentionRuntime,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_attention import (
    H3UlyssesAttention,
)
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.components.ulysses_peer_write_attention import (
    H3UlyssesPeerWriteAttention,
    H3UlyssesPeerWriteExchanges,
)
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import MULTI_NODE_ENV

from .._peer_write_fixtures import SumAttention, poison, rank_inputs, released_on_success

# A hang anywhere (rendezvous, probe, barrier) ends the rank with its stacks instead of
# holding the allocation: NCCL calls time out at _PG_TIMEOUT, everything else at _WATCHDOG.
_PG_TIMEOUT = timedelta(seconds=180)
_WATCHDOG_SECONDS = 600


def _launched_across_ranks() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1 and "MASTER_ADDR" in os.environ


@pytest.mark.no_xdist
@pytest.mark.skipif(
    not _launched_across_ranks(), reason="needs an external launch of one process per GPU"
)
@pytest.mark.skipif(
    os.environ.get(MULTI_NODE_ENV) != "1", reason=f"needs {MULTI_NODE_ENV}=1 on every rank"
)
def test_peer_write_across_hosts_matches_the_all_to_all_exchange(monkeypatch) -> None:
    """Two exchanges across hosts into NaN-poisoned, already reserved receive buffers, bit for
    bit against the NCCL all-to-all exchange: remote stores and the barrier's signals across
    hosts."""
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    faulthandler.dump_traceback_later(_WATCHDOG_SECONDS, exit=True)
    rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl", rank=rank, world_size=world_size, timeout=_PG_TIMEOUT)
    try:
        hosts = [""] * world_size
        dist.all_gather_object(hosts, socket.gethostname())
        # Every rank saw the same list, so every rank skips or runs alike.
        if len(set(hosts)) < 2:
            pytest.skip("the ranks share one host")
        if 56 % world_size:
            pytest.skip(f"56 H3 heads do not split over {world_size} ranks")
        group = dist.group.WORLD
        runtime = H3AttentionRuntime()
        resource = runtime.get_resource(H3UlyssesPeerWriteExchanges)
        exchange = resource.get_exchange(group)
        resource.prepare()
        assert exchange.spans_hosts
        assert exchange.available, exchange.unavailable_reason
        local_heads, dim = 56 // world_size, 128
        heads = world_size * local_heads
        with released_on_success(runtime.cleanup):
            stub = SumAttention(local_heads, dim)
            stock = H3UlyssesAttention(stub, group)
            candidate = H3UlyssesPeerWriteAttention(stub, group, exchange)
            cases = ((130, 64), (3, 0))
            # An unchecked exchange at the larger size reserves the buffers first, so poison()
            # fills the very buffers that both checked exchanges then receive into.
            with torch.inference_mode():
                warm = candidate.forward(*rank_inputs(rank, cases[0][0], heads, dim, cases[0][1]))
            del warm
            assert exchange._pool.reserved, exchange.facts()
            completed, reallocations = exchange.completed, exchange.reallocations
            # A larger request uses the all-to-all exchange without replacing the live pool.
            oversized = rank_inputs(rank, 260, heads, dim, 0)
            with torch.inference_mode():
                assert exchange.decline_reason(*oversized) is not None
                expected = stock.forward(*oversized)
                actual = candidate.forward(*oversized)
                assert torch.equal(
                    actual.contiguous().view(torch.int16),
                    expected.contiguous().view(torch.int16),
                )
            assert exchange.completed == completed, exchange.facts()
            assert exchange.reallocations == reallocations, exchange.facts()
            del actual, expected, oversized
            for rows, padding in cases:
                q, k, v = rank_inputs(rank, rows, heads, dim, padding)
                with torch.inference_mode():
                    expected = stock.forward(q, k, v)
                    poison(exchange)
                    actual = candidate.forward(q, k, v)
                    completed += 1
                    # The exchange ran: a silent all-to-all fallback would also match.
                    assert exchange.completed == completed, exchange.facts()
                    assert exchange.reallocations == reallocations, exchange.facts()
                    # BF16 encodings, so that opposite signed zeros differ too.
                    assert torch.equal(
                        actual.contiguous().view(torch.int16),
                        expected.contiguous().view(torch.int16),
                    )
                # A borrowed view keeps the receive buffers mapped: drop it before the release.
                del actual
            torch.cuda.synchronize()
            dist.barrier()
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()

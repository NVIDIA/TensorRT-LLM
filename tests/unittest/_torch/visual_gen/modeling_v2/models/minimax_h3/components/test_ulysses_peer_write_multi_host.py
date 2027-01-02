# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""H3 peer-write Ulysses exchange across two hosts of one multi-node NVLink domain.

A standalone multi-node case: an external launcher starts one process per GPU on every host,
each running this file, for example on two nodes of four GPUs

    torchrun --nnodes 2 --nproc-per-node 4 --rdzv-backend c10d --rdzv-endpoint HOST:29500 \\
        -m pytest -q -x -p no:cacheprovider test_ulysses_peer_write_multi_host.py

Without such a launch, or when the ranks share one host, it skips.
"""

import faulthandler
import os
import socket
from collections.abc import Iterator
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from tensorrt_llm._torch.distributed.initialization import init_torch_distributed
from tensorrt_llm._torch.visual_gen.mapping import VisualGenMapping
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
from tensorrt_llm._torch.visual_gen.modeling_v2.models.minimax_h3.kernels.qkv_qk_rope_cute import (
    HEAD_DIM,
    NUM_HEADS,
)

from .._peer_write_fixtures import (
    SumAttention,
    bits,
    gpu_rows,
    gpu_weights,
    h3_attention_layer,
    poison,
    rank_inputs,
    released_on_success,
)

# A hang anywhere (rendezvous, probe, barrier) ends the rank with its stacks instead of
# holding the allocation: NCCL calls time out at _PG_TIMEOUT, everything else at _WATCHDOG.
_PG_TIMEOUT = timedelta(seconds=180)
_WATCHDOG_SECONDS = 600


# The pipeline's order on one request: the token refiner's text call, then the trunk's.
_TEXT_ROWS, _TRUNK_ROWS = 5, 600


def _launched_across_ranks() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1 and "MASTER_ADDR" in os.environ


across_hosts = pytest.mark.skipif(
    not _launched_across_ranks(), reason="needs an external launch of one process per GPU"
)


@pytest.fixture(scope="module")
def ranks_across_hosts() -> Iterator[tuple[int, int]]:
    """This rank and the world size in one NCCL world that spans hosts; skips alike otherwise.

    One process group serves every test of the module: NCCL does not bootstrap a second
    default group in the same processes from the launcher's store.
    """
    faulthandler.dump_traceback_later(_WATCHDOG_SECONDS, exit=True)
    with pytest.MonkeyPatch.context() as env:
        env.setenv("TLLM_DISABLE_MPI", "1")
        rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        init_torch_distributed(
            backend="nccl", rank=rank, world_size=world_size, timeout=_PG_TIMEOUT
        )
        try:
            hosts = [""] * world_size
            dist.all_gather_object(hosts, socket.gethostname())
            # Every rank saw the same list, so every rank skips or runs alike.
            if len(set(hosts)) < 2:
                pytest.skip("the ranks share one host")
            if NUM_HEADS % world_size:
                pytest.skip(f"{NUM_HEADS} H3 heads do not split over {world_size} ranks")
            yield rank, world_size
        finally:
            faulthandler.cancel_dump_traceback_later()
            dist.destroy_process_group()


@pytest.mark.no_xdist
@across_hosts
def test_peer_write_across_hosts_matches_the_all_to_all_exchange(ranks_across_hosts) -> None:
    """Two exchanges across hosts into NaN-poisoned, already reserved receive buffers, bit for
    bit against the NCCL all-to-all exchange: remote stores and the barrier's signals across
    hosts."""
    rank, world_size = ranks_across_hosts
    group = dist.group.WORLD
    runtime = H3AttentionRuntime()
    resource = runtime.get_resource(H3UlyssesPeerWriteExchanges)
    exchange = resource.get_exchange(group)
    resource.prepare()
    assert exchange.spans_hosts
    assert exchange.available, exchange.unavailable_reason
    local_heads, dim = NUM_HEADS // world_size, HEAD_DIM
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


@pytest.mark.no_xdist
@across_hosts
def test_attention_layer_pushes_across_hosts_after_the_text_call(ranks_across_hosts) -> None:
    """The H3 attention layer with PUSH across hosts in the pipeline's order, bit for bit
    against the same layer on the all-to-all exchange: the exchange is reserved for the trunk
    at load, a text-sized call runs first, and the trunk-sized calls after it push."""
    rank, world_size = ranks_across_hosts
    device = torch.device("cuda", torch.cuda.current_device())
    vgm = VisualGenMapping(world_size=world_size, rank=rank, tp_size=1, ulysses_size=world_size)
    runtime = H3AttentionRuntime()
    reference = h3_attention_layer(H3AttentionRuntime(), vgm, device)
    candidate = h3_attention_layer(runtime, vgm, device)
    weights = gpu_weights(device)
    reference.load_state_dict(weights, strict=True)
    candidate.load_state_dict(weights, strict=True)
    assert candidate._peer_push
    resource = runtime.get_resource(H3UlyssesPeerWriteExchanges)
    exchange = resource.get_exchange(vgm.ulysses_group)
    # As H3PipelineBase.post_load_weights: the cross-host pool is reserved for the trunk.
    resource.prepare((world_size * _TRUNK_ROWS, NUM_HEADS, HEAD_DIM))
    assert exchange.spans_hosts
    assert exchange.available, exchange.unavailable_reason
    assert exchange._pool.reserved and exchange.reallocations == 1, exchange.facts()
    with released_on_success(runtime.cleanup):
        sequence = world_size * _TRUNK_ROWS
        mask = torch.ones(1, sequence, dtype=torch.bool, device=device)
        mask[:, sequence - 3 :] = False
        for rows, key_padding_mask in (
            (_TEXT_ROWS, None),
            (_TRUNK_ROWS, None),
            (_TRUNK_ROWS, mask),
        ):
            x, cos, sin = gpu_rows(rank, rows, device)
            with torch.inference_mode():
                expected = reference(x[None], (cos, sin), key_padding_mask)
                completed, pushed = exchange.completed, exchange.pushed
                poison(exchange)
                actual = candidate(x[None], (cos, sin), key_padding_mask)
                assert torch.equal(bits(actual), bits(expected)), rows
                # The exchange ran, and the trunk calls pushed: a fall-back to all-to-all
                # or to the peer-write kernel would also match.
                assert exchange.completed == completed + 1, exchange.facts()
                if rows == _TRUNK_ROWS:
                    assert exchange.pushed == pushed + 1, exchange.facts()
            del actual, expected
        assert exchange.reallocations == 1, exchange.facts()
        torch.cuda.synchronize()
        dist.barrier()

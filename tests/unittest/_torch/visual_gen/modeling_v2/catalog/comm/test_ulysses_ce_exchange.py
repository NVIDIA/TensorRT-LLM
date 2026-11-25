# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.ulysses_ce_exchange import (
    ulysses_ce_exchange,
)
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import _peer_atomics_error
from tensorrt_llm._torch.visual_gen.ulysses_ce_context import HeadChunkedUlysses


def _attention(q, k, v, **kwargs):
    # Depend on all three operands while keeping the reference bitwise comparable.
    return q + k + v


def _run_cell(rank, world_size, rendezvous, spec):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    exchange = HeadChunkedUlysses(dist.group.WORLD, torch.device("cuda", rank))
    try:
        exchange.prepare()
        assert exchange.transport is not None
        shape = (1, spec["rows"], world_size * spec["local_heads"], spec["dim"])
        groups = spec["groups"]
        outputs = []
        for heads_first in (False, True):
            generator = torch.Generator(device="cuda").manual_seed(71 + rank + heads_first)
            q, k, v = [
                torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=generator)
                for _ in range(3)
            ]
            per_rank = []
            for tensor in (q, k, v):
                gathered = [torch.empty_like(tensor) for _ in range(world_size)]
                dist.all_gather(gathered, tensor)
                per_rank.append(gathered)
            with torch.inference_mode():
                transport = exchange.acquire(q, groups, capturing=False)
                assert transport is not None
                try:
                    ulysses_ce_exchange.is_valid(
                        transport, q, k, v, groups, _attention, heads_first=heads_first
                    )
                    actual = ulysses_ce_exchange(
                        transport, q, k, v, groups, _attention, heads_first=heads_first
                    )
                finally:
                    exchange.finish(capturing=False)
            expected = ulysses_ce_exchange.reference(
                list(zip(*per_rank)), rank, groups, _attention, heads_first=heads_first
            )
            outputs.append((actual, expected))
        # The second invocation reuses the transport; the first result must remain owned.
        for actual, expected in outputs:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        exchange.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("cell", ulysses_ce_exchange.CELLS, ids=lambda cell: cell.why)
def test_ulysses_ce_exchange(cell, tmp_path, monkeypatch):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA GPUs")
    caps = [torch.cuda.get_device_capability(rank) for rank in range(2)]
    if caps[0] != caps[1] or caps[0] not in ((10, 0), (10, 3)):
        pytest.skip("requires two matching SM100 or SM103 GPUs")
    member_ids = [str(torch.cuda.get_device_properties(rank).uuid) for rank in range(2)]
    for rank in range(2):
        with torch.cuda.device(rank):
            reason = _peer_atomics_error(member_ids)
        if reason.startswith("native peer atomics unavailable"):
            pytest.skip(reason)
        assert not reason, reason
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_run_cell, args=(2, rendezvous, dict(cell.spec)), nprocs=2)

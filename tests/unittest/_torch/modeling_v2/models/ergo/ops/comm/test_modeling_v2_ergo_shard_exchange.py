# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DEP16 and DEP32 shard exchange against the layouts of the NCCL path it replaces, bit for bit.

The world's ranks run on one GPU, each on its own stream with its own buffer; the peer table points
at the others' buffers.
"""

from collections.abc import Callable

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.ergo.ops.comm.ergo_shard_exchange import (
    HIDDEN,
    VOCAB,
    WORLDS,
    ShardExchange,
    buffer_bytes,
    channels,
    ergo_shard_exchange,
)

__extra_import_path__ = ["../../../.."]
from _validating import certifying  # noqa: E402,F401

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


@pytest.fixture(scope="module")
def worlds() -> dict[int, tuple[list[ShardExchange], list[torch.cuda.Stream]]]:
    """Every world's exchanges and streams, built on first use."""
    return {}


def _ranks(worlds: dict, world: int) -> tuple[list[ShardExchange], list[torch.cuda.Stream]]:
    if world not in worlds:
        device = torch.device("cuda", torch.cuda.current_device())
        size = buffer_bytes(world)
        buffers = [torch.zeros(size, dtype=torch.uint8, device=device) for _ in range(world)]
        peers = [b.data_ptr() for b in buffers]
        exchanges = [ShardExchange(r, peers, device, buffers) for r in range(world)]
        for exchange in exchanges:
            # Start at the wrap: the first call epoch must skip 0, the zero-filled flags' value.
            exchange.ctl[:, 0] = -1
        streams = [torch.cuda.Stream(device) for _ in range(world)]
        torch.cuda.synchronize()
        worlds[world] = exchanges, streams
    return worlds[world]


def _input(channel: str, rows: int, group: int, gen: torch.Generator) -> torch.Tensor:
    """One rank's input to a call that carries `rows` rows per rank."""
    layout = channels(WORLDS[0])[channel].layout
    if layout == "columns":
        # The rank's FP32 projection of the group's rows on its vocabulary shard.
        return torch.randn((group * rows, VOCAB // group), generator=gen, device="cuda")
    if layout == "blocks":
        # The rank's partial sums of the group's rows, one block per member.
        return torch.randn((group * rows, HIDDEN), generator=gen, device="cuda").bfloat16()
    return torch.randn((rows, HIDDEN), generator=gen, device="cuda").bfloat16()


def _exchange(ranks, channel: str, src: list[torch.Tensor], first: int, group: int) -> dict:
    """One call per member on its own stream; a member's wait blocks only its stream."""
    exchanges, streams = ranks
    main = torch.cuda.current_stream()
    out = {}
    for r in range(first, first + group):
        streams[r].wait_stream(main)
        with torch.cuda.stream(streams[r]):
            out[r] = ergo_shard_exchange(exchanges[r], channel, src[r], first, group).clone()
    for r in out:
        main.wait_stream(streams[r])
    torch.cuda.synchronize()
    return out


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


@pytest.mark.parametrize("cell", ergo_shard_exchange.CELLS, ids=lambda cell: cell.why)
def test_shard_exchange(
    cell: Cell,
    worlds: dict[int, tuple[list[ShardExchange], list[torch.cuda.Stream]]],
    certifying: Callable[[OpWrapper], None],  # noqa: F811
) -> None:
    certifying(ergo_shard_exchange)
    spec = cell.spec
    world, group = spec["world"], spec["group"]
    ranks = _ranks(worlds, world)
    exchanges = ranks[0]
    gen = torch.Generator(device="cuda").manual_seed(cell.seed_base())
    for requests in spec["requests"]:
        rows = requests * spec["width"]
        for channel in spec["channels"]:
            src = [_input(channel, rows, group, gen) for _ in range(world)]
            for first in range(0, world, group):
                got = _exchange(ranks, channel, src, first, group)
                members = src[first : first + group]
                for r, received in got.items():
                    want = ergo_shard_exchange.reference(
                        exchanges[r], channel, members, first, group
                    )
                    assert torch.equal(_bits(received), _bits(want)), (channel, requests, r)

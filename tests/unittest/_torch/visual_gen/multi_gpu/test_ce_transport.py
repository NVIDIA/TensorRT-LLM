# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from ._worker_pool import run_distributed

if TYPE_CHECKING:
    from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransport


def _exchange_and_recover(
    rank: int, world_size: int, expected_backend: str, debug_detail: bool
) -> None:
    from tensorrt_llm._torch.visual_gen.parallel import _wait_many, ce_transport
    from tensorrt_llm._torch.visual_gen.parallel.ce_transport import CeTransport

    device = torch.device("cuda", rank)
    group = dist.group.WORLD
    assert group is not None
    backend = group._get_backend(device)
    assert backend.name() == expected_backend
    if debug_detail:
        assert isinstance(backend, dist.distributed_c10d._ProcessGroupWrapper)
    with patch.object(
        ce_transport, "_peer_atomics_error", return_value="unavailable" if rank == 0 else ""
    ):
        assert CeTransport.create(dist.group.WORLD, device, min_channels=3) is None
    with (
        patch.object(_wait_many, "warm_wait_many", side_effect=RuntimeError("setup failed"))
        if rank == 0
        else nullcontext()
    ):
        transport = CeTransport.create(dist.group.WORLD, device, min_channels=3)
    assert transport is not None
    transport.pool.reserve(world_size * transport.pool.align, slots=1, min_channels=3)
    assert not transport.fused_waits
    transport.close()

    for mismatch, nflags in ((True, 4), (False, 34)):
        transport = CeTransport.create(dist.group.WORLD, device, min_channels=nflags + 1)
        assert transport is not None
        pool = transport.pool
        # Only rank 0 looks in the wrong word. Native signaling still uses the real pad.
        with (
            patch.object(pool, "_signal_word", return_value=0)
            if mismatch and rank == 0
            else nullcontext()
        ):
            pool.reserve(world_size * pool.align, slots=1, min_channels=nflags + 1)
        assert transport.fused_waits == (not mismatch)
        _exercise_transport(transport, nflags, expect_fused=not mismatch)


def _exercise_transport(transport: "CeTransport", nflags: int, *, expect_fused: bool) -> None:
    from tensorrt_llm._torch.visual_gen.parallel import _wait_many

    pool = transport.pool
    rank, device = pool.rank, pool.device
    peer = 1 - rank
    graph = None
    incoming = pool.region(0, peer, 0, nflags)
    outgoing = pool.peer_region(peer, 0, 0, nflags)
    values = torch.arange(nflags, device=device, dtype=torch.uint8) + rank * 10
    result = torch.empty_like(values)
    signals = [(peer, channel) for channel in range(nflags)]

    def exchange(first: int, fused_expected: bool) -> None:
        with transport.boundary(expected=signals):
            for channel in range(nflags):
                transport.push(
                    channel,
                    lambda dst, i=channel: outgoing[i : i + 1].copy_(values[i : i + 1]),
                )
            transport.wait_ready(peer, first)
            with (
                patch.object(
                    _wait_many, "wait_signal_words", wraps=_wait_many.wait_signal_words
                ) as fused,
                patch.object(pool, "wait", wraps=pool.wait) as native,
            ):
                transport.wait_many(signals)
            assert fused.call_count == int(fused_expected)
            assert native.call_count == (0 if fused_expected else nflags - 1)
            result.copy_(incoming)

    if not expect_fused:
        for epoch in range(2):
            exchange(0, False)
            assert result.tolist() == [peer * 10 + i + epoch for i in range(nflags)]
            values.add_(1)
        signal = pool.signal

        def interrupt_after_signal(dst: int, channel: int) -> None:
            signal(dst, channel)
            raise KeyboardInterrupt

        with (
            pytest.raises(RuntimeError, match="launch status is unknown"),
            transport.boundary(expected=signals[:1]),
        ):
            with (
                pytest.raises(KeyboardInterrupt),
                patch.object(pool, "signal", interrupt_after_signal),
            ):
                transport.push(0, lambda dst: outgoing[:1].fill_(rank))
        assert not transport.recover()
        torch.cuda.synchronize(device)
        transport.close()
        return

    # Only rank 0 leaves a posted signal. The next exchange reuses that same flag.
    with pytest.raises(RuntimeError, match="interrupted"):
        with transport.boundary(expected=[(peer, 0)]):
            if rank == 0:
                transport.push(0, lambda dst: outgoing[:1].fill_(255))
            raise RuntimeError("interrupted")
    assert transport.recover()

    with pytest.raises(RuntimeError, match="partial receive"):
        with transport.boundary(expected=signals[:2]):
            for channel in range(2):
                transport.push(channel, lambda dst: outgoing[:1].fill_(255))
            transport.wait_ready(peer, 0)
            raise RuntimeError("partial receive")
    assert transport.recover()

    copy_streams = []

    def fail_after_copy(dst: int) -> None:
        copy_streams.append(torch.cuda.current_stream(device))
        outgoing[:1].fill_(240 + rank)
        raise RuntimeError("callback interrupted")

    with pytest.raises(RuntimeError, match="callback interrupted"):
        with transport.boundary(expected=[(peer, 0)]):
            transport.push(0, fail_after_copy)
    compute = torch.cuda.current_stream(device)
    with patch.object(
        torch.cuda.Stream, "wait_stream", autospec=True, side_effect=torch.cuda.Stream.wait_stream
    ) as join:
        assert transport.recover()
    join.assert_any_call(compute, copy_streams[0])
    sentinel = incoming[0].item()
    dist.barrier()  # Both ranks must sample the sentinel before either overwrites it.
    assert sentinel == 240 + peer

    # Leave a flag unread on both ranks, then immediately reuse it in the exchange.
    with transport.boundary(expected=[(peer, 0)]):
        transport.push(0, lambda dst: outgoing[:1].fill_(254))
    exchange(0, True)
    assert result.tolist() == [peer * 10 + i for i in range(nflags)]

    for epoch in (1, 2):
        for dst in (rank, peer):
            pool.peer_region(dst, 0, 0, 1).fill_(rank * 10 + epoch)
            pool.signal(dst, 0)
        assert pool.try_wait_many(((rank, 0), (peer, 0)))
        observed = [pool.region(0, src, 0, 1).item() for src in (rank, peer)]
        pool.barrier(pool.channels - 1)
        assert observed == [src * 10 + epoch for src in (rank, peer)]

    snapshots = torch.empty((2, nflags), dtype=values.dtype, device=device)
    # Only the set excluding channel 0 was warmed. Excluding channel 1 is cold.
    for first in (0, 1):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            exchange(first, fused_expected=first == 0)
        for snapshot in snapshots.unbind():
            values.add_(1)
            graph.replay()
            snapshot.copy_(result)
        assert snapshots.tolist() == [
            [peer * 10 + i + 2 * first + step for i in range(nflags)] for step in (1, 2)
        ]
    # A discarded graph never publishes its recorded signal. Recovery must not drain it.
    del graph
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="capture interrupted"):
        with torch.cuda.graph(graph), transport.boundary(expected=[(peer, 0)]):
            if rank == 0:
                transport.push(0, lambda dst: outgoing[:1].fill_(255))
            raise RuntimeError("capture interrupted")
    del graph
    with patch.object(pool, "wait", wraps=pool.wait) as native:
        assert not transport.recover()
        native.assert_not_called()
    transport.close()


@pytest.mark.parametrize(
    ("use_nccl2", "debug_detail"),
    [
        pytest.param(False, False, id="nccl-legacy"),
        pytest.param(True, False, id="nccl2"),
        pytest.param(False, True, id="nccl-legacy-debug"),
        pytest.param(True, True, id="nccl2-debug"),
    ],
)
def test_ce_transport(use_nccl2: bool, debug_detail: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two GPUs")
    from cuda.bindings import runtime as cudart

    for src, dst in ((0, 1), (1, 0)):
        status, supported = cudart.cudaDeviceGetP2PAttribute(
            cudart.cudaDeviceP2PAttr.cudaDevP2PAttrNativeAtomicSupported, src, dst
        )
        assert int(status) == 0, status
        if not supported:
            pytest.skip("Requires native peer atomics in both directions")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("TORCH_DIST_USE_NCCL2", "1" if use_nccl2 else "0")
    monkeypatch.setenv("TORCH_DISTRIBUTED_DEBUG", "DETAIL" if debug_detail else "OFF")
    run_distributed(
        2,
        _exchange_and_recover,
        "nccl2" if use_nccl2 else "nccl",
        debug_detail,
        dist_backend="nccl",
        preload=("tensorrt_llm",),
        reuse=False,
    )

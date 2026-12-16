# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive the peer-write Ulysses entries over their cells on real ranks, against the references.

The kernels' index arithmetic and the exchange's host logic are also covered without a GPU in
``models/minimax_h3/components/test_ulysses_peer_write.py``.
"""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tensorrt_llm._torch.visual_gen.modeling_v2.catalog.comm.ulysses_peer_write import (
    ulysses_peer_write_output,
    ulysses_peer_write_qkv,
)
from tensorrt_llm._torch.visual_gen.parallel.ce_transport import _peer_atomics_error
from tensorrt_llm._torch.visual_gen.parallel.ulysses_peer_write import (
    _SUPPORTED_ARCHS,
    UlyssesPeerWrite,
)


def _gather(tensor: torch.Tensor, world_size: int) -> list[torch.Tensor]:
    tensor = tensor.contiguous()
    gathered = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    return gathered


def _poison(exchange: UlyssesPeerWrite) -> None:
    """NaN this rank's receive buffers while every rank is idle: a missing store then shows."""
    torch.cuda.synchronize()
    dist.barrier()
    pool = exchange._pool
    # Nothing to fill before the first exchange has reserved the buffers.
    if pool is not None and pool.reserved:
        pool.peer_slot(exchange.rank, 0).view(torch.bfloat16).fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier()


def _run_cell(rank, world_size, rendezvous, spec):
    from tensorrt_llm._torch.distributed.initialization import init_torch_distributed

    torch.cuda.set_device(rank)
    init_torch_distributed(
        backend="nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    exchange = UlyssesPeerWrite(dist.group.WORLD, torch.device("cuda", rank))
    try:
        exchange.prepare()
        assert exchange.available, exchange.unavailable_reason
        rows, dim = spec["rows"], spec["dim"]
        heads = world_size * spec["local_heads"]
        width = heads * dim
        # Two calls of one shape on one exchange: the second reuses the plan of the first.
        for step in range(2):
            generator = torch.Generator(device="cuda").manual_seed(71 + 10 * rank + step)

            def rows_of(columns: int) -> torch.Tensor:
                return torch.randn(
                    rows, columns, dtype=torch.bfloat16, device="cuda", generator=generator
                )

            # Q and K as views of padded rows; V optionally as the last third of a wider row.
            q = rows_of(width + spec.get("row_padding", 0))[:, :width]
            k = rows_of(width + spec.get("row_padding", 0))[:, :width]
            v = rows_of(3 * width)[:, 2 * width :] if spec.get("wide_v") else rows_of(width)
            q, k, v = (t.view(1, rows, heads, dim) for t in (q, k, v))
            per_rank = list(zip(*(_gather(t, world_size) for t in (q, k, v))))
            with torch.inference_mode():
                assert ulysses_peer_write_qkv.decline_reason(exchange, q, k, v) is None
                assert ulysses_peer_write_qkv.can_use(exchange, q, k, v)
                _poison(exchange)
                planes = ulysses_peer_write_qkv(exchange, q, k, v)
                expected = ulysses_peer_write_qkv.reference(per_rank, rank)
                assert planes.is_contiguous()
                torch.testing.assert_close(planes, expected, rtol=0, atol=0)
                # Stands in for attention: depends on every operand of this rank's heads.
                output = planes[0] + planes[1] + planes[2]
                per_rank_output = _gather(output, world_size)
                returned = ulysses_peer_write_output(exchange, output)
                expected = ulysses_peer_write_output.reference(per_rank_output, rank)
                # A borrowed view: compared before the next exchange starts.
                assert returned.shape == q.shape and returned.is_contiguous()
                torch.testing.assert_close(returned, expected, rtol=0, atol=0)
        assert exchange.completed == 2 and exchange.reallocations == 1, exchange.facts()
        with torch.inference_mode():
            assert not ulysses_peer_write_qkv.can_use(exchange, q.float(), k.float(), v.float())
            assert "batch size 2" in ulysses_peer_write_qkv.decline_reason(
                exchange, *(t.expand(2, -1, -1, -1) for t in (q, k, v))
            )
        dist.barrier()
        # Collective, so only after this rank's last check: a rank that failed one would wait
        # here for peers that are still exchanging, and its message would be lost.
        exchange.release()
    finally:
        dist.destroy_process_group()


@pytest.mark.no_xdist
@pytest.mark.parametrize(
    "cell",
    ulysses_peer_write_qkv.CELLS,
    ids=lambda cell: f"{cell.spec['ranks']}gpu-{cell.spec['rows']}rows",
)
def test_ulysses_peer_write(cell, tmp_path, monkeypatch):
    # One exchange drives both entries, so they are certified over the same cells.
    assert ulysses_peer_write_output.CELLS is ulysses_peer_write_qkv.CELLS
    spec = dict(cell.spec)
    world_size = spec["ranks"]
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} CUDA GPUs")
    caps = {torch.cuda.get_device_capability(rank) for rank in range(world_size)}
    if len(caps) != 1 or not caps <= set(_SUPPORTED_ARCHS):
        pytest.skip("requires SM100, SM103 or SM107 GPUs")
    member_ids = [str(torch.cuda.get_device_properties(rank).uuid) for rank in range(world_size)]
    for rank in range(world_size):
        with torch.cuda.device(rank):
            reason = _peer_atomics_error(member_ids)
        if reason.startswith("native peer atomics unavailable"):
            pytest.skip(reason)
        assert not reason, reason
    monkeypatch.setenv("TLLM_DISABLE_MPI", "1")
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_run_cell, args=(world_size, rendezvous, spec), nprocs=world_size)

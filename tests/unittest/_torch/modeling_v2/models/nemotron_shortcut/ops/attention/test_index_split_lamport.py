# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU contract and multi-GPU peer tests for SelectionLamportAllgather OpWrapper."""

from __future__ import annotations

import pickle
import sys
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.nemotron_shortcut.ops.attention.index_split_lamport import (
    SENTINEL,
    SLOTS,
    SelectionLamport,
    build_selection_lamport,
    selection_lamport_allgather_op,
)

try:
    import cloudpickle
    from mpi4py import MPI

    cloudpickle.register_pickle_by_value(sys.modules[__name__])
    MPI.pickle.__init__(cloudpickle.dumps, cloudpickle.loads, pickle.HIGHEST_PROTOCOL)
except ImportError:
    pass


def _make_distinct_shards(
    world: int, rows: int, width: int, *, round_idx: int = 0, device: str | torch.device = "cpu"
) -> list[torch.Tensor]:
    """Build distinct per-rank int32 shards with edge values (never SENTINEL)."""
    shards = []
    for rank in range(world):
        base = (round_idx * 10 + rank + 1) * 100_000
        shard = (
            torch.arange(rows * width, dtype=torch.int32, device=device).view(rows, width) + base
        )
        # Exercise negative padding indices alongside positive selections.
        shard[:, -1] = -1
        if width >= 2:
            shard[0, 0] = -((round_idx + 1) * 100 + rank + 1)
        shards.append(shard)
    return shards


def _non_self_inverse_perm(total_rows: int, device: str | torch.device = "cpu") -> torch.Tensor:
    """Return a cyclic shift permutation whose inverse differs from itself (for total_rows > 2)."""
    step = 3 if total_rows > 3 else 1
    return (torch.arange(total_rows, dtype=torch.int32, device=device) + step) % total_rows


@pytest.mark.cpu_only
@pytest.mark.parametrize("cell", selection_lamport_allgather_op.CELLS, ids=lambda c: c.why)
def test_selection_lamport_allgather_cells_reference(cell) -> None:
    world, rows, width = cell.spec["world"], cell.spec["rows"], cell.spec["width"]
    scatter = cell.spec["scatter"]
    dummy_lam = SelectionLamport(
        rank=0,
        world=world,
        max_words=world * rows * width,
        buffers=None,  # type: ignore[arg-type]
        state=torch.zeros(4, dtype=torch.int32),
        args=torch.zeros(8, dtype=torch.int64),
        use_pdl=False,
    )
    srcs = _make_distinct_shards(world, rows, width)
    out = torch.empty((world * rows, width), dtype=torch.int32)
    if scatter:
        dst_rows = _non_self_inverse_perm(world * rows)
        # Confirm the permutation is not self-inverse so scatter and gather directions differ.
        assert not torch.equal(
            dst_rows[dst_rows.long()], torch.arange(world * rows, dtype=torch.int32)
        )
    else:
        dst_rows = None

    selection_lamport_allgather_op.is_valid(srcs[0], dummy_lam, dst_rows=dst_rows, out=out)
    ref = selection_lamport_allgather_op.reference(srcs, dummy_lam, dst_rows=dst_rows, out=out)
    assert ref.shape == (world * rows, width)
    expected_cat = torch.cat(srcs, dim=0)
    if dst_rows is None:
        assert torch.equal(ref, expected_cat)
    else:
        for j in range(world * rows):
            assert torch.equal(ref[int(dst_rows[j])], expected_cat[j])


@pytest.mark.cpu_only
def test_selection_lamport_is_valid_rejections() -> None:
    """Verify is_valid rejects duplicate destinations, out-of-range rows, strides, and SENTINEL."""
    world, rows, width = 2, 2, 8
    lam = SelectionLamport(
        rank=0,
        world=world,
        max_words=world * rows * width,
        buffers=None,  # type: ignore[arg-type]
        state=torch.zeros(4, dtype=torch.int32),
        args=torch.zeros(8, dtype=torch.int64),
        use_pdl=False,
    )
    src = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
    out = torch.empty((world * rows, width), dtype=torch.int32)

    with pytest.raises(AssertionError, match="duplicate destinations"):
        selection_lamport_allgather_op.is_valid(
            src, lam, dst_rows=torch.tensor([0, 0, 2, 3], dtype=torch.int32), out=out
        )
    for bad_dst in ([-1, 1, 2, 3], [0, 1, 2, 4]):
        with pytest.raises(AssertionError, match=r"\[0, world \* rows\)"):
            selection_lamport_allgather_op.is_valid(
                src, lam, dst_rows=torch.tensor(bad_dst, dtype=torch.int32), out=out
            )
    strided_dst = torch.tensor([0, 9, 1, 9, 2, 9, 3, 9], dtype=torch.int32)[::2]
    with pytest.raises(AssertionError):
        selection_lamport_allgather_op.is_valid(src, lam, dst_rows=strided_dst, out=out)
    with pytest.raises(AssertionError):
        selection_lamport_allgather_op.is_valid(src.t(), lam, out=out)
    with pytest.raises(AssertionError):
        selection_lamport_allgather_op.is_valid(
            src, lam, out=torch.empty((world * rows, width * 2), dtype=torch.int32)[:, ::2]
        )
    bad_src = src.clone()
    bad_src[0, 0] = SENTINEL
    with pytest.raises(AssertionError, match="SENTINEL"):
        selection_lamport_allgather_op.is_valid(bad_src, lam, out=out)


@pytest.mark.cpu_only
def test_build_selection_lamport_uses_peer_buffers_and_coordinates_failure(monkeypatch) -> None:
    """Verify build_selection_lamport delegates IPC to PeerBuffers and coordinates failures."""
    from tensorrt_llm import _ipc_utils
    from tensorrt_llm._torch.distributed import communicator, peer_buffers

    mapping = SimpleNamespace(tp_rank=0, tp_size=2, gpus_per_node=2)
    create_calls: list[tuple[int, object]] = []

    class FakeDist:
        def __init__(self, responses: list[list[object]]):
            self._responses = list(responses)
            self.barriers = 0
            self.gathered: list[object] = []

        def tp_allgather(self, payload):
            self.gathered.append(payload)
            return self._responses.pop(0)

        def tp_barrier(self):
            self.barriers += 1

    monkeypatch.setattr(_ipc_utils, "can_access_peer", lambda m: True)

    # Case 1: capacity mismatch across ranks returns None before PeerBuffers.create.
    dist_mismatch = FakeDist([[(True, 64), (True, 128)]])
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(lambda m: dist_mismatch))

    def fail_if_called(m, nbytes, transport=None):
        create_calls.append((nbytes, transport))
        return None

    monkeypatch.setattr(
        peer_buffers.PeerBuffers,
        "create",
        classmethod(lambda cls, *a, **kw: fail_if_called(*a, **kw)),
    )
    assert build_selection_lamport(mapping, 64) is None
    assert create_calls == []

    # Case 2: PeerBuffers.create returns None (e.g., single-rank alloc failure) -> returns None.
    dist_peer_none = FakeDist([[(True, 64), (True, 64)]])
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(lambda m: dist_peer_none))
    assert build_selection_lamport(mapping, 64) is None
    assert create_calls == [(SLOTS * 64 * 4, peer_buffers.PeerTransport.IPC)]

    # Case 3: Single-rank cuMemsetD32 failure coordinates fallback across all ranks.
    fake_buf = SimpleNamespace(local_ptr=0x1000, peer_ptrs=[0x1000, 0x2000])
    dist_memset_fail = FakeDist([[(True, 64), (True, 64)], [True, False]])
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(lambda m: dist_memset_fail))
    monkeypatch.setattr(
        peer_buffers.PeerBuffers,
        "create",
        classmethod(lambda cls, m, nbytes, transport=None: fake_buf),
    )
    monkeypatch.setattr(
        _ipc_utils.cuda,
        "cuMemsetD32",
        lambda ptr, val, count: (_ipc_utils.cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY,),
    )
    assert build_selection_lamport(mapping, 64) is None
    assert dist_memset_fail.barriers == 0

    # Case 4: Single-rank can_access_peer RuntimeError still participates in readiness allgather.
    dist_probe_err = FakeDist([[(False, 64), (True, 64)]])
    monkeypatch.setattr(communicator.Distributed, "get", staticmethod(lambda m: dist_probe_err))

    def _raise_probe(_mapping) -> bool:
        raise RuntimeError("cudaDeviceCanAccessPeer failed")

    monkeypatch.setattr(_ipc_utils, "can_access_peer", _raise_probe)
    assert build_selection_lamport(mapping, 64) is None
    assert dist_probe_err.gathered == [(False, 64)]
    assert dist_probe_err.barriers == 0


def _rank_run_lamport(spec: dict) -> str:
    """Execute multi-rank SelectionLamportAllgather across 2*SLOTS calls on one MPI worker."""
    from mpi4py import MPI

    from tensorrt_llm.mapping import Mapping

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world = spec["world"]
    rows = spec["rows"]
    width = spec["width"]
    scatter = spec["scatter"]

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    mapping = Mapping(world_size=world, tp_size=world, rank=rank, gpus_per_node=world)
    lam = build_selection_lamport(mapping, world * rows * width)
    if lam is None:
        return "build_selection_lamport returned None on single-node peer-capable GPUs"

    dst_rows = _non_self_inverse_perm(world * rows, device=dev) if scatter else None
    out = torch.empty((world * rows, width), dtype=torch.int32, device=dev)
    # Run 2 * SLOTS rounds to verify every peer row across full Lamport slot reuse.
    for round_idx in range(2 * SLOTS):
        shards = _make_distinct_shards(world, rows, width, round_idx=round_idx, device=dev)
        local_src = shards[rank]
        selection_lamport_allgather_op.is_valid(local_src, lam, dst_rows=dst_rows, out=out)
        comm.Barrier()
        got = selection_lamport_allgather_op(local_src, lam, dst_rows=dst_rows, out=out)
        torch.cuda.synchronize(dev)
        ref = selection_lamport_allgather_op.reference(shards, lam, dst_rows=dst_rows, out=out)
        local_err = (
            "" if torch.equal(got, ref) else f"round {round_idx}: gather mismatch on rank {rank}"
        )
        if any(comm.allgather(local_err)):
            return local_err
    return ""


def _run_multirank_slot_reuse(mpi_pool_executor, cell) -> None:
    """Verify real peer-to-peer all-gather and scatter across 2*SLOTS consecutive calls."""
    world = mpi_pool_executor.num_workers
    reports = list(mpi_pool_executor.map(_rank_run_lamport, [cell.spec] * world))
    failed = [f"rank {r}: {msg}" for r, msg in enumerate(reports) if msg]
    assert not failed, "\n".join(failed)


@pytest.mark.gpu2
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize(
    ("mpi_pool_executor", "cell"),
    [
        pytest.param(cell.spec["world"], cell, id=cell.why)
        for cell in selection_lamport_allgather_op.CELLS
        if cell.spec["world"] == 2
    ],
    indirect=["mpi_pool_executor"],
)
def test_selection_lamport_allgather_multirank_slot_reuse_gpu2(mpi_pool_executor, cell) -> None:
    _run_multirank_slot_reuse(mpi_pool_executor, cell)


@pytest.mark.gpu4
@pytest.mark.threadleak(enabled=False)
@pytest.mark.parametrize(
    ("mpi_pool_executor", "cell"),
    [
        pytest.param(cell.spec["world"], cell, id=cell.why)
        for cell in selection_lamport_allgather_op.CELLS
        if cell.spec["world"] == 4
    ],
    indirect=["mpi_pool_executor"],
)
def test_selection_lamport_allgather_multirank_slot_reuse_gpu4(mpi_pool_executor, cell) -> None:
    _run_multirank_slot_reuse(mpi_pool_executor, cell)
